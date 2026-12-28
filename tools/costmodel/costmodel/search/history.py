"""Content-addressed committed results with lazy public D10 mappings."""
from collections import Counter, OrderedDict
from collections.abc import MutableMapping
from dataclasses import dataclass, field, replace
from threading import RLock
from types import MappingProxyType

from ..common.contracts import (Failure, FrozenMap, FrozenRecord, SnapshotView, _compact_json,
                                _encode, check, count, digest)
from ..evaluation.evaluation import base_work, is_native, summary_digest
from ..planning.archive import BLOCK, _parts, _read, _wire, signature
from ..planning.columns import MemoryLimit, admit, budget_options, checked, holding, native
from ..planning.cp_sat import feedback_inputs
from ..planning.executable import StreamBinder
from ..planning.projection import Items
from ..simulation.result_pages import PAGE, Changes, PageWriter
from ..simulation.native_records import run_record
from .search_journal import Journal


class Stored(FrozenRecord):
    """Private layout. The public snapshot still expands the original D10 fields."""
    base: str
    plan: str
    schedule: tuple
    evaluation: tuple = ()
    events: tuple = ()
    fingerprint: object = None
    score: object = None

    def blocks(self):
        yield from self.schedule
        yield from self.evaluation
        for pages in self.events:
            for page in pages:
                yield from page


@dataclass(frozen=True)
class Binary(Stored):
    """D11 private layout 2. Events are D08 roots and numbered binary pages."""
    candidate: str = ""
    summary: str = ""
    hints: tuple = ()
    legacy: tuple = ()
    projected_work: tuple = ()
    origin: str = ""

    def receipt(self):
        # Page locations change when exporting to SQL. Their D08 fingerprints
        # are already included in the per-run feedback and checked on import.
        return digest((self.candidate, self.base, self.plan, self.schedule, self.evaluation,
                       self.projected_work, self.fingerprint, self.summary, self.hints, self.score))

    def blocks(self):
        yield from self.schedule
        yield from self.evaluation
        yield from self.projected_work
        for index in self.legacy:
            for page in self.events[index]:
                yield from page


class OrdinalLock(FrozenRecord):
    """Store only row positions for virtual ordinary queues, preserving key order."""
    schedule: object

    def expand(self, base):
        def rows(table):
            return {key: Items(base.columns.handle, memoryview(data).cast("I")) for key, data in table.items()}
        return replace(self.schedule, streams=rows(self.schedule.streams), queues=rows(self.schedule.queues))


@dataclass(frozen=True)
class _Work(SnapshotView):
    """The original canonical field stream, used for cold summary verification."""
    store: Journal
    keys: tuple

    def wire_parts(self):
        for key in self.keys:
            yield self.store.get_bytes(key, limit=BLOCK)


@dataclass(frozen=True, eq=False)
class DeferredBase:
    """Replay a verified recipe only when a plan or its row projections are requested."""
    fingerprint: str
    packed: object
    inputs: object
    graph: object
    compiler: object
    lock: object = field(default_factory=RLock)

    def resolve(self):
        with self.lock:
            if "_base" not in vars(self):
                graph = self.graph.at(self.inputs.get("sequence", 0), self.inputs.get("attempt", 0))
                value = checked(self.compiler.lower(graph, self.inputs))
                check(value.fingerprint == self.fingerprint and (value.packed is None) == (self.packed is None),
                      "inconsistent restored graph")
                object.__setattr__(self, "_base", value)
            return self._base


def resolve(base):
    return base.resolve() if isinstance(base, DeferredBase) else base


def _lock(plan):
    schedule = plan.schedule
    if not schedule.ordinary:
        return schedule
    for table in (schedule.streams, schedule.queues):
        if not all(isinstance(s, Items) and s.owner is plan.base.columns.handle and s.field == "id"
                   for s in table.values()):
            return schedule
    queues = {key: s.rows.tobytes() for key, s in schedule.queues.items()}
    streams = {key: s.rows.tobytes() for key, s in schedule.streams.items()}
    return OrdinalLock(replace(schedule, streams=streams, queues=queues))


def _native(operation, base, *args):
    try:
        return operation(*args, **budget_options(base.packed is None))
    except MemoryError as exc:
        raise MemoryLimit(Failure("INCOMPLETE", "host_memory", str(exc))) from exc


def _save_record(store, base, archive):
    handle = _native(archive.open, base)
    for number in range(archive.pages+1):
        data = memoryview(handle.block(number))
        yield tuple(store.put_bytes(data[i:i+BLOCK]) for i in range(0, len(data), BLOCK))
        del data


def _restore_record(store, base, pages):
    with holding("history.restore", 4 * BLOCK, ordinary=base.packed is None):
        blocks = ((store.get_bytes(key, limit=BLOCK) for key in page) for page in pages)
        return _native(native.import_archive, base, blocks)


def _put(store, value):
    """Split canonical bytes before compression, including large queues and lanes."""
    return _blocks(store, _wire(value, BLOCK))


def _blocks(store, parts):
    pending = bytearray()
    for part in parts:
        data = memoryview(part)
        while data:
            n = min(BLOCK - len(pending), len(data))
            pending.extend(data[:n])
            data = data[n:]
            if len(pending) == BLOCK:
                yield store.put_bytes(pending)
                pending.clear()
    if pending:
        yield store.put_bytes(pending)


def _event_page(events, start):
    # Canonical D01 events have no physical newlines, including in text details.
    for i in range(start, min(start + PAGE, len(events))):
        if isinstance(events, Changes):
            yield events._pages.raw(i)
        else:
            yield _compact_json(_encode(events[i])).encode()
        yield b"\n"


def _legacy_record(store, record, pages):
    writer = PageWriter()
    for blocks in pages:
        admit("history.events", 2 * BLOCK * len(blocks))
        for raw in b"".join(store.get_bytes(key, limit=BLOCK) for key in blocks).splitlines():
            writer.append(raw)
    return replace(record, changes=writer.seal(record.boundaries))


class _Reader:
    def __init__(self, store, keys):
        self.store = store
        self.keys = iter(keys)

    def read(self, size):
        key = next(self.keys, None)
        if key is None:
            return b""
        admit("history.read", 4 * size)
        return self.store.get_bytes(key, limit=BLOCK)


def copy_blocks(stored, source, target, base):
    for key in stored.blocks():
        if not target.db.execute("SELECT 1 FROM objects WHERE key=?", (key,)).fetchone():
            with holding("history.copy", 4 * BLOCK, ordinary=base.packed is None):
                check(target.put_bytes(source.get_bytes(key, limit=BLOCK)) == key, "inconsistent result block")


def score(evaluation, key):
    peak = max((c.peak or 0 for c in evaluation.capacity.values() if c.key[1:] == ("device",)), default=0)
    return evaluation.step_ns, peak, key


def candidate_score(evaluation, key):
    if isinstance(evaluation, Entry):
        return evaluation.stored.score
    if (evaluation.step_ns and (evaluation.status == "FEASIBLE" or evaluation.estimated)
            and not any(r.failure for r in evaluation.records)):
        return score(evaluation, key)


class _FullIdentity:
    """Share a lazily requested digest across reads without retaining the result."""

    def __init__(self):
        self.lock = RLock()
        self.value = None

    def resolve(self, evaluation, encode):
        with self.lock:
            if self.value is None:
                self.value = encode(evaluation, summary=False)
            return self.value


class History:
    """A private journal also backs results returned after the controller closes."""

    def __init__(self, cache):
        self.cache = OrderedDict()
        self.limit = count(cache, "history_cache")
        self.store = Journal(None, shared_reads=True)
        self.lock = RLock()
        self.metrics = Counter()

    def remember(self, entry, plan, evaluation):
        with self.lock:
            key = entry.token
            self.cache[key] = plan, evaluation
            self.cache.move_to_end(key)
            self.trim()

    def trim(self, reserve=0):
        with self.lock:
            while self.cache and len(self.cache) + reserve > self.limit:
                self.cache.popitem(last=False)
                self.metrics["evictions"] += 1

    def stage(self, key, plan, evaluation=None, *, issued=None):
        archives = []
        with holding("history.stage", 4 * BLOCK, ordinary=plan.base.packed is None), self.store.transaction():
            schedule = issued.schedule if issued is not None else tuple(_put(self.store, _lock(plan)))
            saved = Stored(plan.base.fingerprint, plan.fingerprint, schedule)
            if evaluation is not None:
                if evaluation.schedule is not None and evaluation.schedule is not plan.schedule:
                    check(signature(evaluation.schedule) == signature(plan.schedule), "foreign committed schedule")
                pages = []
                records = []
                legacy = []
                for i, record in enumerate(evaluation.records):
                    events = record.changes
                    if is_native(record):
                        archives.append(_native(native.archive_result, plan.base, events.handle))
                        pages.append(())
                        records.append(None)
                    else:
                        legacy.append(i)
                        archives.append(None)
                        pages.append(tuple(tuple(_blocks(self.store, _event_page(events, start)))
                                           for start in range(0, len(events), PAGE)))
                        records.append(replace(record, changes=()))
                projected = ()
                if evaluation.schedule is not None and evaluation.work is base_work(plan.base):
                    projected = tuple(_blocks(self.store, _parts(evaluation.work, BLOCK)))
                metadata = replace(evaluation, records=records, schedule=evaluation.schedule is not None,
                                   work=None if projected else evaluation.work)
                # A transaction computes the full identity before acceptance. Live
                # native searches only need the summary while choosing proposals.
                full = vars(evaluation).get("fingerprint")
                if issued is not None or legacy or not evaluation.records:
                    full = evaluation.fingerprint
                saved = Binary(saved.base, saved.plan, schedule, tuple(_put(self.store, metadata)), pages,
                               fingerprint=full, score=candidate_score(evaluation, key),
                               candidate=key, summary=evaluation.summary, legacy=legacy,
                               hints=tuple(map(feedback_inputs, evaluation.records)), projected_work=projected)
                saved = replace(saved, origin=saved.receipt())
            admit("history.commit", BLOCK)
        self.metrics["staged"] += 1
        entry = Entry(self, plan.base, saved, tuple(archives))
        if isinstance(saved, Binary) and saved.fingerprint is None:
            entry.__dict__["_full_identity"] = vars(evaluation).setdefault("_full_identity", _FullIdentity())
        return entry


@dataclass(frozen=True, eq=False)
class Entry:
    archive: History
    base: object
    stored: Stored
    archives: tuple = ()
    token: object = field(default_factory=object)

    def metadata(self, *, verify=False):
        with holding("history.metadata", 4 * BLOCK, ordinary=self.base.packed is None):
            ev = _read(_Reader(self.archive.store, self.stored.evaluation), BLOCK)
        if isinstance(self.stored, Binary) and self.stored.projected_work:
            check(ev.work is None, "inconsistent committed work")
            work = (_Work(self.archive.store, self.stored.projected_work) if verify
                    else base_work(resolve(self.base)))
            return replace(ev, work=work)
        return ev

    def persist(self, target):
        copy_blocks(self.stored, self.archive.store, target, self.base)
        if isinstance(self.stored, Binary):
            stored = self.stored
            if stored.fingerprint is None:
                stored = replace(stored, fingerprint=self.get(True).fingerprint)
                stored = replace(stored, origin=stored.receipt())
            events = tuple(tuple(_save_record(target, self.base, a)) if a else pages
                           for a, pages in zip(self.archives, stored.events, strict=True))
            return replace(stored, events=events)
        return self.stored

    def attach(self, archive):
        """A live snapshot can share sealed D08 files across independent caches."""
        if self.archive is archive:
            return self
        with archive.store.transaction():
            copy_blocks(self.stored, self.archive.store, archive.store, self.base)
        entry = Entry(archive, self.base, self.stored, self.archives)
        if "_full_identity" in vars(self):
            entry.__dict__["_full_identity"] = self._full_identity
        return entry

    @classmethod
    def recover(cls, session, base, stored, source):
        archive = session.archive
        copy_blocks(stored, source, archive.store, base)
        if not isinstance(stored, Binary):
            return cls(archive, base, stored)
        check(isinstance(stored.fingerprint, str) and len(stored.fingerprint) == 64
              and stored.origin == stored.receipt(), "inconsistent committed identity")
        ev = cls(archive, base, stored).metadata(verify=True)
        keys = session.prepared.keys
        check(tuple(i for i, r in enumerate(ev.records) if r is not None) == stored.legacy
              and type(ev.schedule) is bool and ev.plan == stored.plan
              and ev.reference.version == keys.prediction and ev.reference.task == keys.comparison,
              "foreign committed evaluation")
        archives = []
        for record, pages, hint in zip(ev.records, stored.events, stored.hints, strict=True):
            if record is None:
                disk = _restore_record(source, base, pages)
                archives.append(disk)
            else:
                disk = _legacy_record(archive.store, record, pages)
                archives.append(None)
            check(disk.fingerprint == hint.fingerprint, "inconsistent committed record")
        check(summary_digest(ev, tuple(h.fingerprint for h in stored.hints)) == stored.summary
              and candidate_score(replace(ev, records=stored.hints), stored.candidate) == stored.score,
              "inconsistent committed summary")
        return cls(archive, base, stored, tuple(archives))

    def schedule(self):
        cached = self.archive.cache.get(self.token)
        if cached:
            if cached[0] is not None:
                return cached[0].schedule
            if cached[1].schedule is not None:
                return cached[1].schedule
        self.archive.metrics["schedule_reads"] += 1
        with holding("history.schedule", 4 * BLOCK, ordinary=self.base.packed is None):
            lock = _read(_Reader(self.archive.store, self.stored.schedule), BLOCK)
        schedule = lock.expand(resolve(self.base)) if isinstance(lock, OrdinalLock) else lock
        if isinstance(self.stored, Binary):
            check(schedule.fingerprint == self.stored.candidate, "inconsistent committed schedule")
        return schedule

    def bind(self):
        admit("history.rebind", BLOCK, ordinary=self.base.packed is None)
        plan = checked(StreamBinder().bind(resolve(self.base), self.schedule()))
        check(plan.fingerprint == self.stored.plan, "inconsistent committed plan")
        self.archive.metrics["rebinds"] += 1
        return plan

    def evaluate(self, schedule=None):
        sealed = self.schedule()
        if schedule is not None and schedule is not sealed:
            check(signature(schedule, ordinary=schedule.ordinary) == signature(sealed, ordinary=sealed.ordinary),
                  "inconsistent committed schedule")
        schedule = sealed
        store = self.archive.store
        ev = self.metadata()
        self.archive.metrics["evaluation_reads"] += 1
        if isinstance(self.stored, Binary):
            records = tuple(run_record(_native(a.open, self.base)) if a else _legacy_record(store, record, pages)
                            for a, record, pages in zip(self.archives, ev.records, self.stored.events, strict=True))
            value = replace(ev, schedule=schedule if ev.schedule else None, records=records)
            check(value.summary == self.stored.summary, "inconsistent committed evaluation")
            # The same sealed schedule and native files were bound to the
            # accepted ticket. No need to stream all its events a second time.
            if self.stored.fingerprint is not None:
                value.__dict__["fingerprint"] = self.stored.fingerprint
            elif "_full_identity" in vars(self):
                value.__dict__["_full_identity"] = self._full_identity
            return value
        records = tuple(_legacy_record(store, record, pages)
                        for record, pages in zip(ev.records, self.stored.events, strict=True))
        value = replace(ev, schedule=schedule if ev.schedule else None, records=records)
        check(value.fingerprint == self.stored.fingerprint, "inconsistent committed evaluation")
        return value

    def get(self, evaluation):
        with self.archive.lock:
            plan, ev = self.archive.cache.get(self.token, (None, None))
            cached = ev if evaluation else plan
            if cached is not None:
                self.archive.cache.move_to_end(self.token)
                return cached
            if evaluation:
                ev = self.evaluate()
            else:
                plan = self.bind()
            self.archive.remember(self, plan, ev)
            return ev if evaluation else plan


class View(FrozenMap):
    """Detached key set. Values are owned directly until their successful commit."""
    __slots__ = ("_evaluation",)

    def __init__(self, data, evaluation):
        object.__setattr__(self, "_data", MappingProxyType({k: data[k] for k in sorted(data)}))
        object.__setattr__(self, "_evaluation", evaluation)

    def __getitem__(self, key):
        value = self._data[key]
        return value.get(self._evaluation) if isinstance(value, Entry) else value

    def _rows(self):
        return self.items()

    def __contains__(self, key):
        return key in self._data

    def score(self, key):
        return candidate_score(self._data[key], key)


class Results(MutableMapping):
    def __init__(self, data, *, evaluation=False):
        self.entries = dict(data._data if isinstance(data, View) else data)
        self.evaluation = evaluation

    def __getitem__(self, key):
        value = self.entries[key]
        return value.get(self.evaluation) if isinstance(value, Entry) else value

    def __setitem__(self, key, value):
        self.entries[key] = value

    def __delitem__(self, key):
        del self.entries[key]

    def __len__(self):
        return len(self.entries)

    def __contains__(self, key):
        return key in self.entries

    def __iter__(self):
        return iter(self.entries)

    def snapshot(self):
        return View(self.entries, self.evaluation)

    def schedule(self, key):
        value = self.entries[key]
        return value.schedule() if isinstance(value, Entry) else value.schedule

    def feedback(self, key):
        value = self.entries[key]
        if isinstance(value, Entry) and isinstance(value.stored, Binary):
            value.archive.metrics["feedback_reads"] += 1
            return value.stored.hints
        return self[key].records

    def score(self, key):
        return candidate_score(self.entries[key], key)
