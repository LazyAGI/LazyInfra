"""Read-only public D08 projections. The C++ result owns all pages and indexes."""
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from weakref import ref

from ..common.contracts import Failure, FrozenMap, SnapshotView, dumps
from ..planning.columns import MemoryLimit, _budget, holding, native
from .run_record import RunRecord


def _read(operation, *args):
    try:
        if _budget.get():
            with holding("D08.read", 0):
                return operation(*args)
        return operation(*args)
    except MemoryError as exc:
        raise MemoryLimit(Failure("INCOMPLETE", "host_memory", str(exc))) from exc


class _Index(FrozenMap):
    __slots__ = ("_handle", "_signal")

    def __init__(self, handle, signal=False):
        object.__setattr__(self, "_handle", handle)
        object.__setattr__(self, "_signal", signal)

    def __len__(self):
        return self._handle.length(self._signal)

    def __iter__(self):
        for i in range(len(self)):
            yield _read(self._handle.key, self._signal, i)

    def __getitem__(self, key):
        return _read(self._handle.get, self._signal, key)

    def _rows(self):
        return self.items()


@dataclass(frozen=True, eq=False)
class Changes(Sequence, SnapshotView):
    handle: object
    boundaries: tuple

    def __len__(self):
        return len(self.handle)

    def __eq__(self, other):
        return (isinstance(other, Sequence) and len(self) == len(other)
                and all(a == b for a, b in zip(self, other)))

    def __hash__(self):
        return hash(self.snapshot())

    def __reduce__(self):
        return tuple, (self.snapshot(),)

    def snapshot(self):
        return tuple(self)

    @cached_property
    def _terminals(self):
        return {s: s for b in self.boundaries for s in b.terminals}

    def __getitem__(self, key):
        indices = range(len(self))[key]
        if isinstance(indices, range):
            return tuple(self[i] for i in indices)
        event = _read(self.handle.at, indices)
        # Preserve the original terminal/execution alias even across page cuts.
        if event.kind == "publish":
            signal = event.detail["signal"]
            target = self._terminals.get(signal)
            if (hasattr(target, "execution") and dumps(target) == dumps(signal)
                    and dumps(event.instance) == dumps(target.execution)):
                return replace(event, instance=target.execution, detail=dict(event.detail, signal=target))
        elif event.kind == "update" and "terminals" in event.detail:
            terminals = tuple(self._terminals.get(s, s) for s in event.detail["terminals"])
            if dumps(terminals) == dumps(event.detail["terminals"]):
                return replace(event, detail=dict(event.detail, terminals=terminals))
        return event

    def select(self, kind, instance):
        return tuple(self[i] for i in _read(self.handle.select, kind, instance))

    def view(self, index):
        data = _read(self.handle.raw, range(len(self))[index])
        return memoryview(native.Column(data, len(data)))

    def wire_parts(self):
        yield b'["list",['
        for page in range(self.handle.pages):
            if page:
                yield b','
            yield _read(self.handle.wire_page, page)
        yield b']]'

    @property
    def metrics(self):
        return self.handle.metrics

    @cached_property
    def facts(self):
        return _read(self.handle.facts)

    def blocks(self):
        for number in range(self.handle.pages + 1):
            yield memoryview(_read(self.handle.block, number))


def is_native(record):
    # dataclasses.replace and unpickling must never inherit the handle's identity.
    owner = getattr(record, "_native_owner", None)
    return (owner is not None and owner[0]() is record
            and all(getattr(record, name) is value for name, value in owner[1].items()))


def run_record(handle):
    def field(name):
        return _read(handle.field, name)

    boundaries = field("boundaries")
    record = RunRecord(field("plan"), field("sequence"), field("source"),
                       Changes(handle, boundaries), _Index(handle), boundaries, _Index(handle, True),
                       field("peaks"), field("stats"), field("time_ns"), field("failure"))
    record.__dict__["fingerprint"] = handle.fingerprint
    record.__dict__["_native_owner"] = ref(record), record.__getstate__()
    return record


def restore(blocks, *, mapped=True):
    try:
        return run_record(native.open_result(blocks, mapped=mapped, **_budget.get()))
    except MemoryError as exc:
        raise MemoryLimit(Failure("INCOMPLETE", "host_memory", str(exc))) from exc


def evaluation_digest(evaluation, *, summary, fd=-1):
    from ..planning.archive import BLOCK, _parts
    from ..planning.columns import budget_options

    handles = [record.changes.handle for record in evaluation.records]
    envelope = replace(evaluation, records=(), schedule=None, work=None)
    lock = evaluation.schedule
    parts = None if summary or lock is None else _parts(lock, BLOCK)
    try:
        return native.evaluation_digest(envelope, handles, summary, parts, _parts(evaluation.work, BLOCK), fd,
                                        **budget_options(bool(lock and lock.ordinary)))
    except MemoryError as exc:
        raise MemoryLimit(Failure("INCOMPLETE", "host_memory", str(exc))) from exc
