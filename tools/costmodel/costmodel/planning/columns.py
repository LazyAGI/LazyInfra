"""Immutable native columns and projections for the planning layer."""
import gc
import sys
import threading
from array import array
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from weakref import WeakValueDictionary

import _lazyinfra_costmodel as native

from ..common.contracts import Failure, FrozenMap, Incompatible, InputError, SnapshotView, require


COLUMN_BYTES = 1_024_000_000
COMPACT_BYTES = 8 * 2**30
RESERVE_BYTES = 8_388_608

_budget = native._memory_budget
_verified = WeakValueDictionary()


@contextmanager
def memory_budget(limit=COLUMN_BYTES, *, reserve=RESERVE_BYTES, pending=0):
    token = _budget.set(dict(limit=limit, reserve=reserve, pending=pending))
    try:
        yield
    finally:
        _budget.reset(token)


def certify(obj):
    # A flag copied from a previous instance cannot establish identity.
    _verified[id(obj)] = obj


def certified(obj):
    return _verified.get(id(obj)) is obj


class MemoryLimit(Incompatible, InputError):
    def __init__(self, failure):
        self.failure = failure
        ValueError.__init__(self, str(failure))


def checked(value):
    if isinstance(value, Failure):
        raise MemoryLimit(value)
    return value


def budget_options(ordinary):
    """Derive the default from the original graph, even after materialization."""
    options = _budget.get()
    if options:
        if ordinary and options["limit"] > COMPACT_BYTES:
            return dict(options, limit=COMPACT_BYTES)
        return options
    return dict(limit=COMPACT_BYTES if ordinary else COLUMN_BYTES, reserve=RESERVE_BYTES, pending=0)


_collecting = False


def _retry_admission(result, point, growth, options, retain):
    """Collect once only for an unreserved, default-budget RSS refusal."""
    global _collecting
    limit = options["limit"]
    if (_budget.get() or _collecting or sys.exception() is not None or sys.is_finalizing()
            or not gc.isenabled() or threading.current_thread() is not threading.main_thread()):
        raise MemoryLimit(result)
    if (type(point) is not str or type(growth) is not int or result.location != point
            or result.reason != "host_memory" or result.status != "INCOMPLETE"
            or result.actual != limit or type(result.required) is not int or result.required < limit):
        raise MemoryLimit(result)

    _collecting = True
    try:
        request = options["reserve"] + growth
        usage = native._host_usage()
        if usage["promises"] or request >= limit or usage["rss"] + request < limit:
            raise MemoryLimit(result)
        # The failed reservation owns neither a promise nor the native gate.
        # Finalizers can re-enter and other threads can acquire new promises.
        native._collect_garbage()
        if _budget.get():
            raise MemoryLimit(result)
        if retain:
            options = dict(options, retain=True)
        return checked(native.admit(point, growth, **options))
    finally:
        _collecting = False


def admit(point, growth=0, *, ordinary=False):
    options = budget_options(ordinary)
    result = native.admit(point, growth, **options)
    if isinstance(result, Failure):
        return _retry_admission(result, point, growth, options, False)
    return result


def promise(point, growth, *, ordinary=False):
    options = budget_options(ordinary)
    result = native.admit(point, growth, retain=True, **options)
    if isinstance(result, Failure):
        return _retry_admission(result, point, growth, options, True)
    return result


@contextmanager
def holding(point, growth, *, ordinary=False):
    """Reserve a bounded phase across GIL releases, including failed attempts."""
    options = budget_options(ordinary)
    token = promise(point, growth, ordinary=ordinary)
    try:
        with token, memory_budget(**options):
            yield
    finally:
        token.close()


def column(data, code):
    if not isinstance(data, bytes):
        data = data.tobytes() if isinstance(data, array) else array(code, data).tobytes()
    values = memoryview(data).cast(code)
    return native.Column(values, len(values))


def view(handle, name):
    return memoryview(handle.column(name))


@dataclass(frozen=True, eq=False)
class Projection(Sequence):
    """Virtual sequence indexed by physical row, without per-row Python objects."""
    rows: object
    lookup: object

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return tuple(map(self.lookup, self.rows[key]))
        return self.lookup(self.rows[key])

    def __iter__(self):
        return map(self.lookup, self.rows)

    def __buffer__(self, flags):
        return memoryview(bytes(iter(self)))


# Keep the original D05 field names, widths and byte order for archival data.
WIRE = dict.fromkeys(("rank", "demand", "parents", "offset", "profile", "peer", "layer", "wave",
                      "block", "node", "reads", "persistent", "ends", "uses"), "I")
WIRE.update(duration="Q", released="Q", allowed="Q", slots="Q", group="i")


class PackedData(FrozenMap):
    """Back the historical byte mapping with the canonical sealed columns."""
    __slots__ = ("handle",)

    def __init__(self, handle):
        object.__setattr__(self, "handle", handle)

    def __len__(self):
        return len(WIRE)

    def __iter__(self):
        return iter(sorted(WIRE))

    def _rows(self):
        return self.items()

    def __getitem__(self, name):
        return WIRE[name], b"".join(self.chunks(name))

    def chunks(self, name):
        rows = self.handle
        size = len(view(rows, name)) if name in ("parents", "offset") else len(rows) + (name == "ends")
        prefix = 0
        for first in range(0, size, 32768):
            last = min(size, first + 32768)
            block = checked(rows.chunk(name, first, last, prefix))
            if name == "ends" and last < size:
                prefix = memoryview(block).cast("I")[-1] + view(rows, "read_count")[last-1]
            yield block

    def signatures(self):
        result = {}
        for name, code in WIRE.items():
            state = sha256()
            for block in self.chunks(name):
                state.update(block)
            result[name] = code, state.hexdigest()
        return result


class RowBatch:
    """Only one emission page and the lowering pass's random access fields are mutable."""
    def __init__(self):
        self.batch_size = self._batch_capacity()
        self.draft = native.RowDraft()
        self.rows = array("I")
        self.parents = array("I")
        self.profile = array("I")
        self.users = bytearray()
        self.layer = array("I")
        self.node = array("I")

    @staticmethod
    def _batch_capacity():
        size = 4096
        while True:
            try:
                admit("graph.batch", size * 256)
                return size * 10
            except MemoryLimit:
                if size == 1:
                    raise
                size //= 2

    def append(self, rank, dest, profile, persistent, layer, wave, block, node, reads, after):
        if len(self.rows) >= self.batch_size:
            self.flush()
        self.profile.append(profile)
        self.layer.append(layer)
        self.node.append(node)
        self.users.append(0)
        self.rows.extend((rank, dest, profile, persistent, layer, wave, block, node,
                          len(reads), len(reads)+len(after)))
        self.parents.extend(reads)
        self.parents.extend(after)
        for source in reads:
            self.users[source] = 1

    def flush(self):
        with holding("graph.flush", 4 * (len(self.rows) + len(self.parents))):
            checked(self.draft.extend(self.rows.tobytes(), self.parents.tobytes(), **_budget.get()))
        self.rows = array("I")
        self.parents = array("I")
        self.batch_size = self._batch_capacity()

    def seal(self, profiles, estimates, roots=None):
        self.flush()
        del self.profile, self.layer, self.node, self.users
        admit("graph.seal", 32 * len(profiles))
        fields = dict(profile_size=column((p["size"] for p in profiles), "Q"),
                      profile_duration=column((duration for duration, _ in estimates), "Q"),
                      profile_demand=column((sm for _, sm in estimates), "I"))
        from .extension import annotations
        return PackedData(checked(self.draft.seal(fields, details=annotations(roots or {}, profiles),
                                                   **budget_options(False))))


def seal_legacy(c, profiles, roots):
    admit("graph.legacy", 24 * len(c.rank) + 8 * len(c.parents))
    estimates = [(0, 0)] * len(profiles)
    seen = bytearray(len(profiles))
    for i, profile in enumerate(c.profile):
        pair = c.duration[i], c.demand[i]
        require(not seen[profile] or pair == estimates[profile], "profile", i, pair)
        estimates[profile] = pair
        seen[profile] = 1
    fields = {key: column(getattr(c, key).tobytes(), "I") for key in
              ("rank", "peer", "profile", "persistent", "layer", "wave", "block", "node",
               "offset", "parents", "reads", "group")}
    fields.update(ordered_ports=column(b"", "B"), allowed=column(c.allowed.tobytes(), "Q"),
                  profile_size=column((p["size"] for p in profiles), "Q"),
                  profile_duration=column((t for t, _ in estimates), "Q"),
                  profile_demand=column((d for _, d in estimates), "I"))
    from .extension import annotations
    return checked(native.seal_base(fields, details=annotations(roots, profiles), **budget_options(False)))


def bind_columns(base, schedule, lanes, tail, context=None):
    ordinary = base.packed is None
    admit("bind.seal", 4 * len(lanes), ordinary=ordinary)
    order = schedule.order or array("I", (base.columns.index[k] for row in schedule.queues.values() for k in row))
    fields = dict(order=column(order, "I"), lane=column(lanes, "B"),
                  tail=column(tail, "I"))
    if schedule.gates:
        parents = array("I")
        offsets = array("I", [0])
        for i in range(len(lanes)):
            parents.extend(schedule.gate_parents.get(i, ()))
            offsets.append(len(parents))
        fields.update(gate_offset=column(offsets, "I"), gate_parent=column(parents, "I"))
    c = base.columns
    if schedule.multiqueue or len(schedule.queues) != len(base.ranks):
        threads = array("I", [0]) * len(lanes)
        for tid, row in enumerate(schedule.queues.values()):
            ids = memoryview(row).cast("I") if base.packed else map(c.index.__getitem__, row)
            for i in ids:
                threads[i] = tid
        fields["thread"] = column(threads, "I")
    details = None
    if context:
        from .binding import launch_columns
        domain, *tables = context
        extra, details = launch_columns(domain, schedule, lanes, tail, *tables)
        fields.update(extra)
    from .projection import NamedRows
    handle = c.handle.packed.columns.handle if type(c.handle) is NamedRows else c.handle
    return checked(native.bind_view(handle, fields, details=details, **budget_options(ordinary)))

@dataclass(frozen=True, eq=False)
class Ordinals(Sequence, SnapshotView):
    """A queue span, a linked FIFO or a filtered set of synchronization commands."""
    rows: object
    head: int = -1
    count: int = 0
    mask: object = None
    rank: int = -1

    def __iter__(self):
        if self.mask is not None:
            return (i for i in self.rows if self.mask[i])
        if self.head != -1:
            return self._stream()
        return iter(self.rows)

    def _stream(self):
        i = self.head
        for _ in range(self.count):
            yield i
            i = self.rows[i]-1

    def __len__(self):
        if self.mask is not None:
            return sum(1 for _ in self)
        return self.count if self.head != -1 else len(self.rows)

    def __getitem__(self, key):
        if self.head == -1 and self.mask is None:
            return tuple(self.rows[key]) if isinstance(key, slice) else self.rows[key]
        if isinstance(key, slice) or key < 0:
            return tuple(self)[key]
        for pos, row in enumerate(self):
            if pos == key:
                return row
        raise IndexError(key)

    def __eq__(self, other):
        return (isinstance(other, Sequence) and len(self) == len(other) and
                all(a == b for a, b in zip(self, other)))

    def snapshot(self):
        return tuple(self)

    def __reduce__(self):
        return tuple, (self.snapshot(),)
