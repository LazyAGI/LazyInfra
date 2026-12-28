"""Read-only public D08 projections. The C++ result owns all pages and indexes."""
from dataclasses import dataclass, replace
from functools import cached_property
from weakref import ref

from ..common.contracts import Failure, FrozenMap, TupleView
from ..planning.columns import MemoryLimit, _budget, holding, native
from .result_pages import restore_terminals
from .run_record import RunRecord


def _read(operation, *args, **kwargs):
    try:
        if _budget.get():
            with holding("D08.read", 0):
                return operation(*args, **kwargs)
        return operation(*args, **kwargs)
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
        hash(key)  # Unhashable inputs must not be serialized as valid tuple keys.
        try:
            return _read(self._handle.get, self._signal, key)
        except TypeError as exc:
            raise KeyError(key) from exc

    def _rows(self):
        return self.items()


@dataclass(frozen=True, eq=False)
class Changes(TupleView):
    handle: object
    boundaries: tuple

    def __len__(self):
        return len(self.handle)

    @cached_property
    def _terminals(self):
        return {s: s for b in self.boundaries for s in b.terminals}

    def __getitem__(self, key):
        indices = range(len(self))[key]
        if isinstance(indices, range):
            return tuple(self[i] for i in indices)
        event = _read(self.handle.at, indices)
        if event.kind in ("publish", "update"):
            return restore_terminals(event, self._terminals)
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
    return run_record(_read(native.open_result, blocks, mapped=mapped, **_budget.get()))


def evaluation_digest(evaluation, *, summary, fd=-1):
    from ..planning.archive import BLOCK, _parts
    from ..planning.columns import budget_options

    handles = [record.changes.handle for record in evaluation.records]
    envelope = replace(evaluation, records=(), schedule=None, work=None)
    lock = evaluation.schedule
    parts = None if summary or lock is None else _parts(lock, BLOCK)
    return _read(native.evaluation_digest, envelope, handles, summary, parts,
                 _parts(evaluation.work, BLOCK), fd, **budget_options(bool(lock and lock.ordinary)))
