"""Read bounded projections without rebuilding public Change or instruction objects."""
from dataclasses import replace
from typing import NamedTuple

from ..common.contracts import FrozenMap, SnapshotView
from ..planning.columns import native
from ..planning.projection import RowMap
from ..simulation.native_records import is_native


class EventLower(FrozenMap, SnapshotView):
    __slots__ = ("_owner",)

    def __init__(self, owner):
        object.__setattr__(self, "_owner", owner)

    def __getitem__(self, key):
        return self._owner.lookup(key)

    def __len__(self):
        return len(self._owner)

    def __iter__(self):
        return map(self._owner.key, range(len(self)))

    def _rows(self):
        return self.items()

    def snapshot(self):
        return FrozenMap(self)

    def wire_parts(self):
        yield b'["map",['
        for start in range(0, len(self), 256):
            if start:
                yield b","
            yield self._owner.page(start)
        yield b"]]"


class Template(NamedTuple):
    id: object
    phase: str
    kind: str
    attrs: dict
    cost: object


def template(base, key, *, cost=False):
    if base.packed is not None:
        profile = base.columns.profile[key.call]
        return replace(base.packed.prototypes[profile], id=key)
    if isinstance(base.instructions, RowMap):
        columns = base.columns
        return Template(key, *native.timeline_template(columns.handle, columns.index[key], cost))
    return base.instructions[key]


def physical_stages(base, detailed):
    if base.packed is not None:
        # Packed prototypes share the implicit (0, 0) stage when traced.
        return dict.fromkeys(base.columns.rank, 0) if detailed else {}
    if not isinstance(base.instructions, RowMap):
        return {t.id.rank: t.stage[0] for t in base.instructions.values() if t.stage}
    columns = base.columns
    stages = {}
    for row in reversed(base.instructions.keys_view.rows):
        rank = columns.rank[row]
        if rank not in stages and (stage := columns.handle.field(row, "stage")):
            stages[rank] = stage[0]
            if len(stages) == len(base.ranks):
                break
    return stages


class Row(NamedTuple):
    kind: str
    instance: object
    time_ns: int
    ordinal: int
    detail: dict


def projected(record, **fields):
    """Only for requested drill-down. Keep each query's instance aliases stable."""
    if not is_native(record):
        for event in record.changes:
            if event.kind not in fields:
                continue
            if event.kind == "bind" and "bound_cost" in fields["bind"]:
                yield Row(event.kind, event.instance, event.time_ns, event.ordinal,
                          {"bound_cost": event.detail["instruction"].cost})
            else:
                yield event
        return
    owner = record.changes.handle
    keys = {0: None}
    for page in range(owner.pages):
        for kind, key, time, ordinal, detail in native.timeline_rows(owner, page, fields):
            if key not in keys:
                keys[key] = native.timeline_instance(owner, key - 1)
            yield Row(kind, keys[key], time, ordinal, detail)
