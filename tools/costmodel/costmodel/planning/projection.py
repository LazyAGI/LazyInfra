"""Read-only D01 projections over the verified physical row space."""
from array import array
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..common.contracts import FrozenMap, InstructionId, TupleView, _compact_json, _encode, sort_key
from .columns import Projection


def ordinals(ids):
    if not isinstance(ids, array) or ids.typecode != "I":
        ids = array("I", ids)
    return memoryview(ids.tobytes()).cast("I")


def key_order(keys):
    ordered = ordinals(sorted(range(len(keys)), key=lambda i: sort_key(keys[i])))
    positions = array("I", [0]) * len(keys)
    for rank, i in enumerate(ordered):
        positions[i] = rank
    return ordered, positions


def _wire_page(lookup, rows):
    return _compact_json([_encode(lookup(i)) for i in rows])[1:-1].encode()


@dataclass(frozen=True, eq=False)
class Items(TupleView):
    owner: object
    rows: object
    field: str = "id"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, position):
        if isinstance(position, slice):
            return tuple(self.at(i) for i in self.rows[position])
        return self.at(self.rows[position])

    def at(self, i):
        if self.field == "id":
            return self.owner.field(i, "id")
        return self.owner.instruction(i)

    def __iter__(self):
        return map(self.at, self.rows)

    def wire_parts(self):
        yield b'["list",['
        for start in range(0, len(self.rows), 256):
            if start:
                yield b','
            if self.field == "id":
                yield self.owner.key_wire(self.rows[start:start+256])
            else:
                yield _wire_page(self.at, self.rows[start:start+256])
        yield b']]'

    __hash__ = TupleView.__hash__

    def __eq__(self, other):
        if isinstance(other, Items) and self.owner is other.owner and self.field == other.field:
            return self.rows == other.rows or len(self) == len(other) and all(
                a == b for a, b in zip(self.rows, other.rows))
        return super().__eq__(other)


def row_ids(columns, sequence):
    """Use physical ordinals only within the same verified key space."""
    if isinstance(sequence, Items) and sequence.field == "id" and sequence.owner is columns.handle:
        return sequence.rows
    return map(columns.index.__getitem__, sequence)


@dataclass(frozen=True, eq=False)
class GeneratedKeys(Mapping):
    """Resolve the original typed name without a second per-row key table."""
    packed: object

    def __len__(self):
        return len(self.packed.columns.keys)

    def __iter__(self):
        return map(self.packed.key, self.packed.columns.keys)

    def __getitem__(self, key):
        if isinstance(key, InstructionId) and isinstance(key.call, int):
            i = int(key.call)
            if 0 <= i < len(self) and key == self.packed.key(i):
                return i
        raise KeyError(key)


@dataclass(frozen=True, eq=False)
class NamedRows:
    """Temporary D01 view over a verified physical row space."""
    instruction: object
    sort_positions: memoryview

    @property
    def packed(self):
        return self.instruction.packed

    def column(self, name):
        if name == "sort_key":
            return self.sort_positions
        return self.packed.columns.handle.column(name)

    def field(self, row, name):
        if name == "id":
            return self.packed.key(row)
        return getattr(self.instruction(row), name)

    def key_wire(self, ids):
        return _wire_page(self.packed.key, ids)

    def policy(self, row):
        return {"schedule": self.attribute(row, "schedule")}

    def attribute(self, row, name):
        if name == "schedule":
            return self.instruction.schedule
        return self.instruction(row).attrs.get(name)


class RowIndex(Mapping):
    """Resolve the common (rank, call) addressing rule and exact sparse exceptions."""
    def __init__(self, keys, original):
        self._keys = keys
        rows = {}
        for i, k in enumerate(original):
            rows.setdefault(k.rank, []).append(i)
        ranks, irregular = {}, {}
        for rank, indices in rows.items():
            if all(original[i].call < len(indices) for i in indices):
                inverse = array("I", [0]) * len(indices)
                for i in indices:
                    inverse[original[i].call] = i
                if all(inverse[original[i].call] == i for i in indices):
                    ranks[rank] = ordinals(inverse)
                    continue
            irregular[rank] = ordinals(sorted(indices, key=lambda i: sort_key(original[i])))
        self.ranks = MappingProxyType(ranks)
        self.irregular = MappingProxyType(irregular)

    def __len__(self):
        return len(self._keys)

    def __iter__(self):
        return iter(self._keys)

    def __getitem__(self, key):
        if not isinstance(key, InstructionId):
            raise KeyError(key)
        rows = self.ranks.get(key.rank)
        if rows is not None:
            if key.call < len(rows):
                i = rows[key.call]
                if self._keys.owner.key_matches(i, key):
                    return i
        elif key.rank in self.irregular:
            rows = self.irregular[key.rank]
            pos = bisect_left(rows, sort_key(key), key=lambda i: sort_key(self._keys[i]))
            if pos < len(rows) and self._keys[rows[pos]] == key:
                return rows[pos]
        raise KeyError(key)


class RowMap(FrozenMap):
    """Map views preserve the legacy FrozenMap key order without retaining its entries."""
    __slots__ = ("keys_view", "index", "lookup")

    def __init__(self, keys, index, lookup):
        object.__setattr__(self, "keys_view", keys)
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "lookup", lookup)

    def __len__(self):
        return len(self.keys_view)

    def __iter__(self):
        return iter(self.keys_view)

    def __getitem__(self, key):
        return self.lookup(self.index[key])

    def __contains__(self, key):
        return key in self.index

    def values(self):
        return Projection(self.keys_view.rows, self.lookup)

    def _rows(self):
        return zip(self.keys_view, self.values())


@dataclass(frozen=True)
class PolicyRow:
    columns: object
    keys: object
    i: int

    @property
    def kind(self):
        return self.columns.kind[self.i]

    @property
    def predecessors(self):
        return tuple(self.keys[j] for j in self.columns.deps(self.i))

    @property
    def attrs(self):
        return self.columns.handle.policy(self.i)

    def __getattr__(self, name):
        if name not in ("id", "stages", "allocate", "provides", "requires"):
            raise AttributeError(name)
        return self.columns.handle.field(self.i, name)


class PolicyRows(Mapping):
    def __init__(self, columns, keys=None):
        self.columns = columns
        self.row_keys = columns.keys if keys is None else keys

    def __len__(self):
        return len(self.columns.keys)

    def __iter__(self):
        return iter(self.columns.ordered)

    def __contains__(self, key):
        return key in self.columns.index

    def __getitem__(self, key):
        return PolicyRow(self.columns, self.row_keys, self.columns.index[key])
