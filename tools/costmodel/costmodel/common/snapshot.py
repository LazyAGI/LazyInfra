"""Bounded value inspection, alias-preserving snapshots and typed expansion keys."""

from __future__ import annotations

import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass

from .. import native
from ..dsl import EnumValue, OwnerRef

# Native vector properties are read-only views of list-valued fields.
_SEQUENCES = (list, tuple, native.SequenceView)


@dataclass(frozen=True)
class Size:
    depth: int
    visits: int
    key_bytes: int
    copy_bytes: int


@dataclass(frozen=True)
class Edge:
    parent: Edge | None
    index: int


def location(where):
    path = []
    while where is not None:
        path.append(where.index)
        where = where.parent
    return path[::-1]


class ValueBudget:
    _hold = staticmethod(native._hold)
    _limit_error = MemoryError

    def __init__(self, *, depth=128, visits=1 << 27, key_bytes=1 << 30, copy_bytes=None):
        if copy_bytes is None:
            copy_bytes = native._host_usage()[0]
        self.value_limits = Size(depth, visits, key_bytes, copy_bytes)
        self._storage = []

    def reserve(self, size):
        if not 0 <= size <= 2**64 - 1:
            raise self._limit_error("host allocation size overflow")
        return self._hold(size, getattr(self, "cache", None))

    def retain(self, size):
        self._storage.append(self.reserve(size))

    def check_depth(self, depth, where):
        if depth > self.value_limits.depth:
            raise ValueError(f"value depth exceeded at {location(where)}")

    def check_values(self, size, where):
        self.check_depth(size.depth, where)
        limit = self.value_limits
        if (
            size.visits > limit.visits
            or size.key_bytes > limit.key_bytes
            or size.copy_bytes > limit.copy_bytes
        ):
            raise ValueError(f"value expansion limit exceeded at {location(where)}")

    def charge_key(self, size):
        self.retain(4 * size.key_bytes + 32 * size.visits)


def _members(value):
    if isinstance(value, Mapping):
        items = []
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError("mapping keys must be strings")
            items.extend((key, child))
        return tuple(items)
    if type(value) in _SEQUENCES:
        return tuple(value)
    return ()


def _utf8(value):
    if value.isascii():
        return len(value)
    return sum(1 + (ord(c) >= 128) + (ord(c) >= 2048) + (ord(c) >= 65536) for c in value)


def _local_size(value, children):
    if isinstance(value, Mapping) or type(value) in _SEQUENCES:
        width = 9
    elif value is None:
        width = 1
    elif type(value) is bool:
        width = 2
    elif type(value) is int:
        width = 10 + (value.bit_length() + 7) // 8
    elif type(value) is float and math.isfinite(value):
        width = 9
    elif isinstance(value, str):
        width = 9 + _utf8(value)
    elif isinstance(value, OwnerRef):
        width = 17 + _utf8(value.alias) + _utf8(value.slot)
    else:
        raise TypeError(f"unsupported value type {type(value).__name__}")
    # Include both host representations, map nodes, key storage and conversion temporaries.
    return Size(1, 1, width, 256 + 128 * len(children) + 4 * width)


@dataclass
class Layout:
    order: list
    parts: dict
    total: Size
    unique_bytes: int
    storage: list


def inspect_values(raw, budget):
    order, parts, sizes, storage = [], {}, {}, []
    unique = 0
    stack = [(raw, False, None, 1)]
    while stack:
        value, done, where, depth = stack.pop()
        key = id(value)
        if not done:
            budget.check_depth(depth, where)
            if key in sizes:
                budget.check_depth(depth - 1 + sizes[key].depth, where)
                continue
            if key in parts:
                raise ValueError(f"circular reference at {location(where)}")
            count = 0
            if isinstance(value, Mapping):
                count = 2 * len(value)
            elif type(value) in _SEQUENCES:
                count = len(value)
            storage.append(budget.reserve(768 + 256 * count))
            children = parts[key] = _members(value)
            if len(children) != count:
                raise ValueError("container changed during inspection")
            stack.append((value, True, where, depth))
            for index in reversed(range(count)):
                edge = Edge(where, index)
                budget.check_depth(depth + 1, edge)
                stack.append((children[index], False, edge, depth + 1))
            continue
        children = parts[key]
        size = _local_size(value, children)
        unique += size.copy_bytes
        height, visits, encoded, copied = 1, 1, size.key_bytes, size.copy_bytes
        for child in children:
            sub = sizes[id(child)]
            height = max(height, sub.depth + 1)
            visits += sub.visits
            encoded += sub.key_bytes
            copied += sub.copy_bytes
        size = Size(height, visits, encoded, copied)
        budget.check_values(size, where)
        sizes[key] = size
        order.append(value)
    return Layout(order, parts, sizes[id(raw)], unique, storage)


def snapshot(raw, budget):
    layout = inspect_values(raw, budget)
    budget.retain(layout.unique_bytes)
    copies = {}
    for value in layout.order:
        children = [copies[id(v)] for v in layout.parts[id(value)]]
        if isinstance(value, Mapping):
            result = dict(zip(children[::2], children[1::2]))
        elif type(value) in (list, native.SequenceView):
            result = children
        elif type(value) is tuple:
            result = tuple(children)
        else:
            result = value
        copies[id(value)] = result
    return copies[id(raw)]


def snapshot_arguments(raw, budget):
    if not isinstance(raw, Mapping):
        raise TypeError("arguments must be a mapping")
    return snapshot(raw, budget)


def _length(n):
    return n.to_bytes(8, "big")


def _text(value):
    data = value.encode()
    return _length(len(data)) + data


def _encode(value, children):
    if isinstance(value, Mapping):
        return b"m" + _length(len(children))
    if type(value) in _SEQUENCES:
        return (b"t" if type(value) is tuple else b"l") + _length(len(children))
    if value is None:
        return b"n"
    if type(value) is bool:
        return b"b" + bytes([value])
    if type(value) is int:
        width = (value.bit_length() + 7) // 8
        return b"i" + bytes([value < 0]) + _length(width) + abs(value).to_bytes(width, "big")
    if type(value) is float:
        return b"d" + struct.pack(">d", value)
    if isinstance(value, OwnerRef):
        return b"r" + _text(value.alias) + _text(value.slot)
    if type(value) is str:
        return b"s" + _text(value)
    if type(value) is EnumValue:
        return b"e" + _text(value)
    # Formal.check compares exact types. No other str subclass can safely
    # use either of the two lexical types in a reusable template key.
    raise TypeError(f"unsupported template value type {type(value).__name__}")


def typed(env, budget, *, with_size=False):
    layout = inspect_values(env, budget)
    budget.charge_key(layout.total)
    result = bytearray()
    stack = [env]
    while stack:
        value = stack.pop()
        children = layout.parts[id(value)]
        result.extend(_encode(value, children))
        stack.extend(reversed(children))
    encoded = bytes(result)
    return (encoded, layout.total) if with_size else encoded
