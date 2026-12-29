"""Freeze expert choices in logical position order, independently of rank placement."""
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from itertools import count
from math import ceil
from typing import Optional

from ..common.contracts import FrozenRecord, InputError, validate
from ..common.units import ratio


class Route(FrozenRecord):
    experts: tuple
    gates: Optional[tuple] = None
    valid: bool = True
    dropped: tuple = ()

    def active(self):
        if self.valid:
            yield from ((i, expert) for i, expert in enumerate(self.experts) if i not in self.dropped)

    def __post_init__(self):
        if self.gates is None:
            k = len(self.experts)
            object.__setattr__(self, "gates", (Fraction(1, k),) * k if k else ())
        super().__post_init__()


class RouteTable(FrozenRecord):
    mode: str
    assumed: bool
    rows: tuple
    histogram: tuple
    target_ratio: Optional[Fraction]
    ratio: Optional[Fraction]
    seed: int
    hot: tuple = ()


def fraction(value, path, reason):
    try:
        return ratio(value)
    except (ValueError, ZeroDivisionError):
        raise InputError(reason, path, str(value), "finite rational") from None


def _items(values, path):
    validate(isinstance(values, Sequence) and not isinstance(values, (str, bytes)), "sequence", path)
    return tuple(values)


def balanced_counts(total, slots):
    base, extra = divmod(total, slots)
    return (base + 1,) * extra + (base,) * (slots - extra)


def _plan(n, mode, spec, path, experts, choices):
    total = n * choices
    if mode == "target":
        targets = _items(spec.get("targets", ()), path + ".targets")
        validate(len(targets)==experts and all(type(x) is int and 0<=x<=n for x in targets),
                 "target_range", path + ".targets", targets, f"{experts} integers in [0,{n}]")
        actual = sum(targets)
        validate(actual == total, "target_total", path + ".targets", actual, total)
        return targets, None, ()
    if not n or mode == "balanced":
        return balanced_counts(total, experts), Fraction(1) if n else None, ()
    rho = fraction(spec.get("rho"), path + ".rho", "ratio")
    limit = Fraction(experts, choices)
    validate(1 <= rho <= limit, "ratio", path + ".rho", rho, f"[1,{limit}]")
    h = spec.get("h", 1)
    validate(type(h) is int and 1 <= h < experts, "hot_count", path + ".h", h, f"[1,{experts})")
    hot = _items(spec.get("hot", range(h)), path + ".hot")
    selected = set(hot) if all(type(i) is int and 0 <= i < experts for i in hot) else set()
    validate(len(hot) == h == len(selected), "hot_ids", path + ".hot", hot, f"{h} distinct ids in [0,{experts})")
    if rho == 1:
        return balanced_counts(total, experts), rho, ()
    peak = ceil(rho * total / experts)
    extra = peak * len(hot)
    validate(peak <= n and extra <= total, "unrealizable", path + ".hot", extra, f"at most {total} assignments")
    cold = iter(balanced_counts(total - extra, experts - len(hot)))
    return tuple(peak if i in selected else next(cold) for i in range(experts)), rho, hot


def _choices(targets, n, offset, choices):
    gates = (Fraction(1, choices),) * choices
    # Each demand bucket is a bitset of expert ids. Defer reinsertion until
    # the row is complete to forbid selecting the same expert twice.
    buckets = defaultdict(int)
    for expert, remaining in enumerate(targets):
        if remaining:
            buckets[remaining] |= 1 << expert
    for i in range(n):
        start = (offset + i) % len(targets)
        chosen = []
        for _ in range(choices):
            demand = max(buckets)
            ids = buckets[demand]
            eligible = ids & (-1 << start) or ids
            bit = eligible & -eligible
            buckets[demand] ^= bit
            if not buckets[demand]:
                del buckets[demand]
            chosen.append((bit, demand - 1))
        for bit, remaining in chosen:
            if remaining:
                buckets[remaining] |= bit
        yield Route(tuple(bit.bit_length() - 1 for bit, _ in chosen), gates)


def _actual(rows, positions, path):
    if isinstance(rows, Mapping):
        validate(set(rows) == set(positions), "position_mismatch", path, len(rows), "one row per position")
        rows = tuple(rows[p] for p in positions)
    rows = _items(rows, path)
    validate(len(rows) == len(positions), "row_count", path, len(rows), len(positions))
    for i, row in enumerate(rows):
        loc = f"{path}[{i}]"
        if isinstance(row, Route):
            row = vars(row)
        validate(isinstance(row,Mapping) and type(row.get("valid")) is bool,
                 "valid_flag", loc, row, "expert ids, gates and a boolean valid flag")
        gates = tuple(fraction(x, loc, "gate") for x in _items(row.get("gates", ()), loc + ".gates"))
        yield Route(_items(row.get("experts", ()), loc + ".experts"), gates, row["valid"],
                    _items(row.get("dropped", ()), loc + ".dropped"))


def route_shape(shape, path):
    validate(isinstance(shape, (tuple, list)) and len(shape) == 2 and all(type(n) is int for n in shape)
             and 0 < shape[1] <= shape[0], "routing_shape", path, shape, "0 < choices <= experts")
    return tuple(shape)


def build_routes(positions, layer, step, spec, seed=0, path="routes", *, shape):
    experts, choices = route_shape(shape, path)
    n = len(positions)
    spec = {} if spec is None else spec
    validate(isinstance(spec, Mapping), "routing", path, spec, "object")
    assumed = "mode" not in spec
    capacity = spec.get("capacity")
    if "capacity" in spec:
        validate(type(capacity) is int and capacity>=0 and spec.get("overflow")=="drop",
                 "capacity", path, capacity, "nonnegative slots per expert, overflow=drop")
        spec = {k: v for k, v in spec.items() if k not in ("capacity", "overflow")}
    validate(not assumed or spec.keys() <= {"seed","mean"}, "mode", path+".mode",
             required="declare the intended routing mode")
    mode = spec.get("mode", "balanced")
    fields = {"balanced": {"mean"}, "actual": {"rows"}, "joint": {"rows"},
              "skew": {"rho", "h", "hot"}, "target": {"targets"}}
    validate(isinstance(mode, str) and mode in fields, "mode", path + ".mode", mode,
             "actual, joint, balanced, skew or target")
    validate(spec.keys() <= fields[mode] | {"mode","seed"},
             "mode_conflict", path, tuple(spec), f"parameters for {mode} only")
    seed = spec.get("seed", seed)
    validate(type(seed) is int and seed >= 0, "seed", path + ".seed", seed, "nonnegative integer")
    if mode in ("actual", "joint"):
        rows = tuple(_actual(spec.get("rows"), positions, path + ".rows"))
        counts, rho, hot = histogram(rows, experts, choices, path), None, ()
    else:
        # With r rows left, _choices consumes all experts with demand r before any smaller demand.
        counts, rho, hot = _plan(n, mode, spec, path, experts, choices)
        rows = tuple(_choices(counts, n, layer + step + seed, choices))
    if capacity is not None and max(counts) > capacity:
        # Preserve original top-k slots for the inverse map. Admit in logical position order.
        arrivals = [count() for _ in range(experts)]
        rows = tuple(replace(row, dropped=row.dropped + tuple(slot for slot, expert in row.active()
                                                             if next(arrivals[expert]) >= capacity)) for row in rows)
        counts = tuple(min(capacity,n) for n in counts)
    total = sum(counts)
    skew = Fraction(max(counts) * experts, total) if total else None
    return RouteTable(mode, assumed, rows, counts, rho, skew, seed, hot)


def histogram(rows, experts, choices, path):
    histogram = [0] * experts
    for index, row in enumerate(rows):
        loc = f"{path}.rows[{index}]"
        validate(len(row.gates) == choices, "gate", loc, row.gates, f"{choices} weights")
        ids = row.experts
        if row.dropped:
            validate(all(type(i) is int and 0 <= i < choices for i in row.dropped)
                     and len(set(row.dropped)) == len(row.dropped), "dropped_slots", loc, row.dropped)
        validate(len(ids) == choices and all(type(e) is int and 0 <= e < experts for e in ids) and len(set(ids)) == choices,
                 "expert_selection", loc, ids, f"{choices} distinct expert ids in [0,{experts})")
        for _, expert in row.active():
            histogram[expert] += 1
    return tuple(histogram)
