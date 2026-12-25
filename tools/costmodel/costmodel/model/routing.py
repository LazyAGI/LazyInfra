"""Freeze expert choices in logical position order, independently of rank placement."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from typing import Optional

from ..common.contracts import InputError, Record
from ..common.units import ratio


@dataclass(frozen=True)
class Route(Record):
    experts: tuple
    gates: Optional[tuple] = None
    valid: bool = True

    def __post_init__(self):
        if self.gates is None:
            k = len(self.experts)
            object.__setattr__(self, "gates", (Fraction(1, k),) * k if k else ())
        super().__post_init__()


@dataclass(frozen=True)
class RouteTable(Record):
    mode: str
    assumed: bool
    rows: tuple
    histogram: tuple
    target_ratio: Optional[Fraction]
    ratio: Optional[Fraction]
    seed: int
    hot: tuple = ()


def _fraction(value, path, reason):
    try:
        return ratio(value)
    except (ValueError, ZeroDivisionError):
        raise InputError(reason, path, str(value), "finite rational") from None


def _plan(n, mode, spec, path, experts, choices):
    total = n * choices
    if mode == "target":
        targets = tuple(spec.get("targets", ()))
        if len(targets) != experts or any(type(x) is not int or not 0 <= x <= n for x in targets):
            raise InputError("target_range", path + ".targets", targets, f"{experts} integers in [0,{n}]")
        if sum(targets) != total:
            raise InputError("target_total", path + ".targets", sum(targets), total)
        return targets, None, ()
    if not n:
        return (0,) * experts, None, ()
    rho = Fraction(1)
    hot = ()
    if mode == "skew":
        rho = _fraction(spec.get("rho"), path + ".rho", "ratio")
        limit = Fraction(experts, choices)
        if not 1 <= rho <= limit:
            raise InputError("ratio", path + ".rho", rho, f"[1,{limit}]")
        h = spec.get("h", 1)
        if type(h) is not int or not 1 <= h < experts:
            raise InputError("hot_count", path + ".h", h, f"[1,{experts})")
        ids = tuple(spec.get("hot", range(h)))
        if (len(ids) != h or any(type(i) is not int or not 0 <= i < experts for i in ids)
                or len(set(ids)) != h):
            raise InputError("hot_ids", path + ".hot", ids, f"{h} distinct ids in [0,{experts})")
        if rho > 1:
            hot = ids
    peak = ceil(rho * total / experts)
    extra = peak * len(hot)
    if peak > n or extra > total:
        raise InputError("unrealizable", path + ".hot", extra, f"at most {total} assignments")
    quotient, remainder = divmod(total - extra, experts - len(hot))
    targets = [peak] * experts
    for rank, expert in enumerate(sorted(set(range(experts)) - set(hot))):
        targets[expert] = quotient + (rank < remainder)
    return tuple(targets), rho, hot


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
        if set(rows) != set(positions):
            raise InputError("position_mismatch", path, len(rows), "one row per position")
        rows = tuple(rows[p] for p in positions)
    if rows is None or len(rows) != len(positions):
        raise InputError("row_count", path, None if rows is None else len(rows), len(positions))
    for i, row in enumerate(rows):
        loc = f"{path}[{i}]"
        if isinstance(row, Route):
            row = vars(row)
        if not isinstance(row, Mapping) or type(row.get("valid")) is not bool:
            raise InputError("valid_flag", loc, row, "expert ids, gates and a boolean valid flag")
        gates = tuple(_fraction(x, loc, "gate") for x in row.get("gates", ()))
        yield Route(tuple(row.get("experts", ())), gates, row["valid"])


def build_routes(positions, layer, step, spec, seed=0, path="routes", *, shape):
    experts, choices = shape
    n = len(positions)
    spec = spec or {}
    assumed = "mode" not in spec
    if assumed and set(spec) - {"seed", "mean"}:
        raise InputError("mode", path + ".mode", None, "declare the intended routing mode")
    mode = spec.get("mode", "balanced")
    fields = {"balanced": {"mean"}, "actual": {"rows"}, "joint": {"rows"},
              "skew": {"rho", "h", "hot"}, "target": {"targets"}}
    if mode in fields and set(spec) - fields[mode] - {"mode", "seed"}:
        raise InputError("mode_conflict", path, tuple(spec), f"parameters for {mode} only")
    seed = spec.get("seed", seed)
    if type(seed) is not int or seed < 0:
        raise InputError("seed", path + ".seed", seed, "nonnegative integer")
    targets = rho = None
    hot = ()
    if mode in ("actual", "joint"):
        rows = tuple(_actual(spec.get("rows"), positions, path + ".rows"))
    elif mode in ("balanced", "skew", "target"):
        targets, rho, hot = _plan(n, mode, spec, path, experts, choices)
        rows = tuple(_choices(targets, n, layer + step + seed, choices))
    else:
        raise InputError("mode", path + ".mode", mode, "actual, joint, balanced, skew or target")
    counts = histogram(rows, experts, choices, path)
    if targets is not None and counts != targets:
        raise RuntimeError(f"{path}: generated expert histogram differs from target")
    total = sum(counts)
    skew = Fraction(max(counts) * experts, total) if total else None
    return RouteTable(mode, assumed, rows, counts, rho, skew, seed, hot)


def histogram(rows, experts, choices, path):
    histogram = [0] * experts
    for index, row in enumerate(rows):
        if len(row.gates) != choices:
            raise InputError("gate", f"{path}.rows[{index}]", row.gates, f"{choices} weights")
        ids = row.experts
        if (len(ids) != choices or any(type(e) is not int or not 0 <= e < experts for e in ids)
                or len(set(ids)) != choices):
            raise InputError("expert_selection", f"{path}.rows[{index}]", ids,
                             f"{choices} distinct expert ids in [0,{experts})")
        if row.valid:
            for expert in ids:
                histogram[expert] += 1
    return tuple(histogram)
