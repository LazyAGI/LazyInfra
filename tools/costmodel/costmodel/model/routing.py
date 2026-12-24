"""Freeze expert choices in logical position order, independently of rank placement."""
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from typing import Optional

from ..common.contracts import InputError, Record
from ..common.units import ratio

EXPERTS = 384
K = 6
UNIFORM = (Fraction(1, K),) * K


@dataclass(frozen=True)
class Route(Record):
    experts: tuple
    gates: tuple = UNIFORM
    valid: bool = True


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


def _check_counts(targets, n, location):
    if len(targets) != EXPERTS or any(type(x) is not int or not 0 <= x <= n for x in targets):
        raise InputError("target_range", location, targets, f"{EXPERTS} integers in [0,{n}]")
    if sum(targets) != n * K:
        raise InputError("target_total", location, sum(targets), n * K)


def _fraction(value, path, reason):
    try:
        return ratio(value)
    except (ValueError, ZeroDivisionError):
        raise InputError(reason, path, str(value), "finite rational") from None


def _plan(n, mode, spec, path):
    if mode == "target":
        targets = tuple(spec.get("targets", ()))
        _check_counts(targets, n, path + ".targets")
        return targets, None, ()
    if not n:
        return (0,) * EXPERTS, None, ()
    rho = Fraction(1)
    hot = ()
    if mode == "skew":
        rho = _fraction(spec.get("rho"), path + ".rho", "ratio")
        if not 1 <= rho <= EXPERTS // K:
            raise InputError("ratio", path + ".rho", rho, "[1,64]")
        h = spec.get("h", 1)
        if type(h) is not int or not 1 <= h < EXPERTS:
            raise InputError("hot_count", path + ".h", h, "[1,384)")
        ids = tuple(spec.get("hot", range(h)))
        if (len(ids) != h or any(type(i) is not int or not 0 <= i < EXPERTS for i in ids)
                or len(set(ids)) != h):
            raise InputError("hot_ids", path + ".hot", ids, f"{h} distinct ids in [0,384)")
        if rho > 1:
            hot = ids
    total = n * K
    peak = ceil(rho * total / EXPERTS)
    extra = peak * len(hot)
    if peak > n or extra > total:
        raise InputError("unrealizable", path + ".hot", extra, f"at most {total} assignments")
    quotient, remainder = divmod(total - extra, EXPERTS - len(hot))
    hot_set = set(hot)
    targets = []
    for expert in range(EXPERTS):
        if expert in hot_set:
            targets.append(peak)
        else:
            targets.append(quotient + (remainder > 0))
            remainder = max(0, remainder - 1)
    _check_counts(targets, n, path + ".targets")
    return tuple(targets), rho, hot


def _choices(targets, n, offset):
    # Each demand bucket is a bitset of expert ids. Defer reinsertion until
    # all six have been picked to forbid selecting the same expert twice.
    buckets = {}
    for expert, remaining in enumerate(targets):
        if remaining:
            buckets[remaining] = buckets.get(remaining, 0) | (1 << expert)
    for i in range(n):
        start = (offset + i) % EXPERTS
        chosen = []
        for _ in range(K):
            demand = max(buckets)
            ids = buckets[demand]
            suffix = ids >> start
            if suffix:
                bit = (suffix & -suffix) << start
            else:
                bit = ids & -ids
            if ids == bit:
                del buckets[demand]
            else:
                buckets[demand] = ids ^ bit
            chosen.append((bit, demand - 1))
        for bit, remaining in chosen:
            if remaining:
                buckets[remaining] = buckets.get(remaining, 0) | bit
        yield Route(tuple(bit.bit_length() - 1 for bit, _ in chosen))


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
        if len(gates) != K:
            raise InputError("gate", loc, gates, f"{K} weights")
        yield Route(tuple(row.get("experts", ())), gates, row["valid"])


def build_routes(positions, layer, step, spec, seed=0, path="routes"):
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
        targets, rho, hot = _plan(n, mode, spec, path)
        rows = tuple(_choices(targets, n, layer + step + seed))
    else:
        raise InputError("mode", path + ".mode", mode, "actual, joint, balanced, skew or target")
    histogram = [0] * EXPERTS
    for index, row in enumerate(rows):
        ids = row.experts
        if (len(ids) != K or any(type(e) is not int or not 0 <= e < EXPERTS for e in ids)
                or len(set(ids)) != K):
            raise InputError("expert_selection", f"{path}.rows[{index}]", ids,
                             f"{K} distinct expert ids in [0,384)")
        if row.valid:
            for expert in ids:
                histogram[expert] += 1
    if targets is not None and tuple(histogram) != targets:
        raise RuntimeError(f"{path}: generated expert histogram differs from target")
    total = sum(histogram)
    ratio = Fraction(max(histogram) * EXPERTS, total) if total else None
    return RouteTable(mode, assumed, rows, tuple(histogram), rho, ratio, seed, hot)
