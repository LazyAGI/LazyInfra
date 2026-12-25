"""Read-only checks on reference fragments and independent observations."""
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from statistics import median

from ..common.contracts import Record, digest
from ..common.units import ratio

ARITHMETIC = ("compute", "accumulate", "reduction", "fusion", "compression", "recompute", "optimizer")
CONTROLS = ("model", "initialization", "samples", "random", "denominator", "optimizer")
INTEGER = ("supervision", "routes", "truncation", "indices", "gradient_coverage", "step", "overflow")
FLOATING = ("loss", "outputs", "gradients", "norm", "weights", "state")
POSITION = ("sequence", "cycle", "step", "phase", "position")
LOAD = ("routes", "flags", "sparse", "rows", "mask")
STATISTICS = ("expert_rows", "hottest", "visible", "cross_bytes", "peak_mean")
PHASES = ("initial", "cold", "carried", "pressure")


@dataclass(frozen=True)
class Issue(Record):
    location: tuple
    reason: str
    expected: object = None
    actual: object = None
    status: str = "PENDING"


def verdict(issues):
    states = {i.status for i in issues}
    if "FAIL" in states:
        return "FAIL"
    return "PENDING" if states else "PASS"


def percentile(values, level=Fraction(19, 20)):
    data = sorted(values)
    if data and 0 < level <= 1:
        return data[ceil(level * len(data)) - 1]


def _difference(first, second, where, keys, *, failure=False):
    for k in keys:
        if first.get(k) is None or second.get(k) is None:
            yield Issue((*where, k), "missing", first.get(k), second.get(k))
        elif digest(first[k]) != digest(second[k]):
            status = "FAIL" if failure else "PENDING"
            yield Issue((*where, k), "different", first[k], second[k], status)


def _compare(left, right, where, tolerance, same_path, allowed):
    if left is None or right is None:
        yield Issue(where, "missing")
        return
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if not (isinstance(left, (list, tuple)) and isinstance(right, (list, tuple))
                and len(left) == len(right) and left):
            yield Issue(where, "shape", str(left), str(right), "FAIL")
            return
        for i, (x, y) in enumerate(zip(left, right)):
            yield from _compare(x, y, (*where, i), tolerance, same_path, allowed)
        return
    try:
        x, y = ratio(left), ratio(right)
    except (ValueError, ArithmeticError):
        if str(left) != str(right) or str(left) not in allowed:
            yield Issue(where, "nonfinite", str(left), str(right), "FAIL")
        return
    if tolerance is None and same_path:
        return
    atol, rtol = map(ratio, tolerance or (0, 0))
    bound = atol + rtol * abs(x)
    if min(atol, rtol) < 0:
        yield Issue(where, "invalid_tolerance")
    elif abs(x-y) > bound:
        yield Issue(where, "tolerance", (x, bound), (y, abs(x-y)), "FAIL")


def semantics(fragment):
    """Record first differences per object, retaining failures after unrelated gaps."""
    issues = list(_difference(fragment.get("family", {}), fragment.get("tested", {}),
                              ("arithmetic",), ARITHMETIC))
    issues.extend(_difference(fragment.get("reference", {}), fragment.get("candidate", {}),
                              ("controls",), CONTROLS))
    if issues:
        return tuple(issues)
    left, right = fragment.get("truth", ()), fragment.get("actual", ())
    if min(len(left), len(right)) < 5 or len(left) != len(right):
        issues.append(Issue(("updates",), "incomplete", 5, (len(left), len(right))))
    previous = None
    for index, (x, y) in enumerate(zip(left, right)):
        step = x.get("step")
        if type(step) != int or previous is not None and step != previous + 1:
            issues.append(Issue((index, "step"), "nonconsecutive", previous, step))
        previous = step if type(step) == int else None
        issues.extend(_difference(x, y, (index,), INTEGER, failure=True))
        for key in FLOATING:
            delta = next(_compare(x.get(key), y.get(key), (index, key),
                                  fragment.get("tolerance", {}).get(key),
                                  fragment.get("path_proofs", {}).get(key),
                                  fragment.get("allowed_nonfinite", {}).get(key, ())), None)
            if delta:
                issues.append(delta)
    return tuple(issues)


def exact_load(predicted, observed):
    def index(rows):
        return {tuple(row[k] for k in POSITION): row for row in rows}
    try:
        a, b = index(predicted), index(observed)
    except KeyError as exc:
        return (Issue(("positions",), "missing_key", str(exc)),)
    issues = []
    phases = {r["phase"] for r in predicted}
    if (not {"warmup","timing","pressure"} <= phases or len(a) != len(predicted)
            or len(b) != len(observed) or a.keys() != b.keys()):
        issues.append(Issue(("positions",), "coverage", len(a), len(b)))
    for key, x in a.items():
        if key not in b:
            continue
        y = b[key]
        shifted = list(_difference(x, y, key, ("inputs", "parameters")))
        issues.extend(shifted)
        issues.extend(_difference(x, y, key, LOAD, failure=not shifted))
    return tuple(issues)


def _check_window(rows, spec, where):
    cells = [[] for _ in rows]
    for metric in STATISTICS:
        values = [ratio(r[metric]) for r in rows]
        intervals = spec["intervals"][metric]
        if not intervals or metric == "hottest" and "1" not in intervals:
            raise ValueError(metric)
        for level, limits in intervals.items():
            value = percentile(values, ratio(level))
            lo, hi = map(ratio, limits)
            if value is None or not lo <= value <= hi:
                yield Issue((*where, metric, level), "quantile", limits, value)
        limits = spec["bins"][metric]
        bounds = list(map(ratio, limits))
        if len(bounds) < 2 or bounds != sorted(set(bounds)):
            raise ValueError("invalid partition")
        # Only interior boundaries split the range. The final bin includes its upper limit.
        for cell, value in zip(cells, values):
            if bounds[0] <= value <= bounds[-1]:
                cell.append(bisect_right(bounds, value, 1, len(bounds)-1) - 1)
            else:
                yield Issue((*where, metric), "out_of_bins", limits, value)
                cell.append(None)
    if not spec["joint"]:
        raise ValueError("missing joint bins")
    for joint in spec["joint"]:
        observed = Fraction(cells.count(list(joint["cell"])), len(cells))
        lo, hi = map(ratio, joint["interval"])
        if not lo <= observed <= hi:
            yield Issue((*where, "joint", tuple(joint["cell"])), "joint", (lo, hi), observed)


def statistical_load(spec):
    issues = []
    try:
        width = spec["width"]
        if not spec["layout"] or spec["layout"] != spec["measured_layout"] or width < 1:
            raise ValueError("layout or window")
        baseline = None
        for side in ("predicted", "actual"):
            entries = spec[side]
            by_key = {(r["layer"],r["cycle"]):r["values"] for r in entries}
            if not by_key or len(by_key) != len(entries) or baseline and baseline != by_key.keys():
                raise ValueError("coverage")
            baseline = by_key.keys()
            for layer in sorted({k[0] for k in by_key}):
                cycles = sorted(i for k, i in by_key if k == layer)
                if len(cycles) < width or cycles[-1] - cycles[0] + 1 != len(cycles):
                    raise ValueError("nonconsecutive windows")
                for start in cycles[:len(cycles)-width+1]:
                    rows = [by_key[layer, i] for i in range(start, start+width)]
                    issues.extend(_check_window(rows, spec, (side, layer, start)))
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        issues.append(Issue(("statistics",), "criterion", actual=str(exc)))
    return tuple(issues)


def weighted_ms(sequences, weights):
    """Pair (elapsed ms, attempts), weighted totals within one repeat."""
    duration = attempts = 0
    if not weights or weights.keys() != sequences.keys():
        return None
    for name, weight in weights.items():
        elapsed, count = sequences[name]
        if ratio(elapsed) <= 0 or type(count) != int or count <= 0 or ratio(weight) <= 0:
            return None
        duration += ratio(elapsed) * ratio(weight)
        attempts += count * ratio(weight)
    return duration / attempts


def _boundary(spec, run):
    issues = list(_difference(spec.get("environment", {}), run.get("environment", {}),
                              ("environment",), ("devices", "clock", "software", "period", "numerical")))
    issues.extend(_difference(spec, run, (), ("drain",)))
    a, b = spec.get("boundary", {}), run.get("boundary", {})
    issues.extend(_difference(a, b, ("boundary",), ("inflight","streams","queues","pools","cache","control")))
    for key in ("time", "progress"):
        limit = spec.get("tolerance", {}).get(key)
        if limit is None or a.get(key) is None or b.get(key) is None:
            issues.append(Issue(("boundary", key), "resolution"))
        elif abs(ratio(a[key]) - ratio(b[key])) > ratio(limit):
            issues.append(Issue(("boundary", key), "resolution", (a[key], limit), b[key]))
    return issues


@dataclass(frozen=True)
class Observation(Record):
    step_ms: object
    peaks: object
    issues: tuple
    repeats: tuple
    first_failure: object


def observe(spec, row, resources, *, stress=False):
    repeats = row.get("repeats", ())
    issues = []
    values, peaks = [], {}
    failure = row.get("failure")
    if failure and (not failure.get("request") or not failure.get("snapshot") or failure.get("at") is None):
        issues.append(Issue(("failure",), "first_allocation"))
    if not stress or not failure:
        if row.get("exit") != "COMPLETE" or row.get("steady") is not True:
            issues.append(Issue(("exit",), "unresolved", "COMPLETE + steady", row.get("exit")))
        if row.get("semantic") not in ("PASS", "FAIL"):
            issues.append(Issue(("semantic",), "missing"))
        if "statistics" in spec:
            stats = dict(spec["statistics"], actual=row.get("statistics", ()),
                         measured_layout=row.get("layout"))
            issues.extend(statistical_load(stats))
        else:
            issues.extend(exact_load(spec.get("positions", ()), row.get("positions", ())))
        if len(repeats) < 3:
            issues.append(Issue(("repeats",), "insufficient", 3, len(repeats)))
        used = set()
        for i, run in enumerate(repeats):
            tokens = {run.get(k) for k in ("id", "timing", "trace")}
            if not run.get("independent") or None in tokens or len(tokens) < 3 or tokens & used:
                issues.append(Issue((i,), "independence"))
            used.update(tokens)
            if sorted(run.get("initial", ())) != sorted(spec["sequences"]):
                issues.append(Issue((i,), "initial"))
            issues.extend(Issue((i,*q.location),q.reason,q.expected,q.actual) for q in _boundary(spec,run))
            value = weighted_ms(run.get("sequences", {}), spec["sequences"])
            if value is None:
                issues.append(Issue((i,), "step"))
            else:
                values.append(value)
    speed = median(values) if not issues and values else None
    for rid in resources:
        samples = [run.get("memory", {}).get(phase, {}).get(rid)
                   for run in repeats for phase in PHASES]
        valid = [n for n in samples if type(n) == int and n >= 0]
        if len(valid) != len(samples) or not samples:
            if not (failure and stress):
                issues.append(Issue(("memory", rid), "incomplete_peak"))
        elif valid:
            peaks[rid] = max(valid)
    return Observation(speed, peaks, issues, values, failure)
