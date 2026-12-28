"""Read-only checks on reference fragments and independent observations."""
from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping
from fractions import Fraction
from math import ceil
from statistics import median

from ..common.contracts import FrozenRecord, check, digest
from ..common.units import ratio

ARITHMETIC = ("compute", "accumulate", "reduction", "fusion", "compression", "recompute", "optimizer")
CONTROLS = ("model", "initialization", "samples", "random", "denominator", "optimizer")
INTEGER = ("supervision", "routes", "truncation", "indices", "gradient_coverage", "step", "overflow")
FLOATING = ("loss", "outputs", "gradients", "norm", "weights", "state")
POSITION = ("sequence", "cycle", "step", "phase", "position")
LOAD = ("routes", "flags", "sparse", "rows", "mask")
STATISTICS = ("expert_rows", "hottest", "visible", "cross_bytes", "peak_mean")
PHASES = ("initial", "cold", "carried", "pressure")


class Issue(FrozenRecord):
    location: tuple
    reason: str
    expected: object = None
    actual: object = None
    status: str = "PENDING"


class Issues(list):
    """Accumulate independent evidence in observation order, including every failed check."""
    def check(self, valid, location, reason, expected=None, actual=None, status="PENDING"):
        if valid:
            return True
        self.append(Issue(location, reason, expected, actual, status))
        return False


def prefix(key, issues):
    return (Issue((key, *q.location), q.reason, q.expected, q.actual, q.status) for q in issues)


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
        token = str(left).lower()
        if (str(left) != str(right) or str(left) not in allowed or
                (token[1:] if token.startswith(("+", "-")) else token) not in ("inf", "infinity", "nan")):
            yield Issue(where, "nonfinite", str(left), str(right), "FAIL")
        return
    if tolerance is None and same_path:
        return
    try:
        if tolerance is None:
            tolerance = (0, 0)
        check(isinstance(tolerance, (list, tuple)), "tolerance pair")
        atol, rtol = map(ratio, tolerance)
    except (TypeError, ValueError):
        yield Issue(where, "invalid_tolerance")
        return
    bound = atol + rtol * abs(x)
    if min(atol, rtol) < 0:
        yield Issue(where, "invalid_tolerance")
    elif abs(x-y) > bound:
        yield Issue(where, "tolerance", (x, bound), (y, abs(x-y)), "FAIL")


def semantics(fragment):
    """Record first differences per object, retaining failures after unrelated gaps."""
    issues = Issues(_difference(fragment.get("family", {}), fragment.get("tested", {}),
                              ("arithmetic",), ARITHMETIC))
    issues.extend(_difference(fragment.get("reference", {}), fragment.get("candidate", {}),
                              ("controls",), CONTROLS))
    if issues:
        return tuple(issues)
    left, right = fragment.get("truth", ()), fragment.get("actual", ())
    issues.check(len(left) == len(right) >= 5, ("updates",), "incomplete", 5, (len(left), len(right)))
    previous = None
    for index, (x, y) in enumerate(zip(left, right)):
        step = x.get("step")
        valid = type(step) is int
        issues.check(valid and (previous is None or step == previous + 1),
                     (index, "step"), "nonconsecutive", previous, step)
        previous = step if valid else None
        issues.extend(_difference(x, y, (index,), INTEGER, failure=True))
        for key in FLOATING:
            gaps = _compare(x.get(key), y.get(key), (index, key),
                            fragment.get("tolerance", {}).get(key),
                            fragment.get("path_proofs", {}).get(key),
                            fragment.get("allowed_nonfinite", {}).get(key, ()))
            first = next(gaps, None)
            if first:
                if first.status != "FAIL":
                    first = next((gap for gap in gaps if gap.status == "FAIL"), first)
                issues.append(first)
    return tuple(issues)


def exact_load(predicted, observed):
    def index(rows):
        return {tuple(row[k] for k in POSITION): row for row in rows}
    try:
        a, b = index(predicted), index(observed)
    except KeyError as exc:
        return (Issue(("positions",), "missing_key", str(exc)),)
    issues = Issues()
    phases = {r["phase"] for r in predicted}
    issues.check({"warmup", "timing", "pressure"} <= phases and len(a) == len(predicted)
                 and len(b) == len(observed) and a.keys() == b.keys(), ("positions",), "coverage", len(a), len(b))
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
    sizes = []
    for metric in STATISTICS:
        values = [ratio(r[metric]) for r in rows]
        intervals = spec["intervals"][metric]
        check(intervals and (metric != "hottest" or "1" in intervals), metric)
        for level, limits in intervals.items():
            value = percentile(values, ratio(level))
            lo, hi = map(ratio, limits)
            if value is None or not lo <= value <= hi:
                yield Issue((*where, metric, level), "quantile", limits, value)
        limits = spec["bins"][metric]
        bounds = list(map(ratio, limits))
        check(len(bounds) >= 2 and bounds == sorted(set(bounds)), "invalid partition")
        sizes.append(len(bounds) - 1)
        # Only interior boundaries split the range. The final bin includes its upper limit.
        for cell, value in zip(cells, values):
            if bounds[0] <= value <= bounds[-1]:
                cell.append(bisect_right(bounds, value, 1, len(bounds)-1) - 1)
            else:
                yield Issue((*where, metric), "out_of_bins", limits, value)
                cell.append(None)
    check(spec["joint"], "missing joint bins")
    counts = Counter(map(tuple, cells))
    for joint in spec["joint"]:
        cell = tuple(joint["cell"])
        check(len(cell) == len(sizes) and all(type(k) is int and 0 <= k < n for k, n in zip(cell, sizes)),
              "invalid joint cell")
        observed = Fraction(counts[cell], len(cells))
        lo, hi = map(ratio, joint["interval"])
        if not lo <= observed <= hi:
            yield Issue((*where, "joint", cell), "joint", (lo, hi), observed)


def statistical_load(spec):
    issues = []
    try:
        width = spec["width"]
        if type(width) is not int or width < 1 or not spec["layout"] or spec["layout"] != spec["measured_layout"]:
            raise ValueError("layout or window")
        baseline = None
        for side in ("predicted", "actual"):
            entries = spec[side]
            by_key = {(r["layer"],r["cycle"]):r["values"] for r in entries}
            check(by_key and len(by_key) == len(entries) and (baseline is None or baseline == by_key.keys()), "coverage")
            baseline = by_key.keys()
            for layer in sorted({k[0] for k in by_key}):
                cycles = sorted(i for k, i in by_key if k == layer)
                if (len(cycles) < width or any(type(c) is not int or c < 0 for c in cycles)
                        or cycles[-1] - cycles[0] + 1 != len(cycles)):
                    raise ValueError("nonconsecutive windows")
                for start in cycles[:len(cycles)-width+1]:
                    rows = [by_key[layer, i] for i in range(start, start+width)]
                    issues.extend(_check_window(rows, spec, (side, layer, start)))
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        issues.append(Issue(("statistics",), "criterion", actual=str(exc)))
    return tuple(issues)


def weighted_ms(sequences, weights):
    """Pair (elapsed ms, attempts), weighted totals within one repeat."""
    if not weights or weights.keys() != sequences.keys():
        return None
    duration = attempts = 0
    for name, weight in weights.items():
        elapsed, count = sequences[name]
        elapsed, weight = ratio(elapsed), ratio(weight)
        if elapsed <= 0 or type(count) != int or count <= 0 or weight <= 0:
            return None
        duration += elapsed * weight
        attempts += count * weight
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


class Observation(FrozenRecord):
    step_ms: object
    peaks: object
    issues: tuple
    repeats: tuple
    first_failure: object


def observe(spec, row, resources, *, stress=False):
    repeats = row.get("repeats", ())
    issues = Issues()
    values, peaks = [], {}
    failure = row.get("failure")
    if failure:
        request = failure.get("request")
        size = request.get("size") if isinstance(request, Mapping) else request
        at = failure.get("at")
        issues.check(type(size) is int and size > 0 and failure.get("snapshot")
                     and at is not None and ratio(at) >= 0,
                     ("failure",), "first_allocation")
    if not stress or not failure:
        exit_code = row.get("exit")
        issues.check(exit_code == "COMPLETE" and row.get("steady") is True,
                     ("exit",), "unresolved", "COMPLETE + steady", exit_code)
        issues.check(row.get("semantic") in ("PASS", "FAIL"), ("semantic",), "missing")
        if "statistics" in spec:
            stats = dict(spec["statistics"], actual=row.get("statistics", ()),
                         measured_layout=row.get("layout"))
            issues.extend(statistical_load(stats))
        else:
            issues.extend(exact_load(spec.get("positions", ()), row.get("positions", ())))
        issues.check(len(repeats) >= 3, ("repeats",), "insufficient", 3, len(repeats))
        used = set()
        for i, run in enumerate(repeats):
            tokens = {run.get(k) for k in ("id", "timing", "trace")}
            issues.check(run.get("independent") is True and not tokens.intersection((None, ""))
                         and len(tokens) == 3 and tokens.isdisjoint(used),
                         (i,), "independence")
            used.update(tokens)
            issues.check(sorted(run.get("initial", ())) == sorted(spec["sequences"]), (i,), "initial")
            issues.extend(prefix(i, _boundary(spec, run)))
            value = weighted_ms(run.get("sequences", {}), spec["sequences"])
            if issues.check(value is not None, (i,), "step"):
                values.append(value)
    speed = median(values) if not issues and values else None
    for rid in resources:
        samples = [run.get("memory", {}).get(phase, {}).get(rid)
                   for run in repeats for phase in PHASES]
        if samples and all(type(n) is int and n >= 0 for n in samples):
            peaks[rid] = max(samples)
        elif not (failure and stress):
            issues.append(Issue(("memory", rid), "incomplete_peak"))
    return Observation(speed, peaks, issues, values, failure)
