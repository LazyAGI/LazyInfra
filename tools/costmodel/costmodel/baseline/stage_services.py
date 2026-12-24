"""Historical, unqualified service estimates on the performance model's lookup interface.

The observations are pairs of work and wall milliseconds. They do not prove
physical resource demand, clock calibration, isolation, warmup or repetitions.
The only modeled capacity is one ns of lane occupancy per ns on that lane.
"""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from statistics import median

from ..common.contracts import digest
from ..common.units import NS_PER_MS, ratio
from ..hardware.calibration import Basis, interpolate
from ..hardware.performance import PerformanceModel


VERSION = "stage-estimate.v2"


def query_key(platform, service, work, device):
    # Explicit unknowns keep these aggregate keys distinct from kernel records.
    return dict(device=device, hardware=platform, kernel=service, stage=service,
                work=work, kind="historical_stage", kernel_version=VERSION,
                topology="caller_graph", software="unobserved", precision="unobserved",
                layout="unobserved", cache="unobserved", residency="unobserved",
                clock="unobserved", power="unobserved", distribution="historical",
                stream="serial_lane")


def observations(platform, curves):
    knots, rejected, fingerprints = {}, {}, {}
    for name, samples in curves.items():
        by_work = defaultdict(list)
        for amount, milliseconds in samples:
            x, ns = ratio(amount), ratio(milliseconds) * NS_PER_MS
            if x <= 0 or ns <= 0:
                raise ValueError((name, "positive work and milliseconds required"))
            by_work[x].append(ns)
        if not by_work or not isinstance(name, str) or not name:
            raise ValueError(("empty service or curve", name))
        xs = tuple(sorted(by_work))
        knots[name] = (xs, tuple(median(by_work[x]) for x in xs))
        points = []
        for x in xs:
            points.append(dict(id=f"{name}@{x}", version=VERSION,
                               key=query_key(platform, name, x, platform),
                               groups=(tuple(by_work[x]),), meta={}, fixed=(0, 0, 0),
                               workspace=0))
        # Scope each raw table to one service to avoid quadratic scans.
        strict = PerformanceModel.build(dict(version=VERSION, source="historical", points=points))
        if strict.measured:
            raise RuntimeError("unexpected admission of an unqualified service")
        fingerprints[name] = strict.fingerprint
        profile = strict.lookup({"key":query_key(platform, name, xs[0], platform)})
        if profile.status != "PENDING":
            raise RuntimeError(("strict profile", name, profile.status))
        rejected[name] = dict(status=profile.status, reason=profile.failure.reason,
                              disabled=strict.disabled[f"{name}@{xs[0]}"], points=len(xs))
    return knots, rejected, digest((platform, VERSION, fingerprints))


def knot(name, x, value):
    return Basis(f"{name}@{x}", "historical", (0, 0, 0), value, None, 0, (), {})


@dataclass(frozen=True)
class HistoricalServices(PerformanceModel):
    """Performance model extension with a separate, never-qualified candidate source."""

    curves: dict

    def _candidates(self, key, disabled):
        name, x = key["kernel"], key["work"]
        xs, ys = self.curves[name]
        i = bisect_left(xs, x)
        if i < len(xs) and xs[i] == x:
            method, value, indices = "exact", ys[i], (i,)
        elif 0 < i < len(xs):
            alpha = (x - xs[i-1]) / (xs[i] - xs[i-1])
            _, value, _ = interpolate(knot(name, xs[i-1], ys[i-1]), knot(name, xs[i], ys[i]), alpha)
            method, indices = "interpolated", (i-1, i)
        else:
            nearest = 0 if i == 0 else len(xs)-1
            value = ys[nearest] * x / xs[nearest]
            method, indices = "extrapolated", (nearest,)
        body = max(1, round(value))
        deps = tuple(f"{name}@{xs[j]}" for j in indices)
        yield Basis(f"estimate:{name}@{x}", method, (0, 0, 0), Fraction(body),
                    {"lane_ns":body}, 0, deps, {"qualified":False, "unrounded_ns":value})


def services(platform, curves):
    knots, rejected, fingerprint = observations(platform, curves)
    model = HistoricalServices(VERSION, "historical_estimate", {}, {}, {}, {}, {}, {}, {}, knots)
    return model, rejected, fingerprint


def bind(tasks, platform, model):
    """Resolve each distinct quantity once. The simulator re-queries retained services at launch."""
    by_quantity, uses = {}, Counter()
    durations, requests = {}, {}
    coverage = Counter(exact=0, interpolated=0, extrapolated=0, fixed=0)
    for task in tasks:
        name = task["id"]
        if ("duration_ms" in task) == ("service" in task):
            raise ValueError((name, "provide either duration_ms or service"))
        if "duration_ms" in task:
            milliseconds = ratio(task["duration_ms"])
            if milliseconds < 0:
                raise ValueError((name, "negative duration"))
            durations[name] = round(milliseconds * NS_PER_MS)
            coverage["fixed"] += 1
            continue
        service, work = task["service"], ratio(task["work"])
        if work <= 0 or service not in model.curves:
            raise ValueError((name, service, "unknown service or nonpositive work"))
        key = service, work
        if key not in by_quantity:
            query = query_key(platform, service, work, platform)
            result = model.lookup({"key":query})
            if result.failure:
                raise ValueError((name, result.failure))
            by_quantity[key] = dict(service=service, work=float(work), method=result.basis.method,
                                    duration_ns=int(result.duration), duration_ms=float(result.duration/NS_PER_MS),
                                    anchors=list(result.basis.dependencies))
        durations[name] = by_quantity[key]["duration_ns"]
        requests[name] = key
        uses[key] += 1
        coverage[by_quantity[key]["method"]] += 1
    records = [dict(row, count=uses[key]) for key, row in by_quantity.items()]
    return durations, requests, dict(coverage), records
