"""Exact arithmetic for independent offline observations."""
from collections.abc import Mapping
from statistics import median

from ..common.contracts import FrozenRecord, dumps, uint64
from ..common.units import ratio


class Disabled(ValueError):
    """Inapplicable evidence. A lookup may continue to the next independent basis."""


def require(ok, reason):
    if not ok:
        raise Disabled(reason)


def agrees(predicted, observed):
    actual = ratio(observed)
    return actual >= 0 and abs(ratio(predicted) - actual) * 20 <= actual


def line(pairs):
    """One weight per abscissa, including repeated message sizes."""
    samples = {}
    for x, y in pairs:
        samples.setdefault(ratio(x), []).append(ratio(y))
    require(len(samples) >= 2, "distinct_points")
    means = [(x, sum(v)/len(v)) for x, v in samples.items()]
    n = len(means)
    x0 = sum(x for x, y in means) / n
    y0 = sum(y for x, y in means) / n
    slope = sum((x-x0)*(y-y0) for x, y in means) / sum((x-x0)**2 for x, y in means)
    return slope, y0 - slope*x0


def clock(meta):
    require(type(meta.get("synchronized", False)) is bool and type(meta.get("cross_clock", False)) is bool,
            "clock_scope")
    if not meta.get("synchronized"):
        return "device_only"
    slope, offset = line(meta["markers"])
    require(slope > 0, "clock_scope")
    return slope, offset


def validate_key(key):
    fields = ("device hardware topology software precision layout kernel kernel_version "
              "stage cache residency distribution stream clock power kind")
    if key.get("kind") == "transfer":
        fields += " direction path protocol channels size transport mode"
        require(uint64(key.get("size")), "key_size")
        require(uint64(key.get("channels")) and key["channels"], "key_channels")
    elif key.get("kind") == "compute":
        fields += " inputs outputs accumulate strides tile fusion alignment wave"
        require(any(key.get(k) is not None for k in ("shape", "rows", "grouped")), "shape")
    elif key.get("kind") in ("operator", "communication"):
        # Absolute prediction hashes a nested primitive. Its condition ID
        # binds the implementation-specific layout and measurement settings.
        primitive = key.get("primitive")
        require(isinstance(primitive, Mapping), "key_primitive")
        require(primitive.get("name") == key.get("kernel"), "key_kernel")
        if key["kind"] == "operator":
            fields += " accumulate"
            required = "shape dtype flops bytes inputs output_encoding"
        else:
            require(key.get("links"), "key_links")
            required = "domain collective group_size bytes"
            if primitive.get("collective") != "p2p":
                required += " stride"
            if primitive.get("domain") == "host":
                required += " direction"
        for name in required.split():
            require(primitive.get(name) is not None, "key_" + name)
    else:
        raise Disabled("key_kind")
    for name in fields.split():
        require(key.get(name) is not None, "key_" + name)


def estimate(point, version):
    require(point.get("version") == version, "version")
    require(not point.get("revoked"), "revoked")
    meta = point["meta"]
    validate_key(point["key"])
    require(meta.get("independent") is True, "metadata")
    for name in ("timestamps", "counters"):
        value = meta.get(name)
        require(value is True or isinstance(value, (tuple, list, Mapping)) and value, "metadata")
    scope = clock(meta)
    require(scope != "device_only" or not meta.get("cross_clock"), "clock_scope")
    require(type(meta.get("warmup")) is int and meta["warmup"] >= 5, "warmup")
    groups = point["groups"]
    require(isinstance(groups, (tuple, list)) and len(groups) >= 3, "repetitions")
    require(all(isinstance(g, (tuple, list)) and len(g) >= 30 for g in groups), "measurements")
    resolution = ratio(meta["resolution_ns"])
    require(resolution > 0, "resolution")
    medians = []
    for group in groups:
        values = [ratio(v) for v in group]
        require(min(values) >= resolution, "resolution")
        medians.append(median(values))
    value = median(medians)
    require((max(medians) - min(medians))*20 <= value, "unstable")
    return value, tuple(medians), scope


class Basis(FrozenRecord):
    id: str
    method: str
    fixed: tuple
    body: object
    totals: object
    workspace: int
    dependencies: tuple
    evidence: Mapping

    @property
    def duration(self):
        return sum(self.fixed) + self.body


def measurement(point, version):
    value, medians, scope = estimate(point, version)
    fixed = tuple(map(ratio, point["fixed"]))
    require(len(fixed) == 3 and min(fixed) >= 0, "fixed")
    body = value - sum(fixed)
    require(body > 0, "nonpositive_body")
    totals = point.get("totals")
    if totals is not None:
        totals = {k: ratio(v) for k, v in totals.items()}
        require(all(v >= 0 for v in totals.values()), "demand")
    return Basis(point["id"], "exact", fixed, body, totals, point["workspace"], (),
                 dict(medians=medians, clock=scope, error=point.get("error"),
                      covers=point.get("covers", ()), inseparable=point.get("inseparable", False),
                      collective=point.get("collective", False)))


def verify(check, duration, totals, progress):
    require(check.get("independent") is True and ratio(check.get("window_ns", 0)) > 0, "checks")
    truth = check["observed"]
    require(agrees(duration, truth["ns"]) and agrees(progress, truth["progress"]), "validation")
    if totals is None:
        require(truth.get("totals") is None, "validation")
    else:
        actual = truth["totals"]
        require(actual.keys() == totals.keys() and all(agrees(v, actual[k]) for k, v in totals.items()),
                "validation")


def without_axis(key, axis):
    return dumps({k: v for k, v in key.items() if k != axis})


def _mix(left, right, weight):
    return left + (right-left)*weight


def interpolate(a, b, weight):
    require((a.totals is None) == (b.totals is None), "demand")
    totals = None
    if a.totals is not None:
        require(a.totals.keys() == b.totals.keys(), "demand")
        totals = {k: _mix(v, b.totals[k], weight) for k, v in a.totals.items()}
    fixed = tuple(_mix(x, y, weight) for x, y in zip(a.fixed, b.fixed))
    return fixed, _mix(a.body, b.body, weight), totals


def derive(spec, key, method, points, bases, disabled):
    axis = spec["axis"]
    members = spec["points"]
    require(len(members) >= 2 and len(set(members)) == len(members), "distinct_points")
    scope = without_axis(key, axis)
    for name in members:
        require(name in points, "dependency")
        require(name in bases, disabled.get(name, "dependency"))
        require(without_axis(points[name]["key"], axis) == scope, "axis_mismatch")
    pairs = sorted((ratio(points[name]["key"][axis]), name) for name in members)
    lo, hi = pairs[0][0], pairs[-1][0]
    target = ratio(key[axis])
    checks = spec["checks"]
    require(checks and len({c["id"] for c in checks}) == len(checks), "checks")
    require(all(c["id"] not in members and c["id"] != spec["id"] for c in checks), "checks")
    info = {"axis": axis, "range": (lo, hi), "error": spec.get("error")}
    require(spec.get("workspace_bound", -1) >= max(bases[k].workspace for k in members), "workspace")
    for flag in ("inseparable", "collective", "covers"):
        values = {bases[k].evidence[flag] for k in members}
        require(len(values) == 1, "coverage")
        info[flag] = next(iter(values))
    if method == "fit":
        require(axis == "size" and key.get("kind") == "transfer" and key["mode"] == "cut", "protocol")
        require(lo <= target <= hi, "range")
        required = {"short", "saturation", "switch_left", "switch_right", "one_way", "two_way",
                    "single", "shared"}
        require(required <= set(spec["coverage"]), "coverage")
        slope, alpha = line((x, bases[k].duration) for x, k in pairs)
        require(slope > 0, "fit_slope")
        require(alpha >= 0, "fit_intercept")
        require(1/slope <= ratio(spec["physical"]), "fit_capacity")
        info.update(alpha=alpha, beta=1/slope)
        # Separate measured host, launch and finish components. The line's residual
        # intercept belongs to protocol launch. The body has no fixed charge.
        endpoints = {(bases[k].fixed[0], bases[k].fixed[2]) for k in members}
        require(len(endpoints) == 1, "fixed")
        submit, close = endpoints.pop()
        require(submit + close <= alpha, "fixed")

        def predict(x):
            left = max(p for p in pairs if p[0] <= x)
            right = min(p for p in pairs if p[0] >= x)
            a, b = bases[left[1]], bases[right[1]]
            if left[0] == right[0]:
                require(a.totals == b.totals, "demand")
                totals = a.totals
            else:
                totals = interpolate(a, b, (x-left[0])/(right[0]-left[0]))[2]
            require(totals is not None, "demand")
            return (submit, alpha-submit-close, close), x*slope, totals
    else:
        require(axis in ("rows", "cols", "inner", "size", *spec.get("shape_axes", ())), "axis_mismatch")
        require(len(pairs) == 2 and lo < target < hi, "range")
        for name, point in points.items():
            other = point["key"]
            if name in bases and without_axis(other, axis) == scope and axis in other:
                require(not lo < ratio(other[axis]) < hi, "adjacency")
        xs = {ratio(c["x"]) for c in checks}
        require({lo, hi} <= xs and any(lo < x < hi for x in xs), "checks")

        def predict(x):
            return interpolate(bases[pairs[0][1]], bases[pairs[1][1]], (x-lo)/(hi-lo))

    for check in checks:
        x = ratio(check["x"])
        require(lo <= x <= hi, "range")
        fixed, body, totals = predict(x)
        require(body > 0, "nonpositive_body")
        verify(check, sum(fixed)+body, totals, min(1, ratio(check["window_ns"])/body))
    fixed, body, totals = predict(target)
    require(body > 0, "nonpositive_body")
    return Basis(spec["id"], method, fixed, body, totals, spec["workspace_bound"],
                 (*members, *(c["id"] for c in checks)), info)
