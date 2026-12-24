"""Immutable, versioned stage services and resource rates. No runtime clocks here."""
from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from statistics import median

from ..common.contracts import Failure, InputError, Record, count, digest, freeze
from ..common.units import ratio
from .calibration import Disabled, derive, measurement, require, validate_key, verify, without_axis


def lower_bound(serial, peaks):
    """Mandatory work only. One mapping per serial part, parallel within a part."""
    total = Fraction(0)
    for part in serial:
        terms = []
        for name, quantity in part.items():
            count(quantity, name)
            if name in peaks and ratio(peaks[name]) > 0:
                terms.append(quantity / ratio(peaks[name]))
        total += max(terms, default=0)
    return total


def cache_state(lines, ordered, bins):
    """Pre-launch cache classification. 'ordered' is a snapshot of one visible partition."""
    if lines is None or ordered is None:
        return None
    visible = set(ordered)
    share = Fraction(sum(k in visible for k in lines), len(lines)) if lines else Fraction(0)
    labels = [label for lo, hi, label in bins if ratio(lo) <= share < ratio(hi)
              or share == ratio(hi) == 1 and ratio(lo) <= share]
    return labels[0] if len(labels) == 1 else None


def transfer_resources(key, discrete, totals, wire="wire"):
    """Verify transport-specific declarations, retaining actual binding ids as values."""
    required = {"dma": ("engines",), "kernel": ("blocks", "registers", "sm"),
                "offload": ("control", "nic", "reduction")}
    mode = key["transport"]
    require(mode in required, "transport")
    require(all(k in discrete for k in required[mode]), "missing_resource")
    require(wire in totals and totals[wire] == key["size"], "wire")
    require("src" in totals and "dst" in totals, "missing_resource")
    if mode == "kernel":
        require("HBM" in totals, "missing_resource")
    return required[mode]


@dataclass(frozen=True)
class ServiceProfile(Record):
    key: Mapping
    version: str
    source: str
    lower: object
    discrete: Mapping
    workspace: int
    basis: object = None
    rates: object = None
    failure: object = None
    disabled: object = None
    weight: object = 1
    cap: object = 1
    combination: object = None

    @property
    def status(self):
        return self.failure.status if self.failure else "READY"

    @property
    def duration(self):
        return self.basis.duration if self.basis is not None else None

    @property
    def body(self):
        return self.basis.body if self.basis is not None else None

    @property
    def fixed(self):
        return self.basis.fixed if self.basis is not None else None


def weighted_rates(demands, capacity, weights, caps):
    """Reconstruct the fixed-window progress with exact fractions."""
    n = len(demands)
    require(len(weights) == len(caps) == n, "participants")
    require(all(w > 0 for w in weights) and all(0 <= u <= 1 for u in caps), "limits")
    resources = {key for d in demands for key in d}
    require(resources <= capacity.keys(), "capacity")
    x = [Fraction(0)] * n
    active = set(range(n))
    while active:
        delta = min((caps[i]-x[i])/weights[i] for i in active)
        steps = {}
        for resource in resources:
            slope = sum(demands[i].get(resource, 0) * weights[i] for i in active)
            if slope:
                used = sum(d.get(resource, 0) * v for d, v in zip(demands, x))
                steps[resource] = (ratio(capacity[resource])-used)/slope
                delta = min(delta, steps[resource])
        require(delta >= 0, "capacity")
        for i in active:
            x[i] += delta * weights[i]
        saturated = {r for r, step in steps.items() if step == delta}
        active = {i for i in active if x[i] < caps[i] and
                  not any(demands[i].get(r, 0) for r in saturated)}
    return tuple(x)


@dataclass(frozen=True)
class Combination(Record):
    profiles: tuple
    fractions: tuple
    id: object = None
    failure: object = None

    @property
    def status(self):
        return self.failure.status if self.failure else "READY"


def _calibrate_combo(spec, bases):
    n = len(bases)
    require(spec.get("independent") and len(spec["checks"]) == n and n > 1, "checks")
    require(len({c["id"] for c in spec["checks"]}) == n, "checks")
    windows = spec["windows"]
    width = ratio(spec["window_ns"])
    require(width > 0 and windows and all(len(row) == n for row in windows), "windows")
    controls = spec.get("controls", {})
    ratios, totals, caps = [], [], []
    for i, base in enumerate(bases):
        require(base.totals is not None, "missing_resource")
        event = [row[i] for row in windows]
        require(all(0 < ratio(p) <= 1 and ratio(b) >= 0 for p, b in event), "zero_progress")
        ratios.append(median([ratio(p)*base.body/width for p, _ in event]))
        volume = dict(base.totals)
        # p is the observed completed fraction. bytes / p is the total at unit
        # work, including the cold-traffic case where the solo counter was zero.
        hbm = median([ratio(b)/ratio(p) for p, b in event])
        require(hbm >= 0, "demand")
        cap = Fraction(1)
        if str(i) in controls:
            control = controls[str(i)]
            require(control.get("non_bandwidth") and control.get("spare"), "control")
            require(hbm == volume.get("HBM", 0), "duplicate_loss")
            cap = min(cap, median([ratio(p) for p in control["ratios"]]))
            require(cap > 0, "zero_progress")
        if "HBM" in volume or hbm:
            volume["HBM"] = hbm
        totals.append(volume)
        caps.append(cap)
    mean = sum(ratios) / n
    weights = [x/mean for x in ratios]
    demands = [{k: v/b.body for k, v in total.items()} for total, b in zip(totals, bases)]
    capacity = spec["capacity"]
    fractions = weighted_rates(demands, capacity, weights, caps)
    for k, limit in capacity.items():
        measured = sum(d.get(k, 0)*v for d, v in zip(demands, ratios))
        require(measured <= ratio(limit), "capacity")
    for i, base in enumerate(bases):
        x = fractions[i]
        require(x > 0, "zero_progress")
        check = spec["checks"][i]
        require(check["id"] not in spec["points"] and check["x"] == i, "checks")
        progress = min(1, x*ratio(check["window_ns"])/base.body)
        verify(check, sum(base.fixed)+base.body/x, totals[i], progress)
    return freeze(dict(weights=weights, caps=caps, demands=demands, fractions=fractions))


def _index(rows):
    index = {}
    for row in rows:
        if row["id"] in index:
            raise InputError("duplicate", "performance", row["id"])
        index[row["id"]] = freeze(row)
    return freeze(index)


def _reason(error):
    return str(error) if isinstance(error, Disabled) else "metadata"


def _scope(spec, state):
    """Whole-record applicability and isolation are caller-proved properties."""
    evidence = spec.evidence
    require(spec.totals is not None or state.get("isolated"), "timing_only")
    require(not evidence.get("inseparable") or state.get("serial"), "serial_only")
    if evidence.get("collective"):
        require(state.get("isolated") and state.get("indivisible"), "whole_only")
    if evidence.get("covers"):
        require(tuple(state.get("covers", ())) == evidence["covers"], "covered_stages")


@dataclass(frozen=True)
class PerformanceModel(Record):
    version: str
    source: str
    points: Mapping
    fits: Mapping
    interpolation: Mapping
    combinations: Mapping
    measured: Mapping
    disabled: Mapping
    dependencies: Mapping

    @classmethod
    def build(cls, table):
        if isinstance(table, cls):
            return table
        version = table.get("version")
        if version is None:
            raise InputError("version", "performance")
        points, fits, interpolation, combinations = (
            _index(table.get(name, ())) for name in ("points", "fits", "interpolation", "combinations"))
        all_specs = (*points.values(), *fits.values(), *interpolation.values(), *combinations.values())
        _index(all_specs)
        measured, disabled, dependencies = {}, {}, {}
        for k, point in points.items():
            try:
                measured[k] = measurement(point, version)
            except (ValueError, TypeError, KeyError, ArithmeticError) as error:
                disabled[k] = _reason(error)
        for spec in all_specs:
            deps = tuple(spec.get("points", ())) + tuple(c["id"] for c in spec.get("checks", ()))
            k = spec["id"]
            dependencies[k] = deps
            if spec.get("revoked") or k in table.get("revoked", ()):
                disabled[k] = "revoked"
            elif spec.get("version") != version:
                disabled[k] = "version"
            elif any(d in table.get("revoked", ()) for d in deps):
                disabled[k] = "revoked"
            elif any(d in disabled for d in deps):
                disabled[k] = next(disabled[d] for d in deps if d in disabled)
            elif any(d not in points for d in spec.get("points", ())):
                disabled[k] = "dependency"
        for k in disabled:
            measured.pop(k, None)
        return cls(version, table.get("source", "synthetic"), points, fits, interpolation,
                   combinations, measured, disabled, dependencies)

    @property
    def fingerprint(self):
        return digest(self)

    def _candidates(self, key, disabled):
        exact = [k for k, p in self.points.items() if p.get("key") == key and k in self.measured]
        if len(exact) == 1:
            yield self.measured[exact[0]]
        elif exact:
            disabled.update({k: "point_conflict" for k in exact})
        fits = []
        if key.get("kind") == "transfer":
            for k, spec in self.fits.items():
                if k in disabled or without_axis(spec["key"], "size") != without_axis(key, "size"):
                    continue
                lo, hi = spec["interval"]
                if lo <= key["size"] < hi:
                    fits.append(spec)
                else:
                    disabled[k] = "range"
        interps = [spec for k, spec in self.interpolation.items()
                   if k not in disabled and spec["key"] == key]
        for method, records in (("fit", fits), ("interpolation", interps)):
            if len(records) > 1:
                reason = "fit_overlap" if method == "fit" else "axis_conflict"
                disabled.update({r["id"]: reason for r in records})
            elif records:
                spec = records[0]
                try:
                    yield derive(spec, key, method, self.points, self.measured, disabled)
                except (ValueError, TypeError, ArithmeticError, KeyError) as error:
                    disabled[spec["id"]] = _reason(error)

    def lookup(self, stage, state=None):
        """Query with the bound shape and a snapshot of startup cache and residency."""
        state = state or {}
        key = dict(stage["key"])
        for field in ("cache", "residency", "wave"):
            if field in state:
                key[field] = state[field]
        if "lines" in state:
            key["cache"] = cache_state(state["lines"], state.get("ordered"), state["bins"])
            if key["cache"] is None and state.get("pattern") is not None:
                key["cache"] = ("pattern", state["pattern"])
        key = freeze(key)
        peaks = stage.get("peaks", {})
        work = stage.get("essential", ())
        lower = lower_bound(work, peaks)
        discrete = stage.get("discrete", {})
        workspace = count(stage.get("workspace", 0), "workspace")
        disabled = dict(self.disabled)
        location = stage.get("location", digest(key))

        def pending(reason):
            failure = Failure("PENDING", reason, location, work=work, lower=lower, causes=tuple(disabled.items()))
            return ServiceProfile(key, self.version, self.source, lower, discrete, workspace,
                                  failure=failure, disabled=disabled)

        try:
            validate_key(key)
            for basis in self._candidates(key, disabled):
                try:
                    _scope(basis, state)
                    require(basis.body >= lower, "lower_bound")
                    require(basis.workspace >= workspace, "workspace")
                    totals = basis.totals
                    rates = None
                    if totals is not None:
                        require(bool(totals) or state.get("isolated"), "missing_resource")
                        for resource in stage.get("required_resources", ()):
                            require(resource in totals, "missing_resource")
                        if key["kind"] == "transfer":
                            transfer_resources(key, discrete, totals, stage.get("wire", "wire"))
                        rates = {r: amount/basis.body for r, amount in totals.items()}
                        require(all(r not in peaks or v <= ratio(peaks[r]) for r, v in rates.items()), "capacity")
                    return ServiceProfile(key, self.version, self.source, lower, discrete, basis.workspace,
                                          basis, rates, disabled=disabled)
                except Disabled as error:
                    disabled[basis.id] = str(error)
        except (ValueError, TypeError, ArithmeticError, KeyError) as error:
            return pending(_reason(error))
        return pending("uncovered")

    def concurrent(self, profiles, domain, priorities, channels, load):
        """Always pass launch profiles. Recompute corrections from solo measurements."""
        profiles = tuple(profiles)
        ids = tuple(p.basis.id if p.basis else None for p in profiles)
        try:
            require(len(ids) == len(priorities) == len(channels), "uncovered_combo")
            participants = tuple(zip(ids, priorities, channels))
            matched = []
            for s in self.combinations.values():
                if s["domain"] != domain or not s["load"][0] <= load < s["load"][1]:
                    continue
                signature = tuple(zip(s["points"], s["priorities"], s["channels"]))
                if len(signature) == len(s["points"]) and Counter(signature) == Counter(participants):
                    matched.append((s, signature))
            require(len(matched) == 1, "uncovered_combo")
            spec, signature = matched[0]
            key = spec["id"]
            require(key not in self.disabled, self.disabled.get(key))
            require(all(p.version == self.version and p.basis == self.measured.get(k)
                        and p.key == self.points[k]["key"] for p, k in zip(profiles, ids)), "uncovered_combo")
            correction = _calibrate_combo(spec, [self.measured[k] for k in spec["points"]])
            slots = defaultdict(deque)
            for i, member in enumerate(signature):
                slots[member].append(i)
            indices = [slots[member].popleft() for member in participants]
            corrected = tuple(replace(p, rates=correction["demands"][i], weight=correction["weights"][i],
                                      cap=correction["caps"][i], combination=key)
                              for p, i in zip(profiles, indices))
            return Combination(corrected, tuple(correction["fractions"][i] for i in indices), key)
        except (ValueError, TypeError, ArithmeticError, KeyError) as error:
            return Combination(profiles, (), failure=Failure("PENDING", _reason(error), str(domain),
                               work=tuple(p.key for p in profiles), lower=tuple(p.lower for p in profiles)))

    def gaps(self, branches):
        """Map each still competitive branch to unique uncovered queries."""
        gaps = {}
        for name, requests in branches.items():
            missing = {}
            for request in requests:
                if isinstance(request, Mapping):
                    result = self.concurrent(**request)
                    key = (tuple(p.key for p in request["profiles"]), request["domain"],
                           request["priorities"], request["channels"], request["load"])
                else:
                    stage, state = request
                    result = self.lookup(stage, state)
                    key = result.key
                if result.failure:
                    missing[digest(key)] = result.failure
            if missing:
                gaps[name] = missing
        return freeze(gaps)
