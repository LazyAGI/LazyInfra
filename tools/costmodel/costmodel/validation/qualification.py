"""Frozen error estimates and independent blind validation.

Statistics are usable on synthetic fixtures. Only the measured, version-bound
adapter can supply an acceptance to a search.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from statistics import median

from ..common.contracts import Record, digest, freeze
from ..common.units import ratio
from ..search.decisions import Column, decision_key
from .validation import Issue, observe, percentile, semantics, verdict

PARALLEL = ("ordinary", "expert", "table", "grouping", "pipeline")
SCOPE = ("task", "platform", "hardware", "software", "implementation", "protocol",
         "calibration", "acceptance", "shapes", "load", "resources", "window", "uncovered")
EQUIVALENCE = ("kind", "capacity", "allocator", "budget", "role", "load")
PARTITIONS = ("calibration", "validation", "error", "blind")
FAMILY = dict(ordinary="ordinary", expert="expert", table="table", grouping="expert",
              pipeline="device", implementation="communication", schedule="stream")
QUERIES = ("Q1", "Q2", "Q3", "Q4", "Q5")


def _prefix(key, issues):
    return tuple(Issue((key,*q.location),q.reason,q.expected,q.actual,q.status) for q in issues)


def _choices(columns, supplied):
    if supplied.keys() != columns.keys():
        return None
    values = []
    for key, options in columns.items():
        col = Column(FAMILY.get(key, "storage"), key, options)
        if supplied[key] not in col.values:
            return None
        values.append(col.choose(supplied[key]))
    return tuple(values)


def _parallel(choices):
    return tuple(choices.get(k) for k in PARALLEL)


def scope_issues(expected, supplied):
    return tuple(Issue(("scope", k), "scope", expected.get(k), supplied.get(k))
                 for k in SCOPE if expected.get(k) is None or
                 freeze(expected.get(k)) != freeze(supplied.get(k)))


def _partition(study):
    registrations = study.get("partitions", {})
    seen = set()
    for name in PARTITIONS:
        members = registrations.get(name, ())
        if not members or seen.intersection(members) or len(set(members)) != len(members):
            yield Issue(("partitions", name), "isolation")
        seen.update(members)
    if set(registrations.get("error", ())) != set(study["errors"]):
        yield Issue(("partitions", "error"), "registration")
    if set(registrations.get("blind", ())) != set((*study["speeds"], *study["stress"])):
        yield Issue(("partitions", "blind"), "registration")
    for group in study.get("tuned", ()):
        if group in study["groups"]:
            yield Issue((group,), "tuning_requires_new_group")


def _domain(study):
    """Check supplied actual decisions against a separately enumerated domain."""
    issues = list(_partition(study))
    columns = study["columns"]
    groups = study["groups"]
    bindings = set()
    for key, group in groups.items():
        parallel = _parallel(group.get("parallel", {}))
        binding = (parallel, group.get("load"), group.get("implementation"))
        if None in parallel or None in binding or binding in bindings:
            issues.append(Issue((key,), "coverage_group"))
        bindings.add(binding)
    for ident, data in study["implementations"].items():
        issues.extend(_prefix(ident, semantics(data)))
    candidates = study["candidates"]
    actual_choices = {}
    manifest = set((*study["errors"], *study["speeds"], *study["stress"]))
    if manifest != set(candidates):
        issues.append(Issue(("domain",), "unlisted_candidate", len(candidates), len(manifest)))
    chosen, by_role = {}, {}
    for role in ("errors", "speeds", "stress"):
        actual = {}
        for key in sorted(study[role]):
            item = candidates.get(key, {})
            group = groups.get(item.get("group"), {})
            choice = item.get("choices", {})
            decision = _choices(columns, choice)
            if not decision:
                issues.append(Issue((key,), "actual_choice"))
                continue
            if (_parallel(choice) != _parallel(group.get("parallel", {}))
                    or item.get("load") != group.get("load")
                    or item.get("implementation") != group.get("implementation")):
                issues.append(Issue((key,), "binding"))
            if choice.get("implementation") not in study["implementations"]:
                issues.append(Issue((key,), "unknown_implementation"))
            if not item.get("complete") or not item.get("eligible"):
                issues.append(Issue((key,), "incomplete"))
            if study.get("source")=="measured":
                actual_key = item.get("actual")
                if not actual_key or actual_choices.setdefault(actual_key,decision) != decision:
                    issues.append(Issue((key,), "decision_identity"))
                if (not item.get("plan") or not item.get("version") or not item.get("evidence")
                        or item.get("prediction") != digest((item.get("version"),item.get("plan")))):
                    issues.append(Issue((key,), "prediction_version"))
                for rid, resource in study["scope"]["resources"].items():
                    if item.get("budgets", {}).get(rid) != resource.get("budget"):
                        issues.append(Issue((key,rid), "resource_budget"))
            if decision in actual:
                original = candidates[actual[decision]]
                compare = ("step_ms", "peaks", "group", "version")
                if any(original.get(k) != item.get(k) for k in compare):
                    issues.append(Issue((key,), "duplicate_conflict"))
                continue
            actual[decision] = key
            chosen[key] = decision
        by_role[role] = actual
    errors, speeds, stress = (set(by_role[name]) for name in ("errors", "speeds", "stress"))
    if errors & (speeds | stress) or speeds & stress:
        issues.append(Issue(("partition",), "configuration_leak"))
    enumerated = {_choices(columns, row) for row in study.get("enumerated", ())}
    illegal = set()
    for key, item in study.get("illegal", {}).items():
        if not item.get("proof"):
            issues.append(Issue(("illegal", key), "missing_proof"))
        illegal.add(_choices(columns, item.get("choices", {})))
    if None in enumerated or speeds & illegal or enumerated != speeds | illegal:
        issues.append(Issue(("domain",), "enumeration", len(enumerated), len(speeds | illegal)))
    if study.get("pruned") != 0:
        issues.append(Issue(("domain",), "speed_pruning"))
    return chosen, {role:tuple(rows.values()) for role, rows in by_role.items()}, issues


def _canonical(study, keys, records, issues):
    """Resolve imported identifiers through the same actual decisions as the seal."""
    candidates = study["candidates"]
    ids = {candidates[k]["choices"]:k for k in keys}
    aligned = {}
    for supplied, record in records.items():
        choices = candidates.get(supplied, {}).get("choices")
        key = ids.get(choices)
        if key is None:
            issues.append(Issue((supplied,), "unregistered"))
        elif key in aligned and aligned[key] != record:
            issues.append(Issue((supplied,), "duplicate_observation"))
        else:
            aligned[key] = record
    return aligned


def _launches(*datasets):
    owners = {}
    for rows in datasets:
        for key, row in rows.items():
            for run in row.get("repeats", ()):
                for field in ("id", "timing", "trace"):
                    label = run.get(field)
                    if label is not None and owners.setdefault(label,key) != key:
                        yield Issue((key,field), "shared_launch", owners[label], label)


def _classes(study, group, resources, pairs):
    """Share only coverage evidence for classes verified by exchanged loads."""
    classes = {k:k for k in resources}
    issues = []
    assigned = set()
    for name, spec in study.get("classes", {}).items():
        keys = spec.get("resources", ())
        valid = len(keys)>1 and not assigned.intersection(keys) and set(keys) <= resources.keys()
        for field in EQUIVALENCE:
            values = {resources.get(k, {}).get(field) for k in keys}
            valid &= len(values) == 1 and None not in values
        swaps = spec.get("swaps", {}).get(group, {})
        tol = spec.get("tolerance", {})
        for ident in pairs:
            positions = {v.get("position") for v in swaps.get(ident, {}).values()}
            if positions != set(keys):
                valid = False
        for key in keys:
            for ident, (candidate, observed) in pairs.items():
                reading = swaps.get(ident, {}).get(key, {})
                peak = observed.peaks.get(key)
                predicted = candidate.get("peaks", {}).get(key)
                if peak is None or predicted is None or reading.get("position") not in set(keys)-{key}:
                    valid = False
                    continue
                for metric, baseline in (("peak",peak),("error",peak-predicted)):
                    if metric not in reading or abs(reading[metric]-baseline) > tol.get(metric, 0):
                        valid = False
        if not valid or not pairs:
            issues.append(Issue((group, name), "exchangeability"))
            continue
        assigned.update(keys)
        for key in keys:
            classes[key] = ("shared", name)
    return classes, issues


def _read(study, key, observations, stress):
    candidate = study["candidates"][key]
    row = observations.get(key)
    if row is None or freeze(row.get("choices")) != candidate["choices"]:
        return None, [Issue((key,), "missing_pair")]
    if row.get("source") != study.get("source") or candidate.get("source") != study.get("source"):
        return None, [Issue((key,), "provenance")]
    if study.get("source")=="measured" and row.get("actual") != candidate.get("actual"):
        return None, [Issue((key,), "decision_identity")]
    observed = observe(study["runtime"], row, study["scope"]["resources"], stress=stress)
    return observed, list(_prefix(key, observed.issues))


@dataclass(frozen=True)
class Estimate(Record):
    corrections: object
    p95: object
    pairs: tuple
    classes: object
    issues: tuple
    version: str

    def interval(self, step):
        if self.p95 is not None and step is not None:
            value = ratio(step)
            half = value * self.p95
            return max(0, value-half), value+half


def _estimate(study, group, keys, observations):
    issues, residuals, pairs = [], [], {}
    resources = study["scope"]["resources"]
    rows = {}
    for key in keys:
        candidate = study["candidates"][key]
        observed, gaps = _read(study, key, observations, False)
        issues.extend(gaps)
        if observed is None:
            continue
        pairs[key] = candidate, observed
        forecast = candidate.get("step_ms")
        if (forecast is None or ratio(forecast) <= 0 or observed.step_ms is None or
                observations[key].get("semantic") != "PASS" or observed.first_failure):
            issues.append(Issue((key,), "error_pair"))
        else:
            error = abs(ratio(forecast)-observed.step_ms) / ratio(forecast)
            residuals.append(error)
            rows[key] = (ratio(forecast),observed.step_ms,error)
    enough = len(residuals) == len(keys) and len(keys) >= 20
    if not enough:
        issues.append(Issue((group,), "error_count", max(len(keys),20), len(residuals)))
    corrections = {}
    for rid in resources:
        deltas = []
        for key, (predicted, observed) in pairs.items():
            peak = predicted.get("peaks", {}).get(rid)
            if (type(peak) == int and peak >= 0 and rid in observed.peaks and
                    predicted.get("complete") and len(observations[key]["repeats"]) >= 3):
                deltas.append(observed.peaks[rid]-peak)
        if not deltas or len(deltas) != len(keys):
            issues.append(Issue((group, rid), "error_peaks", len(keys), len(deltas)))
            corrections[rid] = None
        else:
            corrections[rid] = max(0, max(deltas))
    classes, gaps = _classes(study, group, resources, pairs)
    issues.extend(gaps)
    p95 = percentile(residuals) if enough else None
    paired = [(key,study["candidates"][key],observations.get(key)) for key in keys]
    version = digest((study["scope"], group, paired, corrections, p95, classes))
    return Estimate(corrections,p95,tuple(rows.items()),classes,issues,version)


@dataclass(frozen=True)
class Prediction(Record):
    step_ms: object
    capacity: object
    status: str
    interval: object


def _predict(candidate, resources, estimate):
    step = candidate.get("step_ms")
    step = ratio(step) if step is not None and ratio(step)>0 else None
    states = {}
    for key, resource in resources.items():
        raw = candidate.get("peaks", {}).get(key)
        budget = resource.get("budget")
        correction = estimate.corrections[key]
        status, margin = "PENDING", None
        if type(raw) == int and raw >= 0 and type(budget) == int and budget >= 0:
            if correction is not None:
                margin = budget-raw-correction
            if raw > budget or key in candidate.get("allocation_failures", ()):
                status = "REJECTED"
            elif margin is not None and margin >= 0:
                status = "PASS"
        states[key] = dict(raw=raw, budget=budget, correction=correction, margin=margin, status=status)
    statuses = {v["status"] for v in states.values()}
    if "REJECTED" in statuses or candidate.get("rejected"):
        status = "REJECTED"
    elif statuses == {"PASS"} and step is not None and candidate.get("complete"):
        status = "PASS"
    else:
        status = "PENDING"
    return Prediction(step, states, status, estimate.interval(step))


@dataclass(frozen=True)
class SealedDomain(Record):
    study: object
    errors: object
    orders: object
    roles: object
    estimates: object
    predictions: object
    ranking: tuple
    issues: tuple
    schema: str = "D12.v1"

    @property
    def fingerprint(self):
        return digest(self)

    @property
    def top(self):
        return self.ranking[:3]


def seal(study, errors):
    """Freeze rules, registered errors, screening and full order before accepting blind data."""
    study, errors = freeze(study), freeze(errors)
    chosen, roles, issues = _domain(study)
    issues.extend(scope_issues(study["scope"], study["scope"]))
    if not study["scope"]["resources"]:
        issues.append(Issue(("resources",), "missing"))
    errors = _canonical(study, roles["errors"], errors, issues)
    candidates = study["candidates"]
    estimates, forecasts, orders = {}, {}, {}
    for group in study["groups"]:
        keys = tuple(k for k in roles["errors"] if candidates[k]["group"] == group)
        estimates[group] = _estimate(study, group, keys, errors)
    for key in (*roles["speeds"], *roles["stress"]):
        item = candidates[key]
        group = item.get("group")
        if group not in estimates:
            issues.append(Issue((key,), "unknown_group"))
            continue
        forecasts[key] = _predict(item, study["scope"]["resources"], estimates[group])
        orders[key] = decision_key(chosen[key])
    passing = [key for key in roles["speeds"] if key in forecasts and forecasts[key].status == "PASS"]
    ranking = sorted(passing, key=lambda key:(forecasts[key].step_ms, orders[key]))
    return SealedDomain(study, errors, orders, roles, estimates, forecasts, ranking, issues)


def speed_metrics(pairs):
    if not pairs:
        return {}
    differences = [ratio(p)-ratio(t) for p,t in pairs]
    errors = [abs(d)/ratio(t) for d,(_,t) in zip(differences,pairs)]
    return dict(median=median(errors), p95=percentile(errors),
                mae_ms=sum(map(abs,differences))/len(pairs), bias_ms=sum(differences)/len(pairs))


def _coverage(key, observed, prediction, classes, data, stress):
    """Return per-resource proof sets and violations, independent of speed eligibility."""
    issues = []
    over, near = set(), set()
    details = observed.first_failure or {}
    failure = details.get("resource")
    unidentified = bool(details) and failure not in classes
    if unidentified:
        possible = details.get("related") or tuple(classes)
        passed = all(prediction.capacity.get(r, {}).get("status")=="PASS" for r in possible)
        issues.append(Issue((key,), "unlocated_overrun", possible, details,
                            "FAIL" if passed else "PENDING"))
    for rid, resource in prediction.capacity.items():
        peak = observed.peaks.get(rid)
        budget = resource["budget"]
        if budget is None:
            issues.append(Issue((key, rid), "budget"))
            continue
        excess = peak is not None and peak > budget
        if excess or rid == failure:
            over.add(classes[rid])
            if not details:
                issues.append(Issue((key, rid), "first_allocation"))
            if resource["status"] == "PASS":
                issues.append(Issue((key, rid), "false_release", budget, peak, "FAIL"))
        elif resource["status"] == "PASS" and resource["margin"]*20 < budget:
            near.add(classes[rid])
    measured_overload = bool(details) or bool(over)
    if data.get("budget_only"):
        over.clear()
        near.clear()
        issues.append(Issue((key,), "software_budget_only"))
    if (measured_overload or data.get("semantic") == "FAIL") and prediction.status == "PASS":
        issues.append(Issue((key,), "infeasible_accepted", status="FAIL"))
    if data.get("semantic") == "FAIL":
        issues.append(Issue((key,), "semantic", status="FAIL"))
    complete = (not measured_overload and observed.peaks.keys() == prediction.capacity.keys()
                and data.get("semantic") == "PASS" and observed.step_ms is not None)
    return issues, near if complete else set(), over, complete and not stress


@dataclass(frozen=True)
class GroupReport(Record):
    status: str
    issues: tuple
    rows: object
    speed: object
    statistics: object
    near: object
    overload: object
    coverage: object


def _group(domain, group, observations, selected):
    estimate = domain.estimates[group]
    issues = list(estimate.issues)
    candidates = domain.study["candidates"]
    near, over = defaultdict(list), defaultdict(list)
    observed, speed = {}, {}
    unresolved, false_rejection = [], []
    intervals = covered = total = 0
    for key in selected:
        if candidates[key].get("group") != group:
            continue
        total += 1
        stress = key in domain.roles["stress"]
        measurement, gaps = _read(domain.study, key, observations, stress)
        issues.extend(gaps)
        if gaps:
            unresolved.append(key)
        if measurement is None:
            continue
        observed[key] = measurement
        prediction = domain.predictions[key]
        failures, critical, exceeded, eligible = _coverage(
            key, measurement, prediction, estimate.classes, observations[key], stress)
        issues.extend(failures)
        if any(i.status == "PENDING" for i in failures) and key not in unresolved:
            unresolved.append(key)
        for resource in critical:
            near[resource].append(key)
        for resource in exceeded:
            over[resource].append(key)
        if not eligible:
            continue
        truth = measurement.step_ms
        speed[key] = (prediction.step_ms, truth)
        if prediction.status != "PASS":
            if prediction.status == "REJECTED":
                false_rejection.append(key)
            # A missing pre-registered correction blocks qualification before screening.
            incomplete = None in estimate.corrections.values() and prediction.status == "PENDING"
            if not incomplete or prediction.step_ms is None:
                issues.append(Issue((key,), "false_rejection" if prediction.status=="REJECTED"
                                    else "missing_prediction", "PASS", prediction.status, "FAIL"))
        if prediction.interval:
            intervals += 1
            lo, hi = prediction.interval
            covered += int(lo <= truth <= hi)
    for ident in dict.fromkeys(estimate.classes.values()):
        if ident not in near or ident not in over:
            issues.append(Issue((group,ident), "capacity_coverage", (True,True),
                                (ident in near,ident in over)))
    if len(speed)<20:
        issues.append(Issue((group,), "speed_count", 20, len(speed)))
    metrics = {}
    if speed and all(p is not None for p,t in speed.values()):
        metrics = speed_metrics(tuple(speed.values()))
        if len(speed)>=20 and (metrics["median"]>Fraction(1,20) or metrics["p95"]>Fraction(1,10)):
            issues.append(Issue((group,), "speed_error", (Fraction(1,20),Fraction(1,10)),
                                (metrics["median"],metrics["p95"]), "FAIL"))
    coverage = dict(total=total, paired=len(observed), unresolved=unresolved, false_rejection=false_rejection,
                    speed=len(speed), intervals=intervals, covered=covered,
                    interval_fraction=Fraction(covered, intervals) if intervals else None,
                    fraction=Fraction(total-len(unresolved),total) if total else None)
    return GroupReport(verdict(issues), issues, observed, speed, metrics, near, over, coverage)


def directions(speed, families):
    """Each actual configuration appears once. Strict 5% denominator is faster truth."""
    counts = {"all":[0,0],"cross":[0,0]}
    wrong = []
    for a,b in combinations(speed, 2):
        x, left = speed[a]
        y, right = speed[b]
        if abs(left-right)*20 <= min(left,right):
            continue
        correct = x is not None and y is not None and (x-y)*(left-right)>0
        if not correct:
            wrong.append((a,b))
        for name in ("all","cross"):
            if name == "cross" and families[a] == families[b]:
                continue
            counts[name][0] += 1
            counts[name][1] += int(correct)
    return dict(**counts, wrong=wrong)


def direction_issues(table, multiple):
    issues = []
    for name in ("all","cross") if multiple else ("all",):
        n, right = table[name]
        if n < 20:
            issues.append(Issue((name,), "pairs", 20, n))
        elif right*10 < n*9:
            issues.append(Issue((name,), "direction", Fraction(9,10), Fraction(right,n), "FAIL"))
    return tuple(issues)


def _cost(study, rows, speed, order, approved):
    baseline = study.get("costs", {})
    costs = dict(calibration=baseline.get("calibration"), validation=baseline.get("validation"),
                 recorded_hours=sum(ratio(v["card_hours"]) for v in rows.values() if "card_hours" in v))
    if approved and all(rows[k].get("card_hours") is not None and ratio(rows[k]["card_hours"])>=0 for k in speed):
        # Each prefix charge is for a whole config. For the exhaustively validated
        # comparison, use the shortest prefix of the sealed top three at its loss.
        costs.update(exhaustive_count=len(speed), exhaustive_hours=sum(ratio(rows[k]["card_hours"]) for k in speed))
        best = min(speed[k][1] for k in order[:3])
        n = next(i+1 for i,k in enumerate(order[:3]) if speed[k][1]==best)
        costs.update(screen_count=n, screen_hours=sum(ratio(rows[k]["card_hours"]) for k in order[:n]))
    return costs


@dataclass(frozen=True)
class Report(Record):
    source: str
    status: str
    scope: object
    groups: object
    ranking: tuple
    directions: object
    winner: object
    shortlist: object
    costs: object
    issues: tuple
    seal: str
    selection: tuple


def evaluate(domain, blind, subset=None):
    """Evaluate against the sealed prediction, including rejected and unknown rows."""
    study = domain.study
    issues = list(domain.issues)
    candidates = study["candidates"]
    keys = (*domain.roles["speeds"], *domain.roles["stress"])
    blind = _canonical(study,keys,blind,issues)
    issues.extend(_launches(domain.errors, blind))
    requested = set(domain.roles["speeds"] if subset is None else subset)
    if not requested or not requested <= set(domain.roles["speeds"]):
        issues.append(Issue(("subset",), "unverified_domain"))
    selected = tuple(k for k in keys if k in requested or k in domain.roles["stress"])
    ranking = tuple(k for k in domain.ranking if k in requested)
    groups = {key:_group(domain,key,blind,selected) for key in study["groups"]}
    speed, families = {}, {}
    for key, group in groups.items():
        issues.extend(group.issues)
        speed.update(group.speed)
        for ident in group.speed:
            families[ident] = _parallel(candidates[ident]["choices"])
    table = directions(speed,families)
    multiple = len({_parallel(g["parallel"]) for g in study["groups"].values()})>1
    issues.extend(direction_issues(table,multiple))
    winner = shortlist = None
    if len(ranking)<3 or not all(key in speed for key in ranking[:3]):
        issues.append(Issue(("top",), "unmeasured", ranking[:3], tuple(k for k in ranking[:3] if k in speed)))
    if speed and ranking and ranking[0] in speed:
        best = min(t for _,t in speed.values())
        observed_loss = speed[ranking[0]][1]/best
        if observed_loss > Fraction(21,20):
            issues.append(Issue((ranking[0],), "winner", Fraction(21,20), observed_loss, "FAIL"))
        # A witnessed violation remains conclusive even if a different row is missing.
        # Withhold reported losses until the entire selected set has matched records.
        if not any(i.status=="PENDING" for i in issues):
            winner = observed_loss
            if len(ranking)>=3 and all(key in speed for key in ranking[:3]):
                shortlist = min(speed[k][1] for k in ranking[:3])/best
    status = verdict(issues)
    costs = _cost(study, blind, speed, ranking, status=="PASS")
    return Report(study.get("source"), status, study["scope"], groups, ranking, table,
                  winner, shortlist, costs, issues, domain.fingerprint, selected)
