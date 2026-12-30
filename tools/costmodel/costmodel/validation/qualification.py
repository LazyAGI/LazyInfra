"""Frozen error estimates and independent blind validation.

Statistics are usable on synthetic fixtures. Only the measured, version-bound
adapter can supply an acceptance to a search.
"""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from statistics import median

from ..common.contracts import InputError, FrozenRecord, digest, freeze
from ..common.units import ratio
from ..search.decisions import Column, decision_key
from .validation import Issue, Issues, observe, percentile, prefix, semantics, verdict

PARALLEL = ("ordinary", "expert", "table", "grouping", "pipeline")
SCOPE = ("task", "platform", "hardware", "software", "implementation", "protocol",
         "calibration", "acceptance", "shapes", "load", "resources", "window", "uncovered")
EQUIVALENCE = ("kind", "capacity", "allocator", "budget", "role", "load")
PARTITIONS = ("calibration", "validation", "error", "blind")
FAMILY = dict(ordinary="ordinary", expert="expert", table="table", grouping="expert",
              pipeline="device", implementation="communication", schedule="stream")
QUERIES = ("Q1", "Q2", "Q3", "Q4", "Q5")


def _choices(columns, supplied):
    if supplied.keys() != columns.keys():
        return None
    try:
        return tuple(column.choose(supplied[key]) for key, column in columns.items())
    except InputError:
        return None


def _parallel(choices):
    return tuple(choices.get(k) for k in PARALLEL)


def scope_issues(expected, supplied):
    return tuple(Issue(("scope", k), "scope", expected.get(k), supplied.get(k))
                 for k in SCOPE if expected.get(k) is None or
                 digest(expected[k]) != digest(supplied.get(k)))


def _partition(study):
    registrations = study.get("partitions", {})
    seen = set()
    for name in PARTITIONS:
        members = registrations.get(name, ())
        if not members or seen.intersection(members) or len(set(members)) != len(members):
            yield Issue(("partitions", name), "isolation")
        seen.update(members)
    for name, expected in (("error", study["errors"]), ("blind", (*study["speeds"], *study["stress"]))):
        if set(registrations.get(name, ())) != set(expected):
            yield Issue(("partitions", name), "registration")
    for group in study.get("tuned", ()):
        if group in study["groups"]:
            yield Issue((group,), "tuning_requires_new_group")


def _domain(study):
    """Check supplied actual decisions against a separately enumerated domain."""
    issues = Issues(_partition(study))
    columns = {key: Column(FAMILY.get(key, "storage"), key, values) for key, values in study["columns"].items()}
    groups = study["groups"]
    bindings = set()
    for key, group in groups.items():
        parallel = _parallel(group.get("parallel", {}))
        binding = (parallel, group.get("load"), group.get("implementation"))
        issues.check(None not in parallel and None not in binding and binding not in bindings, (key,), "coverage_group")
        bindings.add(binding)
    for ident, data in study["implementations"].items():
        issues.extend(prefix(ident, semantics(data)))
    candidates = study["candidates"]
    actual_choices = {}
    manifest = set((*study["errors"], *study["speeds"], *study["stress"]))
    issues.check(manifest == candidates.keys(), ("domain",), "unlisted_candidate", len(candidates), len(manifest))
    chosen, by_role = {}, {}
    for role in ("errors", "speeds", "stress"):
        actual = {}
        for key in sorted(study[role]):
            item = candidates.get(key, {})
            group = groups.get(item.get("group"), {})
            choice = item.get("choices", {})
            decision = _choices(columns, choice)
            if not issues.check(decision, (key,), "actual_choice"):
                continue
            issues.check(_parallel(choice) == _parallel(group.get("parallel", {}))
                         and item.get("load") == group.get("load")
                         and item.get("implementation") == group.get("implementation"), (key,), "binding")
            issues.check(choice.get("implementation") in study["implementations"], (key,), "unknown_implementation")
            issues.check(item.get("complete") is True and item.get("eligible") is True, (key,), "incomplete")
            if study.get("source")=="measured":
                actual_key = item.get("actual")
                issues.check(actual_key and actual_choices.setdefault(actual_key, decision) == decision,
                             (key,), "decision_identity")
                if (not item.get("plan") or not item.get("version") or not item.get("evidence")
                        or item.get("prediction") != digest((item.get("version"),item.get("plan")))):
                    issues.append(Issue((key,), "prediction_version"))
                for rid, resource in study["scope"]["resources"].items():
                    issues.check(item.get("budgets", {}).get(rid) == resource.get("budget"),
                                 (key, rid), "resource_budget")
            original = actual.setdefault(decision, key)
            if key == original:
                chosen[key] = decision
            elif any(candidates[original].get(k) != item.get(k) for k in (
                    "step_ms", "peaks", "group", "version", "plan", "source", "rejected", "allocation_failures")):
                issues.append(Issue((key,), "duplicate_conflict"))
        by_role[role] = actual
    errors, speeds, stress = (set(by_role[name]) for name in ("errors", "speeds", "stress"))
    issues.check(errors.isdisjoint(speeds | stress) and speeds.isdisjoint(stress), ("partition",), "configuration_leak")
    enumerated = {_choices(columns, row) for row in study.get("enumerated", ())}
    illegal = set()
    for key, item in study.get("illegal", {}).items():
        issues.check(item.get("proof"), ("illegal", key), "missing_proof")
        illegal.add(_choices(columns, item.get("choices", {})))
    if None in enumerated or speeds & illegal or enumerated != speeds | illegal:
        issues.append(Issue(("domain",), "enumeration", len(enumerated), len(speeds | illegal)))
    issues.check(study.get("pruned") == 0, ("domain",), "speed_pruning")
    return chosen, {role:tuple(rows.values()) for role, rows in by_role.items()}, issues


def _canonical(study, keys, records, issues):
    """Resolve imported identifiers through the same actual decisions as the seal."""
    candidates = study["candidates"]
    ids = {candidates[k]["choices"]:k for k in keys}
    aligned = {}
    for supplied, record in records.items():
        key = ids.get(candidates.get(supplied, {}).get("choices"))
        if key is None:
            issues.append(Issue((supplied,), "unregistered"))
        elif aligned.setdefault(key, record) != record:
            issues.append(Issue((supplied,), "duplicate_observation"))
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
        members = set(keys)
        valid = len(keys)>1 and assigned.isdisjoint(members) and members <= resources.keys()
        for field in EQUIVALENCE:
            values = {resources.get(k, {}).get(field) for k in keys}
            valid &= len(values) == 1 and None not in values
        swaps = spec.get("swaps", {}).get(group, {})
        tol = spec.get("tolerance", {})
        for ident, (candidate, observed) in pairs.items():
            readings = swaps.get(ident, {})
            valid &= {v.get("position") for v in readings.values()} == members
            for key in keys:
                reading = readings.get(key, {})
                peak = observed.peaks.get(key)
                predicted = candidate.get("peaks", {}).get(key)
                if peak is None or predicted is None or reading.get("position") not in members-{key}:
                    valid = False
                    continue
                for metric, baseline in (("peak",peak),("error",peak-predicted)):
                    if metric not in reading or abs(reading[metric]-baseline) > tol.get(metric, 0):
                        valid = False
        if not valid or not pairs:
            issues.append(Issue((group, name), "exchangeability"))
            continue
        assigned.update(members)
        classes.update(dict.fromkeys(keys, ("shared", name)))
    return classes, issues


def _pairs(study, keys, observations, issues, stress=()):
    """Join registered choices to independently observed rows in registration order."""
    source = study.get("source")
    for key in keys:
        candidate = study["candidates"][key]
        row = observations.get(key)
        if row is None or freeze(row.get("choices")) != candidate["choices"]:
            issues.append(Issue((key,), "missing_pair"))
        elif row.get("source") != source or candidate.get("source") != source:
            issues.append(Issue((key,), "provenance"))
        elif source == "measured" and row.get("actual") != candidate.get("actual"):
            issues.append(Issue((key,), "decision_identity"))
        else:
            observed = observe(study["runtime"], row, study["scope"]["resources"], stress=key in stress)
            issues.extend(prefix(key, observed.issues))
            yield key, candidate, observed


class Estimate(FrozenRecord):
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


def _step(candidate):
    value = candidate.get("step_ms")
    if value is not None and (step := ratio(value)) > 0:
        return step


def _estimate(study, group, keys, observations):
    issues, rows = Issues(), {}
    resources = study["scope"]["resources"]
    pairs = {}
    errors = {rid: [] for rid in resources}
    for key, candidate, observed in _pairs(study, keys, observations, issues):
        pairs[key] = candidate, observed
        if candidate.get("complete") is True and len(observations[key].get("repeats", ())) >= 3:
            for rid, measured in observed.peaks.items():
                peak = candidate.get("peaks", {}).get(rid)
                if type(peak) is int and peak >= 0:
                    errors[rid].append(measured - peak)
        value = _step(candidate)
        if (value is None or observed.step_ms is None or
                observations[key].get("semantic") != "PASS" or observed.first_failure):
            issues.append(Issue((key,), "error_pair"))
        else:
            rows[key] = (value, observed.step_ms, abs(value-observed.step_ms) / value)
    enough = len(rows) == len(keys) and len(keys) >= 20
    issues.check(enough, (group,), "error_count", max(len(keys), 20), len(rows))
    corrections = dict.fromkeys(resources)
    for rid, deltas in errors.items():
        if issues.check(deltas and len(deltas) == len(keys), (group, rid), "error_peaks", len(keys), len(deltas)):
            corrections[rid] = max(0, max(deltas))
    classes, gaps = _classes(study, group, resources, pairs)
    issues.extend(gaps)
    p95 = percentile(error for _, _, error in rows.values()) if enough else None
    paired = [(key,study["candidates"][key],observations.get(key)) for key in keys]
    version = digest((study["scope"], group, paired, corrections, p95, classes))
    return Estimate(corrections,p95,tuple(rows.items()),classes,issues,version)


class Prediction(FrozenRecord):
    step_ms: object
    capacity: object
    status: str
    interval: object


def _predict(candidate, resources, estimate):
    step = _step(candidate)
    states = {}
    for key, resource in resources.items():
        raw = candidate.get("peaks", {}).get(key)
        budget = resource.get("budget")
        correction = estimate.corrections[key]
        status, margin = "PENDING", None
        if key in candidate.get("allocation_failures", ()):
            status = "REJECTED"
        elif type(raw) == int and raw >= 0 and type(budget) == int and budget >= 0:
            if correction is not None:
                margin = budget-raw-correction
            if raw > budget:
                status = "REJECTED"
            elif margin is not None and margin >= 0:
                status = "PASS"
        states[key] = dict(raw=raw, budget=budget, correction=correction, margin=margin, status=status)
    statuses = {v["status"] for v in states.values()}
    if "REJECTED" in statuses or candidate.get("rejected"):
        status = "REJECTED"
    elif statuses == {"PASS"} and step is not None and candidate.get("complete") is True:
        status = "PASS"
    else:
        status = "PENDING"
    return Prediction(step, states, status, estimate.interval(step))


class SealedDomain(FrozenRecord):
    study: object
    errors: object
    orders: object
    roles: object
    estimates: object
    predictions: object
    ranking: tuple
    issues: tuple
    schema: str = "D12.v1"

    fingerprint = property(digest)

    @property
    def top(self):
        return self.ranking[:3]


def seal(study, errors):
    """Freeze rules, registered errors, screening and full order before accepting blind data."""
    study, errors = freeze(study), freeze(errors)
    chosen, roles, issues = _domain(study)
    issues.extend(scope_issues(study["scope"], study["scope"]))
    issues.check(study["scope"]["resources"], ("resources",), "missing")
    errors = _canonical(study, roles["errors"], errors, issues)
    candidates = study["candidates"]
    estimates, forecasts, orders = {}, {}, {}
    for group in study["groups"]:
        keys = tuple(k for k in roles["errors"] if candidates[k]["group"] == group)
        estimates[group] = _estimate(study, group, keys, errors)
    for key in (*roles["speeds"], *roles["stress"]):
        item = candidates[key]
        group = item.get("group")
        if not issues.check(group in estimates, (key,), "unknown_group"):
            continue
        forecasts[key] = _predict(item, study["scope"]["resources"], estimates[group])
        orders[key] = decision_key(chosen[key])
    passing = [key for key in roles["speeds"] if key in forecasts and forecasts[key].status == "PASS"]
    ranking = sorted(passing, key=lambda key:(forecasts[key].step_ms, orders[key]))
    return SealedDomain(study, errors, orders, roles, estimates, forecasts, ranking, issues)


def speed_metrics(pairs):
    differences, errors = [], []
    for predicted, actual in pairs:
        truth = ratio(actual)
        difference = ratio(predicted) - truth
        differences.append(difference)
        errors.append(abs(difference) / truth)
    n = len(errors)
    if not n:
        return {}
    return dict(median=median(errors), p95=percentile(errors),
                mae_ms=sum(map(abs,differences))/n, bias_ms=sum(differences)/n)


def _coverage(key, observed, prediction, classes, data, stress):
    """Return per-resource proof sets and violations, independent of speed eligibility."""
    issues = Issues()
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
        if not issues.check(budget is not None, (key, rid), "budget"):
            continue
        excess = peak is not None and peak > budget
        if excess or rid == failure:
            over.add(classes[rid])
            issues.check(details, (key, rid), "first_allocation")
            issues.check(resource["status"] != "PASS", (key, rid), "false_release", budget, peak, "FAIL")
        elif resource["status"] == "PASS" and resource["margin"]*20 < budget:
            near.add(classes[rid])
    measured_overload = bool(details) or bool(over)
    if data.get("budget_only"):
        over.clear()
        near.clear()
        issues.append(Issue((key,), "software_budget_only"))
    semantic = data.get("semantic")
    if measured_overload or semantic == "FAIL":
        issues.check(prediction.status != "PASS", (key,), "infeasible_accepted", status="FAIL")
    issues.check(semantic != "FAIL", (key,), "semantic", status="FAIL")
    complete = (not measured_overload and observed.peaks.keys() == prediction.capacity.keys()
                and semantic == "PASS" and observed.step_ms is not None)
    return issues, near if complete else set(), over, complete and not stress


class GroupReport(FrozenRecord):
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
    issues = Issues(estimate.issues)
    near, over = defaultdict(list), defaultdict(list)
    observed, speed = {}, {}
    resolved, false_rejection = set(), []
    intervals = covered = 0
    keys = tuple(k for k in selected if domain.study["candidates"][k].get("group") == group)
    stress = domain.roles["stress"]
    for key, _, measurement in _pairs(domain.study, keys, observations, issues, stress):
        observed[key] = measurement
        prediction = domain.predictions[key]
        failures, critical, exceeded, eligible = _coverage(
            key, measurement, prediction, estimate.classes, observations[key], key in stress)
        issues.extend(failures)
        if not measurement.issues and not any(i.status == "PENDING" for i in failures):
            resolved.add(key)
        for table, resources in ((near, critical), (over, exceeded)):
            for resource in resources:
                table[resource].append(key)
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
        covered_limits = ident in near, ident in over
        issues.check(all(covered_limits), (group, ident), "capacity_coverage", (True, True), covered_limits)
    issues.check(len(speed) >= 20, (group,), "speed_count", 20, len(speed))
    metrics = {}
    if speed and all(p is not None for p,t in speed.values()):
        metrics = speed_metrics(speed.values())
        if len(speed)>=20 and (metrics["median"]>Fraction(1,20) or metrics["p95"]>Fraction(1,10)):
            issues.append(Issue((group,), "speed_error", (Fraction(1,20),Fraction(1,10)),
                                (metrics["median"],metrics["p95"]), "FAIL"))
    unresolved = [k for k in keys if k not in resolved]
    coverage = dict(total=len(keys), paired=len(observed), unresolved=unresolved, false_rejection=false_rejection,
                    speed=len(speed), intervals=intervals, covered=covered,
                    interval_fraction=Fraction(covered, intervals) if intervals else None,
                    fraction=Fraction(len(resolved), len(keys)) if keys else None)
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
        for name in ("all",) if families[a] == families[b] else ("all", "cross"):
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
        _, n = min((speed[k][1], i) for i, k in enumerate(order[:3], 1))
        costs.update(screen_count=n, screen_hours=sum(ratio(rows[k]["card_hours"]) for k in order[:n]))
    return costs


class Report(FrozenRecord):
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
    issues = Issues(domain.issues)
    candidates = study["candidates"]
    keys = (*domain.roles["speeds"], *domain.roles["stress"])
    blind = _canonical(study,keys,blind,issues)
    issues.extend(_launches(domain.errors, blind))
    requested = set(domain.roles["speeds"] if subset is None else subset)
    issues.check(requested and requested.issubset(domain.roles["speeds"]), ("subset",), "unverified_domain")
    selected = tuple(k for k in keys if k in requested or k in domain.roles["stress"])
    ranking = tuple(k for k in domain.ranking if k in requested)
    groups = {key:_group(domain,key,blind,selected) for key in study["groups"]}
    issues.extend(issue for group in groups.values() for issue in group.issues)
    speed = {key:pair for group in groups.values() for key, pair in group.speed.items()}
    families = {key: _parallel(candidates[key]["choices"]) for key in speed}
    table = directions(speed,families)
    multiple = len({_parallel(g["parallel"]) for g in study["groups"].values()})>1
    issues.extend(direction_issues(table,multiple))
    winner = shortlist = None
    measured = tuple(k for k in ranking[:3] if k in speed)
    issues.check(len(measured) >= 3, ("top",), "unmeasured", ranking[:3], measured)
    if speed and ranking and ranking[0] in speed:
        best = min(t for _,t in speed.values())
        observed_loss = speed[ranking[0]][1]/best
        threshold = Fraction(21, 20)
        issues.check(observed_loss <= threshold, (ranking[0],), "winner", threshold, observed_loss, "FAIL")
        # A witnessed violation remains conclusive even if a different row is missing.
        # Withhold reported losses until the entire selected set has matched records.
        if not any(i.status=="PENDING" for i in issues):
            winner = observed_loss
            if len(measured) == 3:
                shortlist = min(speed[k][1] for k in measured)/best
    status = verdict(issues)
    costs = _cost(study, blind, speed, ranking, status=="PASS")
    return Report(study.get("source"), status, study["scope"], groups, ranking, table,
                  winner, shortlist, costs, issues, domain.fingerprint, selected)
