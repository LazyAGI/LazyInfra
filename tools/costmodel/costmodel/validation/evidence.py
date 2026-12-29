"""Bind validation records to simulator traces and the search prediction identity."""
from collections import defaultdict, deque
from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path

from ..common.contracts import FrozenRecord, check, digest, freeze, sort_key, unique_object
from ..common.units import NS_PER_MS
from ..evaluation.evaluation import _has_register
from ..planning.columns import holding, native
from ..planning.projection import GeneratedKeys, RowMap
from ..search.invalidation import reuse_keys
from ..simulation.native_records import _read as read_result, is_native
from ..simulation.result_pages import PAGE
from ..simulation.runtime_binding import lookup_service
from .qualification import QUERIES, evaluate, scope_issues, seal
from .validation import Issue, verdict


MISSING_EVIDENCE = {
    "Q1": "versioned local measurements and independent validation",
    "Q2": "five-update reference fragments, aligned loads and independent launches",
    "Q3": "registered error pairs and blind speed and resource evidence per group",
    "Q4": "sealed complete candidate domain and independent joint measurements",
    "Q5": "measured coverage for this task, platform, implementation and version",
}


def _stages(base, records):
    if base.packed and _has_register(records):
        packed = base.packed
        # Only the final spec per canonical shape survives registration.
        # Repeated rows in one profile carry exactly the same stages.
        with holding("report.profiles", 2048 * len(packed.profiles)):
            publish = [p["role"] == "publish" for p in packed.profiles]
            rows = native.report_last_rows(base.columns.handle, publish)
            for i in sorted(rows, key=lambda row: sort_key(packed.key(row))):
                yield packed.profiles[base.columns.profile[i]]["stages"]
    elif isinstance(base.instructions, RowMap):
        rows = base.instructions.keys_view.rows
        for start in range(0, len(rows), PAGE):
            yield from native.report_stages(base.columns.handle, rows[start:start+PAGE])
    else:
        for item in base.instructions.values():
            yield item.stages


def _bindings(record):
    if not is_native(record):
        for change in record.select("bind"):
            yield change.detail["instruction"].stages
    elif record.changes.facts["counts"].get("bind"):
        handle = record.changes.handle
        for page in range(handle.pages):
            yield from read_result(native.report_bindings, handle, page)


def _events(record, domains):
    if is_native(record):
        handle = record.changes.handle
        for page in range(handle.pages):
            yield from read_result(native.report_services, handle, page, domains)
        return
    for change in record.changes:
        if change.kind == "service":
            yield change.instance, change.detail["profile"], change.detail["state"]
        elif change.kind == "phase" and change.detail["name"] == "body":
            yield change.instance, None, None
        elif change.kind == "interval" and change.detail["phase"] == "body":
            part = change.detail["part"]
            yield change.instance, None, (part.start_ns, part.end_ns)


def _services(record, base, sequence, intervals):
    """Associate body progress with service profiles in journal order, including across pages."""
    sealed = isinstance(base.instructions, RowMap)
    packed_keys = GeneratedKeys(base.packed) if base.packed else None
    # Packed prototypes carry traits only. Domains can still be bound per attempt.
    domains = any("domain" in patch for update in sequence.updates
                  for patch in update.get("bindings", {}).values())
    if packed_keys is None:
        domains = domains or not sealed or native.report_domains(base.columns.handle)
    pending, active = defaultdict(deque), {}
    for eid, profile, data in _events(record, domains):
        if profile is not None:
            if domains:
                pending[eid].append(profile)
            yield eid, profile, data
        elif data is None:
            if pending[eid]:
                active[eid] = pending[eid].popleft()
        elif eid in active:
            key = eid.instruction
            if packed_keys is not None:
                _ = packed_keys[key]  # Reject a foreign name even when the call ordinal matches.
                options = {}
            elif sealed:
                options = base.columns.handle.attribute(base.columns.index[key], "runtime") or {}
            else:
                options = base.instructions[key].attrs.get("runtime", {})
            override = sequence.updates[eid.attempt].get("bindings", {}).get(key, {})
            domain = override.get("domain", options.get("domain"))
            if domain is not None:
                intervals[*data, domain][eid] = active[eid]


def _overlap(intervals, plan, model, loads):
    for (_, _, domain), entries in intervals.items():
        if len(entries)<2:
            continue
        profiles = tuple(entries.values())
        keys = (e.instruction for e in entries)
        priorities = tuple(plan.ranks[k.rank].launches[k.call if plan.base.packed else k].priority
                           for k in keys)
        channels = tuple(p.key.get("channels", 1) for p in profiles)
        identity = (domain, tuple(p.key for p in profiles), priorities, channels, loads.get(domain))
        if domain in loads:
            result = model.concurrent(profiles, domain, priorities, channels, loads[domain])
            yield identity, result.id, result.failure.reason if result.failure else None
        else:
            yield identity, None, "missing_load"


class LocalAudit(FrozenRecord):
    source: str
    version: str
    shapes: object
    bindings: object
    messages: object
    combinations: object
    dependencies: object
    disabled: object
    gaps: object

    @property
    def status(self):
        return "PENDING" if self.gaps or not self.bindings else "PASS"


def local_audit(model, branches, *, loads=None):
    """Caller supplies still-competitive branches, each (executable, evaluation)."""
    return _local_audit(model, branches, loads)


def _local_audit(model, branches, loads, report=None):
    shapes, bindings, messages, combinations = {}, {}, {}, {}
    disabled = dict(model.disabled)
    gaps = defaultdict(dict)
    source = model.source
    for key, (plan, evaluation) in branches.items():
        check(evaluation.plan == plan.fingerprint, "foreign trace")
        if evaluation.source != "measured" or plan.source != "measured":
            source = "synthetic"
        specs = {}
        def register(groups, static=False):
            for group in groups:
                for stage in group:
                    if static and report is not None:
                        report.stage(stage)
                    shape = stage["key"]
                    # A page owns temporary shapes. Reused Python addresses have
                    # no identity across pages, only the canonical key is stable.
                    token = digest(shape)
                    specs[token], shapes[token] = stage, shape

        register(_stages(plan.base, evaluation.records), static=plan.base.packed is None)
        for message in plan.messages.values():
            shape = (message.key.kind, message.payload, message.wire, message.path)
            messages[digest(shape)] = shape
        sequences = {seq.index:seq for seq in evaluation.reference.sequences}
        if not evaluation.records:
            gaps[key]["trace"] = "missing_record"
        has_services = False
        for record in evaluation.records:
            if record.failure:
                gaps[key][record.failure.location] = record.failure
            register(_bindings(record))
            prices = {}
            intervals = defaultdict(dict)
            for eid, profile, state in _services(record, plan.base, sequences[record.sequence], intervals):
                has_services = True
                if report is not None:
                    report.service(eid, profile)
                identity = digest(profile.key)
                stage = specs.get(identity, {})
                if "totals" not in stage:
                    stage = dict(key=profile.key, discrete=profile.discrete, workspace=profile.workspace)
                current = lookup_service(model, prices, stage, state)
                disabled.update(current.disabled or {})
                if current.failure or profile.basis != current.basis or profile.version != model.version:
                    gaps[key][identity] = current.failure or "stale_service"
                else:
                    bindings[identity] = (current.key, current.basis.id)
            for group, ident, failure in _overlap(intervals,plan,model,loads or {}):
                token = digest(group)
                combinations[token] = (group,ident)
                if failure:
                    gaps[key][token] = failure
        if not has_services:
            gaps[key]["services"] = "no_local_evidence"
    return LocalAudit(source, model.version, shapes, bindings, messages, combinations,
                      model.dependencies, disabled, gaps)


def prediction(prepared, result, key):
    """Convert one sealed configuration. Resource IDs remain physical tuples."""
    check(result.outcomes[key].status != "INCOMPLETE", "incomplete prediction")
    plan = result.plans[key]
    ev = result.evaluations[key]
    keys = prepared.keys
    check(result.keys == keys and ev.plan == plan.fingerprint
          and ev.reference.version == keys.prediction, "foreign prediction")
    return freeze(dict(source=ev.source, plan=ev.plan, version=ev.reference.version,
                       evidence=tuple(r.fingerprint for r in ev.records),
                       reuse=reuse_keys(prepared,plan), choices=key, order=result.outcomes[key].order,
                       training=plan.base.training, schedule=plan.schedule,
                       complete=bool(ev.records) and ev.status!="INCOMPLETE" and all(not r.failure for r in ev.records),
                       step_ms=None if ev.step_ns is None else Fraction(ev.step_ns, NS_PER_MS),
                       peaks={k:v.peak for k,v in ev.capacity.items()},
                       budgets={k:v.budget for k,v in ev.capacity.items()}))


def bind_prediction(prepared, result, key, registration, resource_ids):
    """Fill one registered study row from a search result without sharing a speculative correction.

    The caller provides the public decision columns and resource names. The
    plan identity links them to the chosen schedule across retries and revisions.
    """
    data = prediction(prepared,result,key)
    check(registration.get("actual") == key, "actual decision key mismatch")
    check(set(resource_ids.values()) == data["budgets"].keys() and len(resource_ids) == len(data["budgets"]),
          "physical resource mismatch")
    peaks = {rid:data["peaks"][physical] for rid,physical in resource_ids.items()}
    budget = {rid:data["budgets"][physical] for rid,physical in resource_ids.items()}
    return freeze(dict(registration, version=data["version"], plan=data["plan"], evidence=data["evidence"],
                       prediction=data["reuse"].prediction, peaks=peaks, budgets=budget,
                       complete=data["complete"], step_ms=data["step_ms"], source=data["source"]))


class Qualification(FrozenRecord):
    states: object
    scope: object
    issues: tuple
    seal: object = None
    report: object = None

    @property
    def status(self):
        if "FAIL" in self.states.values() or verdict(self.issues) == "FAIL":
            return "FAIL"
        return "PASS" if all(self.states.get(q)=="PASS" for q in QUERIES) and not self.issues else "PENDING"

    @property
    def missing(self):
        return freeze({q:why for q,why in MISSING_EVIDENCE.items() if self.states.get(q)=="NOT_RUN"})

    def refresh(self, scope, store=None, *, revoked=()):
        expired = scope_issues(self.scope,scope)
        if self.seal is not None and self.seal in revoked:
            expired += (Issue(("seal",),"revoked"),)
        if not expired:
            return self
        if store is not None:
            store.revoke(reason=("qualification", expired))
        return Qualification(dict(self.states,Q5="PENDING"), scope, (*self.issues,*expired))


def _read(directory, name):
    with (directory / (name + ".json")).open(encoding="utf-8") as f:
        return json.load(f, parse_float=str, object_pairs_hook=unique_object)


def read_records(directory, scope, local=None):
    """Explicit local directory only. Never consume an asserted PASS flag as evidence."""
    states = dict.fromkeys(QUERIES, "NOT_RUN")
    if directory is None:
        return Qualification(states, scope, (Issue(("records",), "no_records"),))
    root = Path(directory)
    try:
        study = _read(root, "study")
        if study.get("source") != "measured":
            return Qualification(states, scope, (Issue(("records",), "synthetic_only"),))
        if local is not None and local.source=="measured":
            states["Q1"] = local.status if local.version == scope.get("calibration") else "PENDING"
        differences = scope_issues(study["scope"], scope)
        states["Q5"] = verdict(differences)
        if differences:
            return Qualification(states, scope, differences)
        domain = seal(study, _read(root, "errors"))
        states["Q2"] = verdict(domain.issues)
        # A pre-existing digest binds the registered blind file to its predictions.
        blind = _read(root, "blind")
        if blind.get("seal") != domain.fingerprint:
            return Qualification(states,scope,(Issue(("blind",),"unsealed"),))
        report = evaluate(domain, blind["records"])
        states["Q3"] = verdict([issue for group in report.groups.values() for issue in group.issues])
        states["Q4"] = report.status
        missing = () if states["Q1"] == "PASS" else (Issue(("local",), "missing_local"),)
        return Qualification(states, scope, (*report.issues,*missing), domain.fingerprint, report)
    except FileNotFoundError as exc:
        return Qualification(states, scope, (Issue(("records",), "no_records", actual=exc.filename),))
    except (OSError, KeyError, IndexError, TypeError, ValueError, ArithmeticError, AttributeError) as exc:
        return Qualification(states, scope, (Issue(("records",), "invalid_records", actual=str(exc)),))


def attach(prepared, domain, qualification, key, plan, resource_ids):
    """Apply an independently accepted domain to one exact, measured plan only."""
    study = domain.study
    candidate = study["candidates"][key]
    scope = qualification.scope
    keys = prepared.keys
    version = keys.prediction
    report = qualification.report
    valid = (qualification.status == "PASS" and qualification.seal == domain.fingerprint
             and report is not None and report.source == "measured" and report.status == "PASS"
             and report.seal == qualification.seal and key in report.ranking
             and study.get("source") == prepared.snapshot.source == plan.source == "measured"
             and candidate["source"]=="measured" and candidate["version"]==version
             and candidate["plan"]==plan.fingerprint and key in domain.ranking
             and scope.get("task")==keys.comparison and scope.get("calibration")==prepared.performance.version
             and scope.get("hardware") == prepared.machine.version
             and scope.get("implementation") == prepared.catalog.version
             and not scope_issues(study["scope"], scope))
    check(valid, "unqualified prediction")
    estimate = domain.estimates[candidate["group"]]
    check(set(resource_ids) == estimate.corrections.keys() and len(set(resource_ids.values())) == len(resource_ids),
          "incomplete resource mapping")
    coverage = dict(version=version, corrections={resource_ids[r]:n for r,n in estimate.corrections.items()})
    acceptance = dict(qualification.states, version=version, plan=plan.fingerprint,
                      scope=scope, source="measured", seal=qualification.seal,
                      interval_ns=tuple(ms*NS_PER_MS for ms in domain.predictions[key].interval))
    settings = dict(prepared.snapshot.conditions, coverage=coverage, acceptance=acceptance)
    return replace(prepared, snapshot=replace(prepared.snapshot,conditions=settings))
