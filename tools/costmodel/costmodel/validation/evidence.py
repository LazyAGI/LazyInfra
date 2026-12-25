"""Bind validation records to simulator traces and the search prediction identity."""
from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
import json
from pathlib import Path

from ..common.contracts import Record, digest, freeze
from ..common.units import NS_PER_MS
from ..search.invalidation import reuse_keys
from .qualification import QUERIES, evaluate, scope_issues, seal
from .validation import Issue, verdict


MISSING_EVIDENCE = {
    "Q1": "versioned local measurements and independent validation",
    "Q2": "five-update reference fragments, aligned loads and independent launches",
    "Q3": "registered error pairs and blind speed and resource evidence per group",
    "Q4": "sealed complete candidate domain and independent joint measurements",
    "Q5": "measured coverage for this task, platform, implementation and version",
}


def _overlap(record, plan, sequence, model, loads):
    """Reconstruct the measured combination for each common arbitration interval."""
    intervals = defaultdict(dict)
    service = defaultdict(list)
    active = {}
    templates = plan.base.instructions
    for change in record.changes:
        eid = change.instance
        if change.kind == "service":
            service[eid].append(change.detail["profile"])
        elif change.kind == "phase" and change.detail["name"] == "body" and service[eid]:
            active[eid] = service[eid].pop(0)
        elif change.kind == "interval" and change.detail["phase"] == "body" and eid in active:
            part = change.detail["part"]
            options = templates[eid.instruction].attrs.get("runtime", {})
            override = sequence.updates[eid.attempt].get("bindings", {}).get(eid.instruction, {})
            domain = override.get("domain", options.get("domain"))
            if domain is not None:
                intervals[part.start_ns, part.end_ns, domain][eid] = active[eid]
    for (_, _, domain), entries in intervals.items():
        if len(entries)<2:
            continue
        profiles = tuple(entries.values())
        priorities = tuple(plan.ranks[e.instruction.rank].launches[e.instruction].priority for e in entries)
        channels = tuple(p.key.get("channels", 1) for p in profiles)
        identity = (domain, tuple(p.key for p in profiles), priorities, channels, loads.get(domain))
        if domain in loads:
            result = model.concurrent(profiles, domain, priorities, channels, loads[domain])
            yield identity, result.id, result.failure.reason if result.failure else None
        else:
            yield identity, None, "missing_load"


@dataclass(frozen=True)
class LocalAudit(Record):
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
    shapes, bindings, messages, combinations = {}, {}, {}, {}
    disabled = dict(model.disabled)
    gaps = defaultdict(dict)
    source = model.source
    for key, (plan, evaluation) in branches.items():
        if evaluation.plan != plan.fingerprint:
            raise ValueError("foreign trace")
        if evaluation.source != "measured" or plan.source != "measured":
            source = "synthetic"
        specs, tokens, prices = {}, {}, {}
        def register(stage):
            key = stage["key"]
            if id(key) not in tokens:
                token = digest(key)
                tokens[id(key)] = token
                specs[token] = stage
                shapes[token] = key

        for template in plan.base.instructions.values():
            for stage in template.stages:
                register(stage)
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
            for change in record.select("bind"):
                for stage in change.detail["instruction"].stages:
                    register(stage)
            for change in record.select("service"):
                has_services = True
                profile = change.detail["profile"]
                state = change.detail["state"]
                identity = tokens.get(id(profile.key)) or digest(profile.key)
                if "totals" in specs.get(identity, {}):
                    if identity not in prices:
                        prices[identity] = model.lookup(specs[identity], state)
                    current = prices[identity]
                else:
                    stage = dict(key=profile.key, discrete=profile.discrete, workspace=profile.workspace)
                    current = model.lookup(stage, state)
                disabled.update(current.disabled or {})
                if current.failure or profile.basis != current.basis or profile.version != model.version:
                    gaps[key][identity] = current.failure or "stale_service"
                else:
                    bindings[identity] = (current.key, current.basis.id)
            for group, ident, failure in _overlap(record,plan,sequences[record.sequence],model,loads or {}):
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
    plan = result.plans[key]
    ev = result.evaluations[key]
    if (result.keys != prepared.keys or ev.plan != plan.fingerprint
            or ev.reference.version != prepared.keys.prediction):
        raise ValueError("foreign prediction")
    return freeze(dict(source=ev.source, plan=ev.plan, version=ev.reference.version,
                       evidence=tuple(r.fingerprint for r in ev.records),
                       reuse=reuse_keys(prepared,plan), choices=key, order=result.outcomes[key].order,
                       training=plan.base.training, schedule=plan.schedule,
                       complete=ev.status!="INCOMPLETE" and all(not r.failure for r in ev.records),
                       step_ms=None if ev.step_ns is None else Fraction(ev.step_ns, NS_PER_MS),
                       peaks={k:v.peak for k,v in ev.capacity.items()},
                       budgets={k:v.budget for k,v in ev.capacity.items()}))


def bind_prediction(prepared, result, key, registration, resource_ids):
    """Fill one registered study row from a search result without sharing a speculative correction.

    The caller provides the public decision columns and resource names. The
    plan identity links them to the chosen schedule across retries and revisions.
    """
    data = prediction(prepared,result,key)
    if registration.get("actual") != key:
        raise ValueError("actual decision key mismatch")
    if set(resource_ids.values()) != data["budgets"].keys() or len(resource_ids) != len(data["budgets"]):
        raise ValueError("physical resource mismatch")
    peaks = {rid:data["peaks"][physical] for rid,physical in resource_ids.items()}
    budget = {rid:data["budgets"][physical] for rid,physical in resource_ids.items()}
    return freeze(dict(registration, version=data["version"], plan=data["plan"], evidence=data["evidence"],
                       prediction=data["reuse"].prediction, peaks=peaks, budgets=budget,
                       complete=data["complete"], step_ms=data["step_ms"], source=data["source"]))


@dataclass(frozen=True)
class Qualification(Record):
    states: object
    scope: object
    issues: tuple
    seal: object = None
    report: object = None

    @property
    def status(self):
        if "FAIL" in self.states.values():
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
        return json.load(f, parse_float=str)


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
    version = prepared.keys.prediction
    valid = (qualification.status == "PASS" and qualification.seal == domain.fingerprint
             and qualification.report is not None and qualification.report.source == "measured"
             and study.get("source") == prepared.snapshot.source == plan.source == "measured"
             and candidate["source"]=="measured" and candidate["version"]==version
             and candidate["plan"]==plan.fingerprint and key in domain.ranking
             and scope.get("task")==prepared.keys.comparison and scope.get("calibration")==prepared.performance.version
             and not scope_issues(study["scope"], scope))
    if not valid:
        raise ValueError("unqualified prediction")
    estimate = domain.estimates[candidate["group"]]
    if set(resource_ids) != estimate.corrections.keys() or len(set(resource_ids.values())) != len(resource_ids):
        raise ValueError("incomplete resource mapping")
    coverage = dict(version=version, corrections={resource_ids[r]:n for r,n in estimate.corrections.items()})
    acceptance = dict(qualification.states, version=version, plan=plan.fingerprint,
                      scope=scope, source="measured", seal=qualification.seal,
                      interval_ns=tuple(ms*NS_PER_MS for ms in domain.predictions[key].interval))
    settings = dict(prepared.snapshot.conditions, coverage=coverage, acceptance=acceptance)
    return replace(prepared, snapshot=replace(prepared.snapshot,conditions=settings))
