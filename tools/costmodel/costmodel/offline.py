"""Offline application entry. Public Python API: CostModel and analyze()."""
import argparse
from collections.abc import Mapping
from dataclasses import is_dataclass, dataclass
from fractions import Fraction
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from costmodel.common.contracts import Failure, Record, digest, dumps, loads
from costmodel.search.search import CostModel
from costmodel.validation.evidence import local_audit, prediction, read_records


@dataclass(frozen=True)
class Analysis(Record):
    prepared: object
    search: object
    local: object
    qualification: object
    predictions: object
    replays: object
    schema: str = "D12.v1"


def analyze(raw, records=None, *, without_services=False):
    """Prepare once, search, then compile/replay the returned schedules independently."""
    model = CostModel()
    task = dict(raw["task"])
    conditions = dict(task.get("conditions", {}))
    # The CLI accepts raw measurements separately from the task description.
    for key in ("acceptance","coverage"):
        conditions.pop(key,None)
    catalogs = dict(raw["catalogs"])
    if without_services:
        catalogs.pop("performance",None)
        conditions.pop("calibration",None)
    prepared = model.prepare(dict(task,conditions=conditions),raw["hardware"],catalogs)
    if isinstance(prepared,Failure):
        return prepared
    constraints = raw.get("constraints", {"training":raw.get("training", {})})
    result = model.optimize(prepared,constraints,raw.get("budget", {"candidates":1}))
    if isinstance(result,Failure):
        return result
    pairs, replays, forecasts = {}, {}, {}
    for key, ev in result.evaluations.items():
        plan = result.plans[key]
        base = model.compile(prepared,plan.base.training)
        repeated = model.replay(prepared,base,plan.schedule)
        if repeated.summary != ev.summary:
            return Failure("REJECTED","digest_mismatch",key,ev.work,
                           required=ev.summary,actual=repeated.summary)
        replays[key] = repeated.summary
        forecasts[key] = prediction(prepared,result,key)
        pairs[key] = (plan,ev)
    runtime = prepared.snapshot.conditions.get("runtime", {})
    local = local_audit(prepared.performance,pairs,loads=runtime.get("loads"))
    scope = dict(raw.get("scope", {}), task=prepared.keys.comparison,hardware=prepared.machine.version,
                 implementation=prepared.catalog.version,calibration=prepared.performance.version)
    qualification = read_records(records,scope,local)
    return Analysis(prepared,result,local,qualification,forecasts,replays)


def summary(analysis):
    if isinstance(analysis,Failure):
        return dict(status=analysis.status,error=analysis)
    result = analysis.search
    rows = {}
    for key, ev in result.evaluations.items():
        plan = result.plans[key]
        rows[key] = dict(summary=ev.summary, base=plan.base.fingerprint, plan=ev.plan,
                         schedule=plan.schedule.fingerprint, status=ev.status, step_ns=ev.step_ns,
                         metrics=ev.metrics, work=ev.work, reasons=ev.reasons,
                         records=[dict(sequence=r.sequence,elapsed_ns=r.time_ns,endpoints_ns=r.endpoints,
                                       digest=r.fingerprint,status=r.status) for r in ev.records],
                         capacity=[dict(resource=k,peak_B=c.peak,budget_B=c.budget,
                                        correction_B=c.correction,corrected_B=c.corrected,
                                        status=c.status,reason=c.reason) for k,c in ev.capacity.items()])
        audits = []
        instructions = plan.base.instructions
        for ident in plan.base.order:
            item = instructions[ident]
            entries = item.attrs.get("precision_transfers", ())
            if "precision" in item.attrs:
                entries = (item.attrs["precision"],)
            audits.extend(dict(entry, rank=ident.rank, wave=item.wave, operation=ident.operation,
                               purpose=ident.purpose, call=ident.call) for entry in entries)
        if audits:
            rows[key]["precision_audit"] = audits
    assessment = result.assessment
    return dict(schema=analysis.schema, status=result.status,source=result.source,keys=result.keys,
                graph=digest(analysis.prepared.graph), work=result.work, coverage=result.coverage,
                stopped=result.stopped, physical_lower_ns=assessment.theoretical_ns,
                upper_tokens_per_device_s=assessment.tgs_ceiling, unresolved_lower_ns=assessment.lowest_ns,
                improvement=assessment.improvement, formal_ranking=[r.outcome.key for r in result.ranking],
                speed_pruned=len(result.pruned),qualification=analysis.qualification.status,
                Q=analysis.qualification.states, missing=analysis.qualification.missing,
                gaps=analysis.qualification.issues,
                scope=analysis.qualification.scope, service_shapes=len(analysis.local.shapes),
                local_gaps=analysis.local.gaps, evaluations=rows, replay_checks=analysis.replays,
                static_outcomes={k:o.evidence for k,o in result.outcomes.items() if k not in rows})


def readable(value):
    if is_dataclass(value):
        return readable(vars(value))
    if isinstance(value, Mapping):
        return {str(k):readable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [readable(v) for v in value]
    if isinstance(value,Fraction):
        return int(value) if value.denominator==1 else str(value)
    return value


def main():
    parser = argparse.ArgumentParser(description="CPU offline cost model. Defaults to the synthetic F5 case.")
    parser.add_argument("--input", type=Path, default=ROOT / "examples" / "f5.json",
                        help="Task, hardware and catalogs in JSON (default: examples/f5.json)")
    parser.add_argument("--records", type=Path, help="Directory with study.json, errors.json and blind.json")
    parser.add_argument("--schedule", type=Path, help="Lock a complete schedule encoded with contracts.dumps")
    parser.add_argument("--without-services", action="store_true", help="Remove calibration before analysis")
    parser.add_argument("--export", type=Path, help="Write a new replay snapshot, refusing to overwrite files")
    args = parser.parse_args()
    try:
        raw = json.loads(args.input.read_text(encoding="utf-8"))
        if args.schedule:
            constraints = raw.setdefault("constraints", {"training": raw.get("training", {})})
            constraints["schedule"] = loads(args.schedule.read_text(encoding="utf-8"))
        result = analyze(raw, args.records, without_services=args.without_services)
        if args.export:
            data = vars(result) if isinstance(result, Analysis) else result
            saved = dumps(data)
            if loads(saved) != data:
                raise ValueError("snapshot round trip failed")
            with args.export.open("x", encoding="utf-8") as output:
                output.write(saved)
        print(json.dumps(readable(summary(result)), ensure_ascii=False, indent=2))
        return int(isinstance(result, Failure))
    except (TypeError, ValueError, LookupError, OSError, AttributeError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
