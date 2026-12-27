"""JSON presentation and post-prediction checks for one frozen result."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from fractions import Fraction

from .common.contracts import Failure
from .evaluation.exposure import critical_path
from .planning.schedule import topology
from .validation.evidence import local_audit, read_records


def candidate_row(plan, ev):
    row = dict(summary=ev.summary, base=plan.base.fingerprint, plan=ev.plan,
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
        row["precision_audit"] = audits
    return row


def _precision(meta):
    for index, shape in enumerate((meta, *(g.metadata for g in meta["variants"]))):
        waves = tuple(i for i, k in enumerate(meta["waves"]) if k == index)
        for node, cost in shape["precision"].items():
            target = shape["placement"].get(node)
            if not target:
                continue
            once = target["phase"] in ("optimizer", "setup", "sync")
            if once and index:
                continue
            rows = (cost.get("audit"), cost.get("recompute", {}).get("audit"),
                    *cost.get("messages", ()), *cost.get("matrices", ()))
            for row in rows:
                if row:
                    yield dict(row, node=node.index, layer=target["layer"], pp_rank=target["pp"],
                               microbatch_indices=() if once else waves)
        for packet in shape.get("pipeline", {}).values():
            yield dict(packet["audit"], layer="pipeline", microbatch_indices=waves)


def _physical(result):
    prepared, plan, ev = result.prepared, result.plan, result.evaluation
    meta = prepared.graph.metadata
    ranks = ev.reference.devices
    physical, effective = meta["global_tokens"], meta["effective_tokens"]
    devices = {k[0]: c for k, c in ev.capacity.items() if k[1:] == ("device",)}
    report = dict(config=dict(training=plan.base.training, hardware=prepared.task["hardware"],
                              model=prepared.task["policy"]), packing=prepared.workload.sparse["packing"],
                  model_flops=meta["effective_flops"], physical_positions=physical, effective_tokens=effective,
                  replica_factor=ranks // len(plan.ranks), peak_memory_bytes=max((c.peak or 0 for c in devices.values()),
                                                                               default=None),
                  step_ms=None, hypothetical_step_ms=None, tokens_per_second_per_gpu=None,
                  effective_tokens_per_second_per_gpu=None, lower_bound_ms=None, critical_path=[],
                  assumptions=("symmetric stage replicas", "per-GPU share of node NIC",
                               "logical HBM traffic", "ideal allocator"), precision_audit=list(_precision(meta)))
    if not ev.records or ev.records[0].failure:
        return report
    record, = ev.records
    window = ev.windows.get(record.sequence)
    if not window or isinstance(window, Failure):
        return report
    services, stages, serial = {}, defaultdict(Counter), Counter()
    resources = Counter()
    for item in plan.base.instructions.values():
        for spec in item.stages:
            for key, amount in spec["totals"].items():
                resources[key] += amount / prepared.machine.capacities[key]
    for event in record.select("service"):
        if not window.first_cycle <= event.instance.cycle < window.first_cycle + window.cycles:
            continue
        profile = event.detail["profile"]
        ident = event.instance.instruction
        key, basis = profile.key, profile.basis
        serial[ident] += profile.lower / window.cycles
        stages[ident.rank][ident.stage, key["kind"]] += profile.body / window.cycles
        if basis.id not in services:
            services[basis.id] = dict(source=profile.source, duration_ns=profile.body,
                                      lower_ns=profile.lower, key=key, quantities=basis.totals)
    costs = {}
    for command in topology(plan.predecessors):
        costs[command] = serial[command] + max((costs[k] for k in plan.predecessors[command]), default=0)
    resources["dependency"] = max(costs.values(), default=0)
    limiting = max(resources, key=resources.get)
    lower = resources[limiting]
    duration = Fraction(window.end_ns - window.start_ns, window.attempts)
    if lower > duration:
        raise ValueError("physical lower bound exceeds the drained window")
    report.update(services=services, measured_keys=[k for k, v in services.items() if v["source"] == "isolated"],
                  lower_bound_ms=lower / 10**6, limiting_resource=limiting, resource_lower_ns=resources,
                  hypothetical_step_ms=Fraction(duration, 10**6),
                  stages=[dict(rank=rank, service_ns=stages[rank], peak_memory_bytes=c.peak,
                               budget_bytes=c.budget, reason=c.reason, peak_event=c.snapshot)
                          for rank, c in devices.items()],
                  critical_path=[dict(instruction=c.instance.instruction, wave=c.instance.microbatch,
                                      start_ms=Fraction(c.detail["start_ns"], 10**6), end_ms=Fraction(c.time_ns, 10**6))
                                 for c in critical_path(record, window.start_ns, window.end_ns)])
    if lower:
        scale = Fraction(10**9, ranks) / lower
        report.update(upper_tokens_per_second_per_gpu=physical * scale,
                      upper_effective_tokens_per_second_per_gpu=effective * scale)
    if ev.metrics:
        report.update(step_ms=ev.step_ns / 10**6, tokens_per_second_per_gpu=physical * Fraction(10**9, ranks * duration),
                      effective_tokens_per_second_per_gpu=ev.metrics.tgs)
    return report


def summary(result, records=None):
    if isinstance(result, Failure):
        return dict(status=result.status, error=result)
    prepared, plan, ev = result.prepared, result.plan, result.evaluation
    key = ev.plan
    runtime = prepared.snapshot.conditions.get("runtime", {})
    local = local_audit(prepared.performance, {key: (plan, ev)}, loads=runtime.get("loads"))
    scope = dict(task=prepared.keys.comparison, hardware=prepared.machine.version,
                 implementation=prepared.catalog.version, calibration=prepared.performance.version)
    qualification = read_records(records, scope, local)
    physical = _physical(result) if "global_tokens" in prepared.graph.metadata else {}
    work = dict(prepared.work)
    if physical:
        work.update(local_tokens_first_wave=work["tokens"], tokens=physical["physical_positions"])
    return dict(schema=result.schema, status=result.status, source=ev.source, keys=prepared.keys,
                mode=prepared.performance.mode, formal=ev.formal, windows=ev.windows, **physical,
                structure=result.structure, graph=prepared.graph.fingerprint, work=work,
                service=prepared.performance.fingerprint, qualification=qualification.status,
                Q=qualification.states, missing=qualification.missing, gaps=qualification.issues,
                scope=scope, service_shapes=len(local.shapes), local_gaps=local.gaps,
                evaluations={key: candidate_row(plan, ev)})


def readable(value):
    if is_dataclass(value):
        # Live snapshots can compute fields on demand. Retain any extra
        # attributes previously exposed by the report after the declared fields.
        row = {field.name: getattr(value, field.name) for field in fields(value)}
        return readable(row | getattr(value, "__dict__", {}))
    if isinstance(value, Mapping):
        return {str(k):readable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [readable(v) for v in value]
    if isinstance(value,Fraction):
        return int(value) if value.denominator==1 else str(value)
    return value
