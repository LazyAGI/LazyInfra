"""JSON presentation and post-prediction checks for one frozen result."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from fractions import Fraction

from .common.contracts import Failure
from .evaluation.exposure import _critical
from .planning.columns import native
from .planning.projection import RowMap
from .planning.schedule import topology
from .simulation.native_records import _read, is_native
from .simulation.result_pages import PAGE
from .validation.evidence import _local_audit, read_records


def _precision_rows(base):
    instructions = base.instructions
    if isinstance(instructions, RowMap):
        for start in range(0, len(base.order), PAGE):
            yield from native.report_precision(base.columns.handle, start)
        return
    for ident in base.order:
        item = instructions[ident]
        entries = item.attrs.get("precision_transfers", ())
        if "precision" in item.attrs:
            entries = (item.attrs["precision"],)
        for entry in entries:
            yield ident, item.wave, entry


def candidate_row(plan, ev):
    row = dict(summary=ev.summary, base=plan.base.fingerprint, plan=ev.plan,
                     schedule=plan.schedule.fingerprint, status=ev.status, step_ns=ev.step_ns,
                     metrics=ev.metrics, work=ev.work, reasons=ev.reasons,
                     records=[dict(sequence=r.sequence,elapsed_ns=r.time_ns,endpoints_ns=r.endpoints,
                                   digest=r.fingerprint,status=r.status) for r in ev.records],
                     capacity=[dict(resource=k,peak_B=c.peak,budget_B=c.budget,
                                    correction_B=c.correction,corrected_B=c.corrected,
                                    status=c.status,reason=c.reason) for k,c in ev.capacity.items()])
    audits = [dict(entry, rank=ident.rank, wave=wave, operation=ident.operation,
                   purpose=ident.purpose, call=ident.call) for ident, wave, entry in _precision_rows(plan.base)]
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


class _Usage:
    """Aggregate the same services that the evidence audit prices."""
    def __init__(self, window, capacities):
        self.window = window
        self.capacities = capacities
        self.resources = Counter()
        self.stages = defaultdict(Counter)
        self.serial = Counter()
        self.services = {}

    def stage(self, spec):
        for key, amount in spec["totals"].items():
            self.resources[key] += amount / self.capacities[key]

    def service(self, instance, profile):
        window = self.window
        if not window.first_cycle <= instance.cycle < window.first_cycle + window.cycles:
            return
        ident = instance.instruction
        key, basis = profile.key, profile.basis
        self.serial[ident] += profile.lower / window.cycles
        self.stages[ident.rank][ident.stage, key["kind"]] += profile.body / window.cycles
        if basis.id not in self.services:
            self.services[basis.id] = dict(source=profile.source, duration_ns=profile.body,
                                           lower_ns=profile.lower, key=key, quantities=basis.totals)


def _path(record, window):
    chain = _critical(record, window.start_ns, window.end_ns)[1]
    path = tuple(reversed(chain.values()))
    for start in range(0, len(path), PAGE):
        rows = path[start:start+PAGE]
        if is_native(record):
            starts = _read(native.report_starts, record.changes.handle, [row.ordinal for row in rows])
        else:
            starts = (row.detail["start_ns"] for row in rows)
        for row, time in zip(rows, starts, strict=True):
            yield dict(instruction=row.instance.instruction, wave=row.instance.microbatch,
                       start_ms=Fraction(time, 10**6), end_ms=Fraction(row.time_ns, 10**6))


def _physical(result, usage):
    prepared, plan, ev = result.prepared, result.plan, result.evaluation
    meta = prepared.graph.metadata
    nic_mode = "shared node NIC" if prepared.task["hardware"].get("shared_node_nic") else "per-GPU share of node NIC"
    ranks = ev.reference.devices
    physical, effective = meta["global_tokens"], meta["effective_tokens"]
    devices = {k[0]: c for k, c in ev.capacity.items() if k[1:] == ("device",)}
    report = dict(config=dict(training=plan.base.training, hardware=prepared.task["hardware"],
                              model=prepared.task["policy"]), packing=prepared.workload.sparse["packing"],
                  model_flops=meta["effective_flops"], physical_positions=physical, effective_tokens=effective,
                  replica_factor=ranks // len(plan.ranks),
                  peak_memory_bytes=max((c.peak for c in devices.values()), default=None)
                  if all(c.peak is not None for c in devices.values()) else None,
                  step_ms=None, hypothetical_step_ms=None, tokens_per_second_per_gpu=None,
                  effective_tokens_per_second_per_gpu=None, lower_bound_ms=None, critical_path=[],
                  assumptions=("symmetric stage replicas", nic_mode,
                               "logical HBM traffic", "ideal allocator"), precision_audit=list(_precision(meta)))
    if usage is None:
        return report
    record, = ev.records
    window = usage.window
    services, stages, serial = usage.services, usage.stages, usage.serial
    resources = usage.resources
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
                  critical_path=list(_path(record, window)))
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
    if plan.schema == "RepeatedPlan.v1":
        from .evaluation.repeated import report
        return report(result)
    key = ev.plan
    runtime = prepared.snapshot.conditions.get("runtime", {})
    measured = "global_tokens" in prepared.graph.metadata
    usage = None
    if measured and ev.records and not ev.records[0].failure:
        window = ev.windows.get(ev.records[0].sequence)
        if window and not isinstance(window, Failure):
            usage = _Usage(window, prepared.machine.capacities)
    local = _local_audit(prepared.performance, {key: (plan, ev)}, runtime.get("loads"), usage)
    keys = prepared.keys
    scope = dict(task=keys.comparison, hardware=prepared.machine.version,
                 implementation=prepared.catalog.version, calibration=prepared.performance.version)
    qualification = read_records(records, scope, local)
    physical = _physical(result, usage) if measured else {}
    work = dict(prepared.work)
    if physical:
        work.update(local_tokens_first_wave=work["tokens"], tokens=physical["physical_positions"])
    return dict(schema=result.schema, status=result.status, source=ev.source, keys=keys,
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
        result = {str(k): readable(v) for k, v in value.items()}
        if len(result) != len(value):
            raise ValueError("duplicate report key after conversion to text")
        return result
    if isinstance(value,(list,tuple)):
        return [readable(v) for v in value]
    if isinstance(value,Fraction):
        return int(value) if value.denominator==1 else str(value)
    return value
