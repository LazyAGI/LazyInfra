"""Single-candidate, theoretical drain of a repeated static executable."""
from fractions import Fraction
from hashlib import sha256
from time import monotonic

from ..common.contracts import Failure, FrozenRecord, digest
from ..planning.repeated import batch_collections, compile_repeat
from ..simulation.repeated import execute, native_input
from .capacity import Capacity
from .evaluation import Evaluation
from .replay import CandidateRunner
from .steady import metrics


class RepeatedPlan(FrozenRecord):
    template: object
    operands: object
    fingerprint: str
    ranks: tuple
    schema: str = "RepeatedPlan.v1"

    @property
    def base(self):
        return self.template.base

    @property
    def schedule(self):
        return self.template.schedule


class DrainRecord(FrozenRecord):
    time_ns: int
    columns: object
    fingerprint: str
    failure: object = None
    sequence: int = 0


def supported(raw, schedule, without_services):
    training, hw = raw.get("training", {}), raw.get("hardware", {})
    if not training.get("expand_replicas") or training.get("pp", 1) != 1:
        return False
    # Only the fixed, locally addressed, homogeneous envelope has periodic
    # latencies, priorities, queues and link costs. Preserve arbitrary plans.
    if (schedule is not None or without_services or raw.get("window", "drain") != "drain"
            or raw.get("evidence", "theory") != "theory" or raw.get("microbenchmarks")
            or raw.get("budget") != {"candidates": 1}
            or {"mapping", "row_block", "schedule"} & training.keys()
            or {"device", "host_service", "host_queues"} & hw.keys()
            or raw.get("model", {}).get("engram_offload", "none") != "none"):
        return False
    cp = training.get("cp", 1)
    node = hw.get("gpus_per_node", 8)
    return (isinstance(cp, int) and cp > 0 and isinstance(node, int) and node > 0
            and (node % cp == 0 or (cp % node == 0 and raw.get("model", {}).get("halo_all_gather")))
            and all(q == cp for q in training.get("packed", {}).get("microbatch_cp", ())))


def drain(bundle, prepared, training, registry, started):
    from ..prediction import Prediction

    reference = CandidateRunner(prepared).reference
    failure = reference.check()
    if failure:
        return failure
    prepared_at = monotonic()
    template = compile_repeat(prepared, training, registry)
    if isinstance(template, Failure):
        return template
    compiled_at = monotonic()
    # The profile lists, member overrides and predecessor arrays also live
    # until native execution completes. Group collection by the bound rows.
    with batch_collections(len(template.base.columns.rank)):
        data = native_input(prepared, template, reference.devices)
    priced_at = monotonic()
    try:
        result = execute(data)
    except RuntimeError as exc:
        return Failure("INCOMPLETE", "execution", "repeated", actual=str(exc))
    simulated_at = monotonic()
    n = reference.devices
    key = digest(("RepeatedPlan.v1", template.fingerprint, prepared.keys.prediction, n))
    if "dispatch" in data:
        key = digest((key, data["dispatch"]))
    plan = RepeatedPlan(template, data, key, tuple(range(n)))
    fingerprint = sha256(key.encode())
    for name in ("times", "prices", "blocked", "memory"):
        fingerprint.update(result[name])
    fingerprint.update(digest(result["speeds"]).encode())
    elapsed = result["step_ns"]
    record = DrainRecord(elapsed, result, fingerprint.hexdigest())
    capacity = {}
    for rank, peak in enumerate(result["peaks"]):
        loc = rank, "device"
        budget = reference.budgets[loc] - reference.reserve
        status, reason = ("REJECTED", "raw_excess") if peak > budget else ("PENDING", "missing_correction")
        capacity[loc] = Capacity(loc, peak, None, None, budget, status, reason, 0, None, None)
    rejected = any(c.status == "REJECTED" for c in capacity.values())
    meta = prepared.graph.metadata
    speed = None if rejected else metrics([(1, elapsed, 1, meta["effective_tokens"], meta["effective_flops"])],
                                          n, reference.peaks)
    work = dict(prepared.work, static_execution={r: data["static"][r%data["width"]] for r in range(n)})
    if values := data.get("rank_static"):
        work["static_execution"] = dict(enumerate(values))
    if pinned := data.get("pinned_host"):
        work["pinned_host_bytes"] = {r: pinned[r%data["width"]] for r in range(n)}
    evaluation = Evaluation("REJECTED" if rejected else "PENDING", (), key, prepared.snapshot.source,
                            (record,), reference, work, capacity, {}, {}, speed, {}, {})
    coverage = dict(evaluated=1, proposals=(key,), template_ranks=data["width"],
                    template_rows=len(data["rows"]), profiles=len(data["profiles"]),
                    rows=result["finishes"], stages_seconds=dict(
                        prepare=prepared_at-started, compile=compiled_at-prepared_at,
                        price=priced_at-compiled_at, simulate=simulated_at-priced_at,
                        evaluate=monotonic()-simulated_at))
    return Prediction(bundle.fingerprint, prepared, plan, evaluation, coverage=coverage, proposals=(key,))


def report(result):
    plan, ev = result.plan, result.evaluation
    meta = result.prepared.graph.metadata
    nic_mode = "shared node NIC" if result.prepared.task["hardware"].get("shared_node_nic") else "per-GPU share of node NIC"
    record, = ev.records
    elapsed = Fraction(record.time_ns, 10**6)
    lower = {name: amount/result.prepared.machine.capacities[name]
             for name, amount in record.columns["consumed"].items() if amount}
    physical = meta["global_tokens"]
    bound = max(lower.values(), default=0)
    scale = Fraction(10**9, len(plan.ranks)) / bound if bound else None
    return dict(schema=result.schema, status=result.status, planning=result.coverage,
                mode=result.prepared.performance.mode, formal=ev.formal, source=ev.source,
                structure=result.structure, graph=result.prepared.graph.fingerprint, work=ev.work,
                keys=result.prepared.keys, service=result.prepared.performance.fingerprint,
                config=dict(training=plan.base.training,
                hardware=result.prepared.task["hardware"], model=result.prepared.task["policy"]),
                packing=result.prepared.workload.sparse["packing"], replica_factor=1,
                step_ms=elapsed if ev.metrics else None, hypothetical_step_ms=elapsed,
                effective_tokens_per_second_per_gpu=ev.metrics.tgs if ev.metrics else None,
                tokens_per_second_per_gpu=Fraction(physical*10**9, len(plan.ranks)*record.time_ns) if ev.metrics else None,
                model_flops=meta["effective_flops"], physical_positions=physical,
                effective_tokens=meta["effective_tokens"], peak_memory_bytes=max(record.columns["peaks"]),
                lower_bound_ms=bound/10**6, resource_lower_ns=lower,
                upper_tokens_per_second_per_gpu=physical*scale if scale else None,
                upper_effective_tokens_per_second_per_gpu=meta["effective_tokens"]*scale if scale else None,
                limiting_resource=max(lower, key=lower.get, default=None),
                assumptions=("homogeneous ranks", nic_mode, "logical HBM traffic", "ideal allocator"))
