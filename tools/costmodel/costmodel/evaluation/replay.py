"""Shared replay entry point and one isolated multi-sequence evaluation."""
from dataclasses import replace

from ..common.contracts import Failure, InputError
from ..planning.compiler import CostModel as Compiler
from ..planning.executable import PlanCompiler, validate_binding
from ..simulation.memory import PoolPolicy
from ..simulation.run_record import Limits, ReplaySequence
from ..simulation.simulator import Simulator
from .evaluation import Evaluator, Reference
from .steady import WindowTracker


def precision_gap(prepared, base):
    """Numerical equivalence is scoped to a measured family and evidence version."""
    qualification = prepared.snapshot.conditions.get("acceptance")
    version = prepared.keys.prediction
    authorized = prepared.task.get("allowed_conversions", ())
    for rule in _rules(base, prepared.catalog):
        conversion = rule.get("conversion")
        if conversion is None:
            continue
        family = rule.get("numerical_family")
        if conversion not in authorized:
            return Failure("REJECTED","forbidden_precision",str(rule["id"]),actual=conversion,
                           required=authorized)
        evidence = (qualification or {}).get("families",{}).get(family,{})
        if (not family or evidence.get("source") != "measured" or
                evidence.get("version") != version or evidence.get("status") != "PASS" or
                evidence.get("conversion") != conversion):
            return Failure("PENDING","precision_evidence",str(rule["id"]),required=family)


def _rules(base, catalog):
    for t in base.instructions.values():
        key = t.attrs.get("implementation")
        if key in catalog.rules:
            yield catalog.rules[key]
    for exchange in base.exchanges.calls:
        yield exchange.rule


def _memory(prepared, overrides):
    if overrides is None:
        overrides = prepared.snapshot.conditions.get("pools", {})
    pools, domains, limits, nodes = {}, {}, {}, {}
    hosts = prepared.machine.hosts
    for index, host in enumerate(hosts.values()):
        loc = index, "host"
        capacity = host.get("memory")
        limits[loc] = capacity
        pinned = host.get("pinned")
        if pinned is not None:
            limits[(*loc, "pinned")] = pinned
        if capacity is not None:
            pools[loc] = dict(capacity=capacity, pinned=pinned,
                              pools={"default": PoolPolicy(pinned=pinned is not None)})
    for rank, device in enumerate(prepared.machine.devices.values()):
        nodes[rank] = device.get("host")
        limits[rank, "device"] = device.get("memory")
        numa = device.get("numa")
        if numa in hosts:
            domains[rank, "host"] = (tuple(hosts).index(numa), "host")
    for loc, settings in overrides.items():
        entry = dict(pools.get(loc, {}), **settings)
        if "capacity" not in entry:
            entry["capacity"] = limits[loc]
        if limits.get(loc) is not None and entry["capacity"] != limits[loc]:
            raise InputError("capacity", str(loc), entry["capacity"], limits[loc])
        limits[loc] = entry["capacity"]
        if entry.get("pinned") is not None:
            limits[(*loc, "pinned")] = entry["pinned"]
        if "pools" in entry:
            entry["pools"] = {name: p if isinstance(p, PoolPolicy) else PoolPolicy(**p)
                              for name,p in entry["pools"].items()}
            for name, policy in entry["pools"].items():
                if policy.quota is not None:
                    limits[(*loc, "pool", name)] = policy.quota
        pools[loc] = entry
    return pools, domains, limits, nodes


def _sequences(prepared, fetches):
    settings = prepared.snapshot.conditions
    limits = settings["limits"]
    budget = Limits(limits["events"], limits["resident"], limits["host_bytes"], limits["time_ns"])
    for i, sequence in enumerate(prepared.workload.sequences):
        updates = []
        for j, u in enumerate(sequence.updates):
            graph = prepared.graph.at(i,j)
            work = graph.effective_flops if not graph.gaps else None
            bindings = dict(settings.get("bindings", {}).get((i, j), {}))
            for command, rank in fetches.items():
                entry = bindings.get(command, {})
                slots = {**entry.get("slots", {}), ("fetch", rank): 1}
                bindings[command] = dict(entry, slots=slots)
            updates.append(dict(overflow=u.overflow, routes=u.routes, tokens=u.tokens,
                                effective_flops=work, bindings=bindings))
        yield ReplaySequence(updates, index=i, weight=sequence.weight, pressure=sequence.pressure,
                             prefix=sequence.prefix, limits=budget)


def _prepared(prepared, plan):
    settings = prepared.snapshot.conditions
    training = plan.base.training if plan is not None else {}
    count = prepared.device_count(training if plan is not None else None)
    pools, domains, limits, nodes = _memory(prepared, training.get("pools"))
    # A theoretical run retains the full counterfactual trace on overflow.
    # Evaluator enforces the physical budget independently on the measured high-water mark.
    if prepared.snapshot.source == "synthetic" and "placement" in prepared.graph.metadata:
        for rank in nodes:
            pools.setdefault((rank, "device"), dict(capacity=2**63 - 1, pools={"default": PoolPolicy(ideal=True)}))
    runtime = dict(settings.get("runtime", {}))
    fetches = {}
    limit = training.get("inflight")
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise InputError("inflight", "training", limit, "positive integer")
        # Fetches reserve a rank-local slot even when prefetched.
        slots = dict(runtime.get("slots") or {})
        for rank, program in plan.ranks.items():
            slots["fetch", rank] = limit
            fetches.update((fetch.command, rank) for fetch in program.fetches)
        runtime["slots"] = slots
    sim = Simulator(prepared.machine, prepared.performance, pools=pools, domains=domains,
                    reserve_bytes=prepared.snapshot.constraints["reserve_bytes"],
                    catalog=prepared.catalog, **runtime)
    coverage = settings.get("coverage") or {}
    devices = len(prepared.machine.devices)
    if plan is not None and len(plan.ranks) != devices:
        raise InputError("placement", "ranks", len(plan.ranks), devices)
    ref = Reference(tuple(_sequences(prepared, fetches)), count,
                    tuple(prepared.reference_peaks.values()) * (count // devices), limits,
                    prepared.snapshot.constraints["reserve_bytes"], coverage.get("corrections", {}),
                    prepared.keys.prediction, coverage.get("version"), simulation=settings["simulation"],
                    issues=prepared.gaps, source=prepared.snapshot.source, task=prepared.keys.comparison,
                    qualification=settings.get("acceptance") if prepared.snapshot.formal_inputs_ready else None,
                    nodes=nodes, requested_ranks=settings.get("ranks", ()))
    return sim, ref


class CandidateRunner:
    """Bind simulation and qualification inputs from the same frozen request."""
    def __init__(self, prepared, plan=None):
        self.prepared = prepared
        self.evaluator = Evaluator()
        self.simulator, self.reference = _prepared(prepared, plan)

    def timed_reference(self, plan):
        ref = self.reference
        gap = precision_gap(self.prepared, plan.base)
        cap = 1 if ref.simulation.get("mode") == "drain" else ref.simulation.get("cycle_cap", 30)
        sequences = tuple(s if s.pressure else replace(s, cycles=cap) for s in ref.sequences)
        return replace(ref, sequences=sequences, issues=(*ref.issues, gap) if gap else ref.issues,
                       expert_rows=plan.base.training.get("expert_rows", {}))

    def evaluate(self, plan):
        ref = self.reference
        error = plan if isinstance(plan, Failure) else ref.check() or self.validate(plan.base, plan.schedule)
        if error:
            return self.evaluator.evaluate(error, (), ref)
        ref = self.timed_reference(plan)
        for issue in ref.issues:
            if issue.status == "REJECTED":
                return self.evaluator.evaluate(issue, (), ref)
        records = []
        for sequence in ref.sequences:
            stop = None
            if not sequence.pressure and ref.simulation.get("mode") != "drain":
                stop = WindowTracker(len(sequence.updates), **ref.simulation).observe
            records.append(self.simulator.run(plan, sequence, stop_at=stop))
        return self.evaluator.evaluate(plan, records, ref)

    def validate(self, base, schedule):
        prepared = self.prepared
        selected = base.training.get("sequence", 0), base.training.get("attempt", 0)
        try:
            graph = prepared.graph.at(*selected)
            mismatch = validate_binding(prepared, base, schedule, graph, selected)
            if mismatch:
                return mismatch
            # The simulator accepts one topology. Incompatible steps must first be recompiled.
            def signature(g):
                return tuple((n.op, n.phase, n.work, n.domain) for n in g.calls)
            topology = signature(graph)
            for sequence in self.reference.sequences:
                for index in range(len(sequence.updates)):
                    key = sequence.index, index
                    if key != selected and signature(prepared.graph.at(*key)) != topology:
                        return Failure("PENDING", "topology_change", str(key), work=base.work)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            return Failure("REJECTED", "candidate", "base", actual=str(exc))

    def rebuild(self, plan, summary):
        evaluation = self.evaluate(plan)
        if evaluation.summary != summary:
            return Failure("REJECTED", "digest_mismatch", "export",
                           actual=evaluation.summary, required=summary)
        return evaluation.timeline(plan)


class CostModel(Compiler):
    def replay(self, prepared, base, schedule):
        for value in (prepared, base, schedule):
            if isinstance(value, Failure):
                return Evaluator().evaluate(value, (), Reference((), 0))
        issue = prepared.require_registry(self.registry)
        if isinstance(issue, Failure):
            return Evaluator().evaluate(issue, (), Reference((), 0))
        plan = PlanCompiler(prepared, registry=self.registry).bind(base, schedule)
        try:
            runner = CandidateRunner(prepared, None if isinstance(plan, Failure) else plan)
        except InputError as exc:
            error = replace(exc.failure, work=base.work)
        except (KeyError, ValueError, TypeError, IndexError, AttributeError) as exc:
            error = Failure("INVALID_INPUT", "configuration", "replay", work=base.work, actual=str(exc))
        else:
            return runner.evaluate(plan)
        return Evaluator().evaluate(error, (), Reference((), 0))
