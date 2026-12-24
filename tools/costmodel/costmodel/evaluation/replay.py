"""Shared replay entry point and one isolated multi-sequence evaluation."""
from dataclasses import replace

from ..common.contracts import Failure, digest
from ..planning.compiler import CostModel as Compiler
from ..planning.executable import PlanCompiler
from ..planning.schedule import Device
from ..simulation.memory import PoolPolicy
from ..simulation.run_record import Boundary, Limits, ReplaySequence
from ..simulation.simulator import SimulationRun, Simulator
from .evaluation import Evaluator, Reference
from .steady import WindowTracker


class _TimedRun(SimulationRun):
    """Apply the stop condition at the settled simulator checkpoint before expanding more work."""
    def __init__(self, simulator, plan, sequence, simulation):
        super().__init__(simulator, plan, sequence)
        self.tracker = WindowTracker(len(sequence.updates), **simulation)

    def snapshot(self, frame):
        state = super().snapshot(frame)
        point = Boundary(self.now, frame.cycle, frame.attempt, {}, state)
        if self.tracker.observe(point):
            self.total = self.nframes
        return state

    def boundary(self):
        expanded = super().boundary()
        if self.tracker.result:
            # The detached boundary already holds all live state. No drain on speed-only runs.
            self.frames.clear()
        return expanded


class _WindowSimulator(Simulator):
    def run(self, plan, sequence, simulation):
        if sequence.pressure:
            return super().run(plan, sequence)
        return _TimedRun(self, plan, sequence, simulation).run()


def _memory(prepared):
    conditions = prepared.snapshot.conditions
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
    for loc, settings in conditions.get("pools", {}).items():
        entry = dict(pools.get(loc, {}), **settings)
        if "capacity" not in entry:
            entry["capacity"] = limits[loc]
        if limits.get(loc) is not None and entry["capacity"] != limits[loc]:
            raise ValueError("pool capacity must match physical memory")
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


def _sequences(prepared):
    settings = prepared.snapshot.conditions
    limits = settings["limits"]
    budget = Limits(limits["events"], limits["resident"], limits["host_bytes"], limits["time_ns"])
    for i, sequence in enumerate(prepared.workload.sequences):
        updates = []
        for j, u in enumerate(sequence.updates):
            graph = prepared.graph.at(i,j)
            work = graph.effective_flops if not graph.gaps else None
            updates.append(dict(overflow=u.overflow, routes=u.routes, tokens=u.tokens,
                                effective_flops=work, bindings=settings.get("bindings", {}).get((i,j), {})))
        yield ReplaySequence(updates, index=i, weight=sequence.weight, pressure=sequence.pressure,
                             prefix=sequence.prefix, limits=budget)


def _prepared(prepared):
    settings = prepared.snapshot.conditions
    pools, domains, limits, nodes = _memory(prepared)
    sim = _WindowSimulator(prepared.machine, prepared.performance, pools=pools, domains=domains,
                           catalog=prepared.catalog, **settings.get("runtime", {}))
    version = prepared.keys.prediction
    coverage = settings.get("coverage") or {}
    ref = Reference(tuple(_sequences(prepared)), len(prepared.machine.devices),
                    tuple(prepared.reference_peaks.values()), limits,
                    prepared.snapshot.constraints["reserve_bytes"], coverage.get("corrections", {}),
                    version, coverage.get("version"), simulation=settings["simulation"],
                    issues=prepared.gaps, source=prepared.snapshot.source, task=prepared.keys.comparison,
                    qualification=settings.get("acceptance") if prepared.snapshot.formal_inputs_ready else None,
                    nodes=nodes, requested_ranks=settings.get("ranks", ()))
    return sim, ref


class CandidateRunner:
    """Use prepared defaults or inject a fully declared simulator and reference."""
    def __init__(self, prepared=None, *, simulator=None, reference=None):
        self.prepared = prepared
        self.evaluator = Evaluator()
        if prepared is not None:
            default, frozen = _prepared(prepared)
            simulator = simulator or default
            reference = reference or frozen
        if simulator is None or reference is None:
            raise ValueError("need a prepared task or simulator and reference")
        self.simulator = _WindowSimulator(**vars(simulator))
        self.reference = reference

    def evaluate(self, plan):
        ref = self.reference
        if isinstance(plan, Failure):
            return self.evaluator.evaluate(plan, (), ref)
        invalid = ref.check()
        if invalid:
            return self.evaluator.evaluate(invalid, (), ref)
        if self.prepared:
            mismatch = self.validate(plan.base, plan.schedule)
            if mismatch:
                return self.evaluator.evaluate(mismatch, (), ref)
        cap = ref.simulation.get("cycle_cap", 30)
        sequences = tuple(s if s.pressure else replace(s, cycles=cap) for s in ref.sequences)
        ref = replace(ref, sequences=sequences,
                      expert_rows=ref.expert_rows or plan.base.training.get("expert_rows", {}))
        records = [self.simulator.run(plan, s, ref.simulation) for s in sequences]
        return self.evaluator.evaluate(plan, records, ref)

    def validate(self, base, schedule):
        prepared = self.prepared
        selected = base.training.get("sequence", 0), base.training.get("attempt", 0)
        try:
            graph = prepared.graph.at(*selected)
            expected = digest((prepared.keys.prediction, *selected, digest(graph)))
            if base.task != expected:
                return Failure("REJECTED", "task_version", "base", actual=base.task, required=expected)
            for rank, device in schedule.devices.items():
                if rank >= len(prepared.machine.devices) or device != Device.from_machine(prepared.machine, rank):
                    return Failure("REJECTED", "machine_version", str(rank))
            # The simulator accepts one topology. Incompatible steps must first be recompiled.
            def signature(g):
                return tuple((n.op, n.phase, n.work, n.domain) for n in g.calls)
            topology = signature(graph)
            for i, sequence in enumerate(prepared.workload.sequences):
                for j in range(len(sequence.updates)):
                    if (i,j) != selected and signature(prepared.graph.at(i,j)) != topology:
                        return Failure("PENDING", "topology_change", str((i,j)), work=base.work)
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
        try:
            runner = CandidateRunner(prepared)
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            error = Failure("INVALID_INPUT", "configuration", "replay", actual=str(exc))
            return Evaluator().evaluate(error, (), Reference((), 0))
        plan = PlanCompiler(prepared, registry=self.registry).bind(base, schedule)
        return runner.evaluate(plan)
