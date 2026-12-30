"""Shared replay entry point and one isolated multi-sequence evaluation."""
from dataclasses import replace

from ..common.contracts import Failure, InputError, validate
from ..model.graph import EffectRef
from ..planning.compiler import CostModel as Compiler
from ..planning.projection import RowMap
from ..planning.executable import PlanCompiler, validate_binding
from ..simulation.memory import PoolPolicy
from ..simulation.run_record import Limits, ReplaySequence
from ..simulation.simulator import Simulator
from .evaluation import Evaluator, Reference
from .steady import WindowTracker


def precision_gap(prepared, base):
    """Numerical equivalence is scoped to a measured family and evidence version."""
    qualification = prepared.snapshot.conditions.get("acceptance")
    if not base.exchanges.calls and not any(rule.get("conversion") is not None
                                            for rule in prepared.catalog.rules.values()):
        return None
    version = prepared.keys.prediction
    authorized = prepared.task.get("allowed_conversions", ())
    pending = None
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
            pending = pending or Failure("PENDING","precision_evidence",str(rule["id"]),required=family)
    return pending


def _rules(base, catalog):
    instructions = base.instructions
    if isinstance(instructions, RowMap):
        keys = instructions.keys_view
        implementations = (keys.owner.attribute(i, "implementation") for i in keys.rows)
    else:
        implementations = (t.attrs.get("implementation") for t in instructions.values())
    for key in implementations:
        if key in catalog.rules:
            yield catalog.rules[key]
    for exchange in base.exchanges.calls:
        yield exchange.rule


def _memory(prepared, overrides):
    if overrides is None:
        overrides = prepared.snapshot.conditions.get("pools", {})
    pools, domains, limits, nodes = {}, {}, {}, {}
    hosts = prepared.machine.hosts
    locations = {name:(index, "host") for index, name in enumerate(hosts)}
    for name, host in hosts.items():
        loc = locations[name]
        capacity = limits[loc] = host.get("memory")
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
        if numa in locations:
            domains[rank, "host"] = locations[numa]
    for loc, settings in overrides.items():
        entry = dict(pools.get(loc, {}), **settings)
        if "capacity" not in entry:
            entry["capacity"] = limits[loc]
        if limits.get(loc) is not None and entry["capacity"] != limits[loc]:
            raise InputError("capacity", str(loc), entry["capacity"], limits[loc])
        limits[loc] = entry["capacity"]
        pinned = entry.get("pinned")
        maximum = limits.get((*loc, "pinned"))
        if maximum is not None and (pinned is None or pinned > maximum):
            raise InputError("pinned", str(loc), pinned, maximum)
        if pinned is not None:
            limits[(*loc, "pinned")] = pinned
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
    runtime = dict(settings.get("runtime", {}))
    fetches = {}
    limit = training.get("inflight")
    if limit is not None:
        validate(type(limit) is int and limit > 0, "inflight", "training", limit, "positive integer")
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
    if plan is not None:
        ranks = len(plan.ranks)
        validate(ranks == devices, "placement", "ranks", ranks, devices)
    keys = prepared.keys
    ref = Reference(tuple(_sequences(prepared, fetches)), count,
                    tuple(prepared.reference_peaks.values()) * (count // devices), limits,
                    prepared.snapshot.constraints["reserve_bytes"], coverage.get("corrections", {}),
                    keys.prediction, coverage.get("version"), simulation=settings["simulation"],
                    issues=prepared.gaps, source=prepared.snapshot.source, task=keys.comparison,
                    qualification=settings.get("acceptance") if prepared.snapshot.formal_inputs_ready else None,
                    nodes=nodes, requested_ranks=settings.get("ranks", ()))
    return sim, ref


def _topology(prepared, key):
    """Compare lowering inputs before reusing an instruction and message template.

    Execution IDs rebind attempt coordinates. Optimizer effects advance relative
    to the input version. Forward mutation versions stay local to each frame.
    """
    sequence, attempt = key
    update = prepared.workload.sequences[sequence].updates[attempt]
    graph = prepared.graph.at(*key)
    meta = dict(graph.metadata)
    for name in ("attempt", "sequence", "input_key"):
        meta.pop(name, None)
    version = meta.pop("version", 0)
    if "published" in meta:
        meta["published"] -= version

    def relative(ref):
        if isinstance(ref, EffectRef):
            producer = graph.producer(ref.value_id)
            if producer.phase == "update" or producer.traits.get("state_access") == "initialize":
                return replace(ref, version=ref.version-version)
        elif hasattr(ref, "spec") and ref.spec.parameter:
            return replace(ref, spec=replace(ref.spec, version=ref.spec.version-version))
        return ref

    def ports(pack):
        return replace(pack, entries=tuple((k,relative(v)) for k,v in pack.items()))

    def normalized(node):
        # The first frame initializes the persistent objects. Subsequent
        # frames keep the same objects and skip this cold-only instruction.
        if node.op == "PreviousState" and node.traits.get("state_access") == "initialize":
            node = replace(node, op="Initialize", phase="initialize", attrs=dict(node.attrs, cold_start_only=True))
        return replace(node, inputs=ports(node.inputs), outputs=ports(node.outputs))

    if version or attempt:
        nodes = tuple(map(normalized, graph.calls))
        refs = {k:relative(v) for k,v in graph.values.refs.items()}
        graph = replace(graph, calls=nodes, values=replace(graph.values, refs=refs))
    routes = {layer:tuple(tuple(row.active()) for row in table.rows)
              for layer,table in update.routes.items()}
    packs = tuple(replace(p, sample=None) for p in update.packs)
    positions = tuple(row[2:] for row in getattr(update, "positions", ()))
    return dict(routes=routes, overflow=update.overflow, packs=packs, positions=positions,
                template=replace(graph, metadata=meta, attempts={}))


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
        if isinstance(plan, Failure):
            return self.evaluator.evaluate(plan, (), ref)
        error = ref.check() or self.validate(plan.base, plan.schedule)
        if not error:
            ref = self.timed_reference(plan)
            error = next((issue for issue in ref.issues if issue.status == "REJECTED"), None)
        if error:
            return self.evaluator.evaluate(plan, (), ref, issue=error)
        stops = []
        for sequence in ref.sequences:
            stop = None
            if not sequence.pressure and ref.simulation.get("mode") != "drain":
                stop = WindowTracker(len(sequence.updates), **ref.simulation).observe
            stops.append(stop)
        records = self.simulator.run_many(plan, ref.sequences, stop_at=tuple(stops))
        return self.evaluator.evaluate(plan, records, ref)

    def validate(self, base, schedule):
        prepared = self.prepared
        selected = base.training.get("sequence", 0), base.training.get("attempt", 0)
        try:
            graph = prepared.graph.at(*selected)
            mismatch = validate_binding(prepared, base, schedule, graph, selected)
            if mismatch:
                return mismatch
            topology = None
            for sequence in self.reference.sequences:
                version = 0
                for index in range(len(sequence.updates)):
                    key = sequence.index, index
                    meta = prepared.graph.at(*key).metadata
                    actual = meta.get("sequence",0), meta.get("attempt",0), meta.get("version",0)
                    if actual != (*key,version):
                        return Failure("PENDING", "topology_change", str(key), work=base.work,
                                       actual=actual, required=(*key,version))
                    version = meta.get("published", version)
                    if key != selected:
                        topology = topology or _topology(prepared, selected)
                        actual = _topology(prepared, key)
                        for field in topology:
                            if actual[field] != topology[field]:
                                return Failure("PENDING", "topology_change", str(key), work=base.work,
                                               actual=field, causes=(selected, key))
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
        registry = self._registry(prepared, base, schedule)
        if isinstance(registry, Failure):
            return Evaluator().evaluate(registry, (), Reference((), 0))
        plan = PlanCompiler(prepared, registry=registry).bind(base, schedule)
        runner = self._checked("replay", CandidateRunner, prepared, None if isinstance(plan, Failure) else plan,
                               reason="configuration", work=base.work)
        if isinstance(runner, Failure):
            return Evaluator().evaluate(runner, (), Reference((), 0))
        return runner.evaluate(plan)
