"""Outer training search. A generator yields one active decision at a time."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from functools import partial

from ..common.contracts import Failure, Incompatible, InputError, digest, freeze, require, sort_key, validate
from ..planning.communication import CommunicationPlanner
from ..planning.compiler import PlanCompiler
from ..planning.mesh import Mesh, _permutation
from ..planning.patterns import table as row_pattern
from ..planning.schedule import Device, STREAM_KEYS
from .decisions import DecisionTable, Placement, average_traffic, factors


def cuts(table, stages, allowed):
    """Do not materialize combinations of layer boundaries."""
    result = []
    for i in range(stages-1):
        remaining = stages - i - 2
        options = allowed[:-remaining] if remaining else allowed
        border = yield from table.pick("device", ("cut", i), options)
        result.append(border)
        allowed = allowed[allowed.index(border)+1:]
    return tuple(result)


def ordinary(table, n, batch, p, max_tp, waves=()):
    width = n//p
    pick = partial(table.pick, "ordinary")
    t = yield from pick("T", (i for i in factors(width) if i <= max_tp))
    sp = yield from pick("SP", (False, True) if t > 1 else (False,))
    size = width//t
    wave = yield from pick("dynamic", (None, *waves))
    if wave:
        # Dynamic quotas replace D*b*M; D*C still defines the parameter mesh.
        dynamic = dict(T=t, SP=sp, C=size, D=1, b=1, M=len(wave["waves"]), **wave)
        for key in ("C", "D", "b", "M"):
            require(table.permits(key, dynamic[key]), "conflict", key, dynamic[key])
        return dynamic
    c = yield from pick("C", (i for i in factors(size) if not batch % (size//i)))
    d = yield from pick("D", (size//c,))
    b = yield from pick("b", factors(batch//d))
    m = yield from pick("M", (batch//(d*b),))
    return dict(T=t, SP=sp, C=c, D=d, b=b, M=m)


def expert_ownership(table, layer, n, e, unequal=False):
    placement = [[] for _ in range(e)]
    for expert in range(n):
        owners = tuple(i for i, group in enumerate(placement) if unequal or len(group) < n//e)
        owner = yield from table.pick("expert", ("owner", layer, expert), owners)
        placement[owner].append(expert)
    return tuple(map(tuple, placement))


def parameters(table, config, counts, max_u, unequal=False):
    size = config["D"] * config["C"]
    width = size * config["T"]
    pick = partial(table.pick, "expert")
    f = yield from pick("F", factors(size))
    r = yield from pick("R", (size//f,))
    if not counts:
        return dict(F=f, R=r)
    u = yield from pick("U", (i for i in factors(width) if i <= max_u))
    e = yield from pick("E", (i for i in factors(width//u) if unequal or all(n % i == 0 for n in counts.values())))
    j = yield from pick("J", factors(width//(u*e)))
    k = yield from pick("K", (width//(u*e*j),))
    owners = {}
    for layer, n in sorted(counts.items()):
        owners[layer] = yield from expert_ownership(table, layer, n, e, unequal)
    return dict(F=f, R=r, U=u, E=e, J=j, K=k, expert_map=owners)


def table_choices(table, width, specs):
    result = {}
    for name, spec in sorted(specs.items()):
        pick = lambda k, v: table.pick("table", (name,k), v)
        l = yield from pick("L", factors(width))
        rt = yield from pick("Rt", (width//l,))
        entry = dict(rows=spec["rows"], stage=spec.get("stage",0), L=l, Rt=rt)
        entry.update((key, spec[key]) for key in ("row_bytes", "id_bytes") if key in spec)
        maps = spec.get("maps", {}).get(l, (None,))
        rows = yield from pick("row_map", maps)
        if rows is not None:
            entry["row_map"] = rows
        for key in ("sync", "encoding"):
            if key in spec:
                entry[key] = yield from pick(key, spec[key])
        if "encoding" in entry:
            fmt = spec.get("formats",{}).get(entry["encoding"])
            require(fmt and fmt.get("row_bytes"), "missing_implementation", name, entry["encoding"], pending=True)
            entry["row_bytes"] = fmt["row_bytes"]
        result[name] = entry
    return result


def bind_tables(config, specs):
    """Resolve logical requesters after placement and materialize row protocols."""
    names = sorted(name for name, spec in specs.items() if "references" in spec)
    if not names:
        return config
    mesh = Mesh.build(config)
    patterns = list(config.get("patterns",()))
    for name in names:
        spec = specs[name]
        conf = config["tables"][name]
        require(conf.get("row_bytes") and conf.get("sync", "sparse") in ("dense", "sparse"),
                "missing_implementation", name, pending=True)
        refs = ((mesh.physical[rank],row,reference) for rank,row,reference in spec["references"])
        patterns.append(row_pattern(mesh,name,refs,
                                    frozen=spec.get("frozen",False),dense=conf.get("sync")=="dense",
                                    prefix=(config.get("attempt",0),spec.get("wave",0),name)))
    return dict(config,patterns=patterns)


def place(table, placement, domains=(), templates=None):
    assigned = {}
    for member in placement.order:
        values, scores = placement.candidates(assigned, domains)
        if templates is not None:
            values = tuple(x for x in values if any(m[member] == x for m in templates))
        scores = tuple(scores[x] for x in values)
        assigned[member] = yield from table.pick("placement", ("device", member), values, scores=scores)
        if templates is not None:
            templates = tuple(m for m in templates if m[member] == assigned[member])
    return tuple(assigned[i] for i in range(placement.size))


def _domains(machine):
    # A common declared NVLink domain or connected NVLink fabric, never a host guess.
    ranks = {device: rank for rank, device in enumerate(machine.devices)}
    fabrics = defaultdict(set)
    for rank, device in enumerate(machine.devices.values()):
        if device.get("nvlink_domain") is not None:
            fabrics[device["nvlink_domain"]].add(rank)
    connected = {}
    for edge in reversed(tuple(machine.links.values())):
        if edge["kind"].lower() in ("nvlink", "nvswitch"):
            a, b = edge["src"], edge["dst"]
            group = frozenset((a, b)).union(connected.get(a, ()), connected.get(b, ()))
            connected.update(dict.fromkeys(group, group))
    for group in dict.fromkeys(connected.values()):
        fabrics["link", group] = {ranks[x] for x in group if x in ranks}
    return tuple(tuple(sorted(s)) for s in fabrics.values() if s)


def logical_traffic(prepared, logical):
    """Read-only priority estimate on logical ranks. No route or service is assumed."""
    compiler = PlanCompiler(prepared)
    compiler.communication = CommunicationPlanner()
    rows = []
    for i, seq in enumerate(prepared.workload.sequences):
        if seq.pressure:
            continue
        groups = defaultdict(Counter)
        for j in range(len(seq.updates)):
            graph = prepared.graph.at(i,j)
            preview = default_preview(compiler, graph, logical)
            if not isinstance(preview, Failure):
                for message in preview.exchanges.messages:
                    k = message.key
                    groups[k.group][k.source, k.destination] += message.wire
        cycles = prepared.snapshot.conditions["simulation"]["timed_cycles"]
        rows.append((seq.weight, cycles, len(seq.updates), groups))
    return average_traffic(rows)


def apply_rule(training, decision, value):
    if decision.family == "policy":
        return dict(training, policy=value)
    chosen = dict(training.get(decision.family, {}))
    chosen[decision.key] = value
    return {**training, decision.family: chosen}


def default_preview(compiler, graph, training):
    """Discover traffic and recovery metadata without splitting implementation budgets."""
    while True:
        preview = compiler.preview(graph, training)
        if isinstance(preview, Failure) or preview.complete:
            return preview
        item = preview.decisions[0]
        training = apply_rule(preview.training, item, item.options[0])


def group_policy(table, stages, operators):
    """Generate arbitrary contiguous layer intervals within each legal segment."""
    rules, selected = [], []
    i = 0
    while i < len(stages):
        end = next((j for j in range(i + 1, len(stages)) if stages[j] != stages[i]), len(stages))
        options = ("keep", *range(1, end-i+1))
        if operators.get(i):
            options += ("operator",)
        mode = yield from table.pick("storage", ("checkpoint", i), options)
        if mode == "operator":
            for node in operators[i]:
                enabled = yield from table.pick("storage", ("operator", i, node), (False, True))
                if enabled:
                    selected.append(node)
            rules.append(dict(mode="operator",layers=(i,)))
        elif mode != "keep":
            rules.append(dict(mode="layer" if mode == 1 else "group",
                              size=mode, interval=(i, i+mode)))
        i += mode if isinstance(mode,int) else 1
    return dict(ranges=rules, operators=selected)


def copies(recovery):
    """Unique visible reverse inputs and the forward inputs needed to recover them."""
    s = recovery.sharded
    rs = recovery.read_sets
    todo = [(k,p) for entry in rs.entries.values() for k,p in entry.external
            if s.calls[k].phase == "backward"]
    visited = set()
    result = {}
    while todo:
        key, port = todo.pop()
        if (key,port) in visited:
            continue
        visited.add((key,port))
        for source, name in s.calls[key].sources[port]:
            producer = s.calls[source]
            if producer.phase != "forward" and producer.op != "Input":
                continue
            value = producer.outputs[name].value
            while value in s.graph.values.aliases:
                value = s.graph.values.aliases[value]
            ref = value, producer.rank
            if ref not in result or value == producer.outputs[name].value:
                result[ref] = (producer.layer, producer.rank, source[0], name,
                               producer.phase == "forward" and producer.node.replay.allowed)
            if producer.phase == "forward":
                todo.extend(rs.entries[rs.leaders[source]].external)
    return tuple(sorted(result.values(),key=sort_key))


def strategies(table, targets, modes):
    """One field per physical copy, independent of its number of readers."""
    chosen = []
    for layer, rank, node, port, replayable in dict.fromkeys(targets):
        key = ("copy", layer, rank, node, port)
        legal = tuple(m for m in modes if replayable or m != "replay")
        mode = yield from table.pick("storage", key, legal)
        if mode != "inherit":
            chosen.append(dict(node=node, port=port, rank=rank, mode=mode))
    return tuple(chosen)


def checkpoint(table, recovery, catalog):
    operators = defaultdict(set)
    for call in recovery.sharded.calls.values():
        if call.phase == "forward" and call.node.replay.allowed:
            operators[call.layer].add(call.key[0])
    policy = yield from group_policy(table, recovery.sharded.mesh.stages,
                                     {i:sorted(ids) for i,ids in operators.items()})
    expansion = sorted({t.demand.block.parameter for t in recovery.transfers
                        if t.demand.kind == "Expand"})
    weights = {}
    for name in expansion:
        weights[name] = yield from table.pick("storage", ("weight", name), ("keep", "reshard"))
    modes = ["inherit","keep","replay"]
    supported = {k for key in catalog.exchange_ids
                 for k in catalog.rules[key].get("kinds",("H2D","D2H"))}
    if {"H2D","D2H"} <= supported:
        modes.append("offload")
    policy["values"] = yield from strategies(table, copies(recovery),
                                             catalog.scheduling.get("activation_modes", modes))
    if weights:
        policy["weights"] = weights
    if any(t.demand.kind in ("Context","P2P") for t in recovery.transfers):
        policy["keep_shared"] = yield from table.pick("storage", "keep_shared", (False, True))
    return policy


def split_identity(base):
    if base.packed is not None or base.fixed or "placement" in base.training:
        return base.fingerprint
    # Actual expanded/storage graph, placement, group layout and runtime options.
    # Policy syntax (including layer vs group of size one) does not distinguish plans.
    ignore = {"policy","policies","locked","layouts","algorithms","implementations"}
    active = {k:v for k,v in base.training.items() if k not in ignore}
    return digest((base.task,active,base.ranks,base.messages,base.storage,base.exchanges,base.order))


class CandidateSpace:
    communication = ("cp", "cp_factors", "positions", "kv_mode", "kv_inverse", "kv_source", "gradients", "formats")
    storage = ("distance", "fetch_position", "pools", "inflight")

    def __init__(self, prepared, limits, compiler):
        self.prepared = prepared
        self.graph = prepared.graph
        self.compiler = compiler
        self.limits = freeze(limits)
        self.n = len(prepared.machine.devices)
        self.batch = prepared.task["global_batch"]
        self.layers = max((node.layer or 0 for node in self.graph.calls), default=0)+1
        self.catalog = prepared.catalog.scheduling
        self._placement = {}
        self.restrictions = freeze(dict(snapshot=prepared.snapshot.constraints, supplied=limits,
                                        catalog=self.catalog))
        self.defaults = dict(limits.get("fixed", {}))
        self.domains = limits["device_domains"] if "device_domains" in limits else _domains(prepared.machine)
        self.waves = limits.get("dynamic",self.catalog.get("dynamic",()))
        self._validate()

    def _validate(self):
        supported = {"locks","domains","training","schedule","streams","k","full","fixed",
                     "device_domains","forbidden_cuts","dynamic","expert_layers","tables",
                     "unequal_experts","traffic","mappings","policies","hints"}
        unknown = set(self.limits)-supported
        validate(not unknown, "unknown", "constraints", sorted(unknown), sorted(supported))
        allowed = factors(self.n)
        checks = dict.fromkeys(("T", "C", "D", "F", "R", "U", "E", "J", "K"), allowed)
        batches = factors(self.batch)
        checks.update(P=tuple(i for i in allowed if i <= self.layers), b=batches, M=batches)
        names = {"virtual", "SP", "dynamic", "N", "G", "policy", "keep_shared", *checks, *self.communication, *self.storage}
        fixed = {k: v for k, v in self.defaults.items() if k in names}
        self.table = table = DecisionTable(self.prepared.snapshot.constraints, self.limits, dict(locks=fixed))
        mappings = self.limits.get("mappings")
        for mapping in mappings or ():
            _permutation(mapping, self.n, "mapping", "mappings")
        if "mapping" in self.defaults:
            mapping = self.defaults["mapping"]
            _permutation(mapping, self.n, "mapping", "fixed")
            validate(mappings is None or mapping in mappings, "conflict", "mapping", mapping)
            mappings = (mapping,)
        self.mappings = mappings
        decisions = dict.fromkeys((*table.locks, *table.domains))
        for key in decisions:
            validate(not isinstance(key, str) or key in names, "unknown", "decision", key, sorted(names))
        for key, domain in checks.items():
            narrowed = table.locks.get(key, table.domains.get(key, domain))
            validate(any(table.permits(key, i) for i in domain), "conflict", key, narrowed, domain)
        validate("schedule" not in self.limits or "training" in self.limits, "missing", "training",
                 required="complete outer for schedule")
        if "training" in self.limits:
            fixed = {"G": self.batch, "layers": self.layers, **self.limits["training"]}
            try:
                fixed.update(Mesh.build(fixed, self.graph.routers).dims)
            except Incompatible:
                # Preserve the compiler's located rejection for an intrinsically bad split.
                pass
            fixed.setdefault("SP",False)
            fixed.setdefault("virtual",1)
            mapping = fixed.get("mapping", tuple(range(self.n)))
            validate(mappings is None or mapping in mappings, "conflict", "mapping", mapping)
            for i, rank in enumerate(mapping):
                validate(table.permits(("device", i), rank), "conflict", "mapping", mapping)
            for key in sorted(decisions.keys() & fixed.keys(), key=sort_key):
                validate(table.permits(key, fixed[key]), "conflict", str(key), fixed[key],
                         table.locks.get(key, table.domains.get(key)))
        for key,value in (("G",self.batch),("N",self.n)):
            actual = self.limits.get("training", {}).get(key, value)
            validate(type(actual) is int and actual == value and table.permits(key, value),
                     "conflict", key, table.restricted(key) or actual, value)

        if "training" not in self.limits and not self.waves and not self._any_mesh():
            raise InputError("conflict","mesh",dict(table.locks),
                             "N=P*D*C*T, G=D*b*M, F*R=D*C, nonempty segments")
        stream_limits = self.limits.get("streams",{})
        validate(set(stream_limits) <= STREAM_KEYS, "unknown", "streams", sorted(set(stream_limits) - STREAM_KEYS))
        locks = stream_limits.get("locks",{})
        validate("schedule" not in self.limits or not stream_limits, "conflict", "streams", stream_limits,
                 "complete schedule already fixed")
        for rank,n in locks.get("counts",{}).items():
            validate(type(rank) is int and 0 <= rank < self.n, "rank", "streams.counts", rank, self.n)
            try:
                high = len(Device.from_machine(self.prepared.machine,rank).streams)
            except Incompatible:
                continue
            validate(type(n) is int and 0 <= n <= high, "conflict", "streams.counts", n, (0, high))

    def _any_mesh(self):
        permits = self.table.permits
        width = max(map(len, self.domains), default=1)

        def splits(size, left, right):
            return (i for i in factors(size) if permits(left, i) and permits(right, size // i))

        for p in factors(self.n):
            if not permits("P", p) or not any(permits("virtual", v) for v in range(1, self.layers // p + 1)):
                continue
            for t in factors(self.n // p):
                sequence = permits("SP", False) or t > 1 and permits("SP", True)
                size = self.n // (p * t)
                if t > width or not permits("T", t) or not sequence or not any(splits(size, "F", "R")):
                    continue
                for d in splits(size, "D", "C"):
                    if not self.batch % d and any(splits(self.batch // d, "b", "M")):
                        return True
        return False

    def _mesh(self):
        table = self.table
        n, batch, layers = self.n, self.batch, self.layers
        p = yield from table.pick("device","P",(i for i in factors(n) if i<=layers))
        v = yield from table.pick("device","virtual",range(1,layers//p+1))
        legal = tuple(i for i in range(1,layers) if i not in self.limits.get("forbidden_cuts",()))
        if "cuts" in self.defaults:
            selected = self.defaults["cuts"]
            require(len(selected) == p*v - 1 and all(type(i) is int and i in legal for i in selected)
                    and tuple(sorted(set(selected))) == selected, "conflict", "cuts", selected)
            legal = selected
        borders = yield from cuts(table, p*v, legal)
        cfg = dict(self.defaults, N=n, G=batch, layers=layers, P=p, virtual=v, cuts=borders,
                   domains=self.domains)
        width = max(map(len, self.domains), default=1)
        cfg.update((yield from ordinary(table, n, batch, p, width, self.waves)))
        routed = {layer: e for layer, (e, _) in self.graph.routers.items()}
        specs = dict(self.limits.get("tables", {}))
        for node in self.graph.calls:
            if node.op != "Parameter":
                continue
            param = node.outputs["value"].spec.parameter
            if param.category not in ("routed","engram"):
                continue
            uses = self.graph.uses(node.outputs["value"].value_id)
            layer = next((self.graph.calls[u.node.index].layer for u in uses),0) or 0
            if param.category == "routed":
                routed.setdefault(layer, param.shape[0])
            else:
                stage = sum(i<=layer for i in borders)%p
                specs.setdefault(param.name, dict(rows=param.shape[0],stage=stage))
        for layer in set(self.limits.get("expert_layers", ())) - routed.keys():
            counts = cfg.get("experts", {})
            count = counts.get(layer) if isinstance(counts, Mapping) else counts
            validate(type(count) is int and count > 0, "expert_count", "expert_layers", layer)
            routed[layer] = count
        if routed:
            cfg.setdefault("experts", routed)
        unequal = self.limits.get("unequal_experts", False)
        cfg.update((yield from parameters(table, cfg, routed, width, unequal)))
        if specs:
            cfg["tables"] = yield from table_choices(table,n//p,specs)
        if n == 1 and self.mappings is None:
            require(table.permits(("device", 0), 0), "conflict", "mapping", 0)
            return bind_tables(cfg,specs)
        key = digest(cfg)
        if key not in self._placement:
            flows = self.limits.get("traffic")
            if flows is None:
                logical = dict(cfg,domains=(tuple(range(n)),))
                flows = logical_traffic(self.prepared,bind_tables(logical,specs))
            self._placement[key] = Placement(n, flows, self.prepared.machine)
        groups = [(range(i, i + size), self.domains) for size in (cfg["T"], cfg.get("U", 1))
                  if size > 1 for i in range(0, n, size)]
        cfg["mapping"] = yield from place(table, self._placement[key], groups, self.mappings)
        return bind_tables(cfg,specs)

    def generate(self):
        if "training" in self.limits:
            return self.limits["training"]
        cfg = yield from self._mesh()
        table = self.table
        yield from self._options(cfg, "communication", self.communication)
        policies = self.limits.get("policies", self.catalog.get("policies"))
        if policies is None:
            policies = table.restricted("policy")
        if policies is not None:
            policy = yield from table.pick("storage", "policy", policies)
        else:
            preview = default_preview(self.compiler, self.graph, cfg)
            if isinstance(preview, Failure):
                return preview
            policy = yield from checkpoint(table, preview.recovery, self.prepared.catalog)
        yield from self._options(cfg, "storage", self.storage)
        return dict(cfg, policy=policy)

    def _options(self, cfg, family, keys):
        table = self.table
        for key in keys:
            if key in self.catalog:
                value = yield from table.pick(family, key, self.catalog[key])
                if key in ("distance", "fetch_position"):
                    cfg["schedule"] = dict(cfg.get("schedule", {}), **{key: value})
                else:
                    cfg[key] = value
            elif table.restricted(key) is not None and key not in self.defaults:
                raise Incompatible("missing_implementation", key, pending=True)
