"""Outer training search. A generator yields one active decision at a time."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import replace

from ..common.contracts import Failure, Incompatible, InputError, digest, freeze, sort_key
from ..planning.communication import CommunicationPlanner
from ..planning.compiler import PlanCompiler
from ..planning.mesh import Mesh
from ..planning.patterns import table as row_pattern
from ..planning.schedule import Device
from .decisions import DecisionTable, Placement, average_traffic, factors


def _choose(column):
    if len(column.options) == 1:
        return column.options[0]
    return (yield column)


def cuts(table, stages, allowed):
    """Do not materialize combinations of layer boundaries."""
    result = []
    for i in range(stages-1):
        remaining = stages - i - 2
        options = allowed[:-remaining] if remaining else allowed
        border = yield from _choose(table.column("device", ("cut", i), options))
        result.append(border)
        allowed = allowed[allowed.index(border)+1:]
    return tuple(result)


def ordinary(table, n, batch, p, max_tp, waves=()):
    width = n//p
    pick = lambda k, v: _choose(table.column("ordinary", k, v))
    t = yield from pick("T", (i for i in factors(width) if i <= max_tp))
    sp = yield from pick("SP", (False, True) if t > 1 else (False,))
    size = width//t
    wave = yield from pick("dynamic", (None, *waves))
    if wave:
        # Dynamic quotas replace D*b*M; D*C still defines the parameter mesh.
        return dict(T=t, SP=sp, C=size, D=1, b=1, M=len(wave["waves"]), **wave)
    c = yield from pick("C", (i for i in factors(size) if not batch % (size//i)))
    d = yield from pick("D", (size//c,))
    b = yield from pick("b", factors(batch//d))
    m = yield from pick("M", (batch//(d*b),))
    return dict(T=t, SP=sp, C=c, D=d, b=b, M=m)


def expert_ownership(table, layer, n, e, unequal=False):
    placement = [[] for _ in range(e)]
    for expert in range(n):
        owners = tuple(i for i, group in enumerate(placement) if unequal or len(group) < n//e)
        col = table.column("expert", ("owner", layer, expert), owners)
        owner = yield from _choose(col)
        placement[owner].append(expert)
    return tuple(map(tuple, placement))


def parameters(table, config, counts, max_u, unequal=False):
    size = config["D"] * config["C"]
    width = size * config["T"]
    pick = lambda k, v: _choose(table.column("expert", k, v))
    f = yield from pick("F", factors(size))
    r = yield from pick("R", (size//f,))
    result = dict(F=f, R=r)
    if not counts:
        return result
    u = yield from pick("U", (i for i in factors(width) if i <= max_u))
    e = yield from pick("E", (i for i in factors(width//u) if unequal or all(n % i == 0 for n in counts.values())))
    j = yield from pick("J", factors(width//(u*e)))
    k = yield from pick("K", (width//(u*e*j),))
    owners = {}
    for layer, n in sorted(counts.items()):
        owners[layer] = yield from expert_ownership(table, layer, n, e, unequal)
    return dict(result, U=u, E=e, J=j, K=k, expert_map=owners)


def table_choices(table, width, specs):
    result = {}
    for name in sorted(specs):
        spec = specs[name]
        pick = lambda k, v: _choose(table.column("table", (name,k), v))
        l = yield from pick("L", factors(width))
        rt = yield from pick("Rt", (width//l,))
        entry = dict(rows=spec["rows"], stage=spec.get("stage",0), L=l, Rt=rt)
        for key in ("row_bytes","id_bytes"):
            if key in spec:
                entry[key] = spec[key]
        maps = spec.get("maps", {}).get(l, (None,))
        rows = yield from pick("row_map", maps)
        if rows is not None:
            entry["row_map"] = rows
        for key in ("sync", "encoding"):
            if key in spec:
                entry[key] = yield from pick(key, spec[key])
        if "encoding" in entry:
            fmt = spec.get("formats",{}).get(entry["encoding"])
            if not fmt or not fmt.get("row_bytes"):
                raise Incompatible("missing_implementation",name,entry["encoding"],pending=True)
            entry["row_bytes"] = fmt["row_bytes"]
        result[name] = entry
    return result


def bind_tables(config, specs):
    """Resolve logical requesters after placement and materialize row protocols."""
    if not any("references" in spec for spec in specs.values()):
        return config
    mesh = Mesh.build(config)
    patterns = list(config.get("patterns",()))
    for name in sorted(specs):
        spec = specs[name]
        if "references" not in spec:
            continue
        conf = config["tables"][name]
        if not conf.get("row_bytes") or conf.get("sync","sparse") not in ("dense","sparse"):
            raise Incompatible("missing_implementation",name,pending=True)
        team = tuple(rank for rank in mesh.physical if mesh.coordinates[rank][0]==conf["stage"])
        refs = tuple((mesh.physical[rank],row,reference)
                     for rank,row,reference in spec["references"])
        if any(rank not in team for rank,_,_ in refs):
            raise Incompatible("table_owner",name)
        patterns.append(row_pattern(replace(mesh,physical=team),name,refs,
                                    frozen=spec.get("frozen",False),dense=conf.get("sync")=="dense",
                                    prefix=(config.get("attempt",0),spec.get("wave",0),name)))
    return dict(config,patterns=patterns)


def place(table, placement, domains=(), templates=None):
    assigned = {}
    valid = templates
    for member in placement.order:
        values, scores = placement.candidates(assigned, domains)
        if valid is not None:
            values = tuple(x for x in values if any(m[member] == x for m in valid))
        column = table.column("placement", ("device", member), values,
                              scores=tuple(scores[x] for x in values))
        device = yield from _choose(column)
        assigned[member] = device
        if valid is not None:
            valid = tuple(m for m in valid if m[member] == device)
    return tuple(assigned[i] for i in range(placement.size))


def _domains(machine):
    # A common declared NVLink domain or connected NVLink fabric, never a host guess.
    ids = tuple(machine.devices)
    fabrics = defaultdict(set)
    for rank, device in enumerate(machine.devices.values()):
        if device.get("nvlink_domain") is not None:
            fabrics[device["nvlink_domain"]].add(rank)
    links = [set((edge["src"],edge["dst"])) for edge in machine.links.values()
             if edge["kind"].lower() in ("nvlink", "nvswitch")]
    while links:
        group = links.pop()
        for _ in range(len(links)):
            other = next((s for s in links if group & s), None)
            if other is None:
                break
            group.update(other)
            links.remove(other)
        fabrics["link",len(links)] = {ids.index(x) for x in group if x in ids}
    return tuple(tuple(sorted(s)) for s in fabrics.values() if s)


def logical_traffic(prepared, config):
    """Read-only priority estimate on logical ranks. No route or service is assumed."""
    logical = dict(config, domains=(tuple(range(config["N"])),))
    compiler = PlanCompiler(prepared)
    compiler.communication = CommunicationPlanner()
    rows = []
    for i, seq in enumerate(prepared.workload.sequences):
        if seq.pressure:
            continue
        groups = defaultdict(Counter)
        for j in range(len(seq.updates)):
            graph = prepared.graph.at(i,j)
            training = logical
            while True:
                preview = compiler.preview(graph, training)
                if isinstance(preview, Failure):
                    break
                if preview.complete:
                    for message in preview.exchanges.messages:
                        k = message.key
                        groups[k.group][k.source,k.destination] += message.wire
                    break
                training = apply_rule(preview.training, preview.decisions[0],
                                      preview.decisions[0].options[0])
        cycles = prepared.snapshot.conditions["simulation"]["timed_cycles"]
        rows.append((seq.weight, cycles, len(seq.updates), groups))
    return average_traffic(rows)


def apply_rule(training, decision, value):
    if decision.family == "policy":
        return dict(training, policy=value)
    chosen = dict(training.get(decision.family, {}))
    chosen[decision.key] = value
    return {**training, decision.family:chosen}


def decision_order(decision, graph):
    if decision.family == "algorithms":
        key = decision.key
        layer = key[4] if len(key) > 4 else None
    elif decision.family in ("layouts","implementations"):
        key = decision.key
        layer = graph.calls[key[0] if isinstance(key, tuple) else key].layer
    else:
        layer = key = None
    return sort_key((layer,key))


def resolve(compiler, graph, training, table):
    """Only active compiler choices survive a change of checkpoint policy."""
    while True:
        preview = compiler.preview(graph, training)
        if isinstance(preview, Failure) or preview.complete:
            return preview
        item = min(preview.decisions, key=lambda d: decision_order(d, graph))
        if item.family == "policy" and not item.options:
            raise Incompatible("empty_domain","policy")
        family = "storage" if item.family == "policy" else "communication"
        column = table.column(family, (item.family,item.key), item.options,
                              condition=item.condition or True)
        chosen = yield from _choose(column)
        training = apply_rule(preview.training, item, chosen)


def repreview(compiler, graph, training, policy, table):
    """Bind only the previous requests that are still active under this policy."""
    original = training.get("algorithms", {})
    generic = {k:v for k,v in original.items() if isinstance(k,str)}
    current = dict(training, policy=policy, algorithms=generic)
    preview = compiler.preview(graph, current)
    if isinstance(preview, Failure):
        return preview
    keep = {d.key:original[d.key] for d in preview.decisions
            if d.family == "algorithms" and d.key in original and original[d.key] in d.options}
    current["algorithms"] = {**generic, **keep}
    return (yield from resolve(compiler, graph, current, table))


def group_policy(table, stages, operators):
    """Generate arbitrary contiguous layer intervals within each legal segment."""
    rules, selected = [], []
    i = 0
    while i < len(stages):
        end = i + 1
        while end < len(stages) and stages[end] == stages[i]:
            end += 1
        options = ("keep", *range(1, end-i+1))
        if operators.get(i):
            options += ("operator",)
        mode = yield from _choose(table.column("storage", ("checkpoint", i), options))
        if mode == "operator":
            for node in operators[i]:
                enabled = yield from _choose(table.column("storage", ("operator",i,node),
                                                          (False,True)))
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
            leader = rs.leaders[source]
            ref = value, producer.rank
            if ref not in result or value == producer.outputs[name].value:
                result[ref] = (producer.layer, producer.rank, source[0], name,
                               producer.phase == "forward" and producer.node.replay.allowed)
            if producer.phase == "forward":
                todo.extend(rs.entries[leader].external)
    return tuple(sorted(result.values(),key=sort_key))


def strategies(table, targets, modes):
    """One field per physical copy, independent of its number of readers."""
    chosen = []
    seen = set()
    for layer,rank,node,port,replayable in targets:
        key = ("copy",layer,rank,node,port)
        if key in seen:
            continue
        seen.add(key)
        legal = tuple(m for m in modes if replayable or m != "replay")
        mode = yield from _choose(table.column("storage", key, legal))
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
        weights[name] = yield from _choose(table.column("storage", ("weight",name),
                                                       ("keep","reshard")))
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
        policy["keep_shared"] = yield from _choose(table.column("storage", "keep_shared",
                                                               (False,True)))
    return policy


def split_identity(base):
    if base.fixed:
        return base.fingerprint
    # Actual expanded/storage graph, placement, group layout and runtime options.
    # Policy syntax (including layer vs group of size one) does not distinguish plans.
    ignore = {"policy","policies","locked","layouts","algorithms","implementations"}
    active = {k:v for k,v in base.training.items() if k not in ignore}
    return digest((base.task,active,base.ranks,base.messages,base.storage,base.exchanges,base.order))


class CandidateSpace:
    def __init__(self, prepared, limits, compiler):
        self.prepared = prepared
        self.graph = prepared.graph
        self.compiler = compiler
        self.limits = freeze(limits)
        self.n = len(prepared.machine.devices)
        self.batch = prepared.task["global_batch"]
        self.layers = max((node.layer or 0 for node in self.graph.calls), default=0)+1
        self.catalog = prepared.catalog.scheduling
        self.table = DecisionTable(prepared.snapshot.constraints, limits)
        self._placement = {}
        self.restrictions = freeze(dict(snapshot=prepared.snapshot.constraints, supplied=limits,
                                        catalog=self.catalog))
        self.defaults = dict(limits.get("fixed", {}))
        self.domains = limits.get("device_domains", _domains(prepared.machine))
        self.waves = limits.get("dynamic",self.catalog.get("dynamic",()))
        self._validate()

    def _validate(self):
        supported = {"locks","domains","training","schedule","streams","k","full","fixed",
                     "device_domains","forbidden_cuts","dynamic","expert_layers","tables",
                     "unequal_experts","traffic","mappings","policies","hints"}
        unknown = set(self.limits)-supported
        if unknown:
            raise InputError("unknown", "constraints", sorted(unknown), sorted(supported))
        table = self.table
        names = {"P","virtual","T","SP","C","D","b","M","dynamic","F","R","U","E","J",
                 "K","N","G","policy","pipeline","distance","fetch_position","delay_dw",
                 "pools","inflight","keep_shared","gradients","formats","cp","cp_factors",
                 "kv_mode","kv_inverse","kv_source","positions"}
        for key in (*table.locks,*table.domains):
            if isinstance(key,str) and key not in names:
                raise InputError("unknown","decision",key,sorted(names))
        for key in sorted(set(self.defaults).intersection(names)):
            if key in table.locks and table.locks[key] != self.defaults[key]:
                raise InputError("conflict",key,self.defaults[key],table.locks[key])
            table.locks[key] = self.defaults[key]
        allowed = set(factors(self.n))
        checks = dict(P=tuple(i for i in allowed if i <= self.layers), T=allowed,
                      C=allowed, D=allowed, F=allowed, R=allowed, U=allowed, E=allowed,
                      J=allowed, K=allowed, b=factors(self.batch), M=factors(self.batch))
        for key, domain in checks.items():
            narrowed = table.domains.get(key, domain)
            if (not set(narrowed).intersection(domain) or
                key in table.locks and table.locks[key] not in domain):
                raise InputError("conflict", key, table.locks.get(key, narrowed), sorted(domain))
        if "schedule" in self.limits and "training" not in self.limits:
            raise InputError("missing", "training", required="complete outer for schedule")
        if "training" in self.limits:
            training = self.limits["training"]
            fixed = dict(training)
            fixed.setdefault("G",self.batch)
            fixed.setdefault("layers",self.layers)
            try:
                mesh = Mesh.build(fixed, self.graph.routers)
                fixed.update(mesh.dims)
            except Incompatible:
                # Preserve the compiler's located rejection for an intrinsically bad split.
                pass
            fixed.setdefault("SP",False)
            fixed.setdefault("virtual",1)
            for key in sorted(set(table.locks)|set(table.domains),key=sort_key):
                if key in fixed and not self.table.permits(key,fixed[key]):
                    raise InputError("conflict",str(key),fixed[key],
                                     table.locks.get(key,table.domains.get(key)))
        for key,value in (("G",self.batch),("N",self.n)):
            for source in (self.limits.get("training",{}), self.defaults, table.locks):
                if source.get(key,value) != value:
                    raise InputError("conflict",key,source[key],value)

        if "training" not in self.limits and not self.waves and not self._any_mesh():
            raise InputError("conflict","mesh",dict(table.locks),
                             "N=P*D*C*T, G=D*b*M, F*R=D*C, nonempty segments")
        stream_limits = self.limits.get("streams",{})
        locks = stream_limits.get("locks",{})
        if "schedule" in self.limits and stream_limits:
            raise InputError("conflict","streams",stream_limits,"complete schedule already fixed")
        for rank,n in locks.get("counts",{}).items():
            if type(rank) is not int or not 0<=rank<self.n:
                raise InputError("rank","streams.counts",rank,self.n)
            try:
                high = len(Device.from_machine(self.prepared.machine,rank).streams)
            except Incompatible:
                continue
            if type(n) is not int or n < 0 or n > high:
                raise InputError("conflict","streams.counts",n,(0,high))

    def _any_mesh(self):
        permits = self.table.permits
        width = max(map(len, self.domains), default=1)

        def pairs(size, first, second):
            for factor in factors(size):
                if permits(first, factor) and permits(second, size // factor):
                    yield factor

        for p in factors(self.n):
            if not permits("P", p) or not any(permits("virtual", v) for v in range(1, self.layers//p+1)):
                continue
            for t in factors(self.n//p):
                if t > width or not permits("T", t):
                    continue
                if not permits("SP", False) and not (t > 1 and permits("SP", True)):
                    continue
                size = self.n // (p*t)
                if any(pairs(size, "F", "R")):
                    for d in pairs(size, "D", "C"):
                        if not self.batch % d and any(pairs(self.batch // d, "b", "M")):
                            return True
        return False

    def _mesh(self):
        table = self.table
        n, batch, layers = self.n, self.batch, self.layers
        p = yield from _choose(table.column("device","P",(i for i in factors(n) if i<=layers)))
        v = yield from _choose(table.column("device","virtual",range(1,layers//p+1)))
        legal = tuple(i for i in range(1,layers) if i not in self.limits.get("forbidden_cuts",()))
        borders = yield from cuts(table, p*v, legal)
        cfg = dict(self.defaults, N=n, G=batch, layers=layers, P=p, virtual=v, cuts=borders,
                   domains=self.domains)
        width = max(map(len,self.domains), default=1)
        cfg.update((yield from ordinary(table,n,batch,p,width,self.waves)))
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
            if type(count) is not int or count <= 0:
                raise InputError("expert_count", "expert_layers", layer)
            routed[layer] = count
        if routed:
            cfg.setdefault("experts", routed)
        unequal = self.limits.get("unequal_experts", False)
        cfg.update((yield from parameters(table,cfg,routed,width,unequal)))
        if specs:
            cfg["tables"] = yield from table_choices(table,n//p,specs)
        if n == 1 and "mappings" not in self.limits:
            return bind_tables(cfg,specs)
        key = digest(cfg)
        if key not in self._placement:
            flows = self.limits.get("traffic")
            if flows is None:
                logical = dict(cfg,domains=(tuple(range(n)),))
                flows = logical_traffic(self.prepared,bind_tables(logical,specs))
            self._placement[key] = Placement(n, flows, self.prepared.machine)
        groups = []
        for size in (cfg["T"],cfg.get("U",1)):
            if size > 1:
                groups.extend((range(i,i+size), self.domains) for i in range(0,n,size))
        cfg["mapping"] = yield from place(table,self._placement[key],groups,
                                          self.limits.get("mappings"))
        return bind_tables(cfg,specs)

    def generate(self):
        if "training" in self.limits:
            return self.limits["training"]
        cfg = yield from self._mesh()
        graph = self.graph
        table = self.table
        for key in ("cp","cp_factors","positions","kv_mode","kv_inverse","kv_source",
                    "gradients","formats"):
            if key in self.catalog:
                cfg[key] = yield from _choose(table.column("communication",key,self.catalog[key]))
            elif key in table.domains or key in table.locks:
                if key not in self.defaults:
                    raise Incompatible("missing_implementation",key,pending=True)
        policies = self.limits.get("policies", self.catalog.get("policies"))
        if policies is None:
            policies = table.domains.get("policy")
        if "policy" in table.locks and policies is None:
            policies = (table.locks["policy"],)
        if policies:
            # Common expansion scope is independent of the checkpoint location.
            weights = {p.get("weight","keep") for p in policies}
            if len(weights)==1:
                cfg["policy"] = dict(weight=next(iter(weights)))
        # Resolve all already applicable rules. Revisit communication after policy selection.
        preview = yield from resolve(self.compiler,graph,cfg,table)
        if isinstance(preview,Failure):
            return preview
        cfg = dict(preview.training)
        if policies is not None:
            policy = yield from _choose(table.column("storage", "policy", policies))
        else:
            policy = yield from checkpoint(table, preview.recovery, self.prepared.catalog)
        for key in ("pipeline","distance","fetch_position","delay_dw","pools","inflight"):
            domain = self.catalog.get(key)
            if domain is None:
                if key in table.domains or key in table.locks:
                    raise Incompatible("missing_implementation",key,pending=True)
                continue
            value = yield from _choose(table.column("storage",key,domain))
            if key in ("pipeline","pools","inflight"):
                cfg[key] = value
            else:
                cfg["schedule"] = dict(cfg.get("schedule",{}), **{key:value})
        final = yield from repreview(self.compiler,graph,cfg,policy,table)
        return final if isinstance(final,Failure) else final.training
