"""Kernel-specific external reads and per-materialization recovery, before lowering."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from functools import cached_property
from itertools import batched, groupby
from math import prod

from ..common.contracts import MaterializationId, FrozenRecord, freeze, require, sort_key
from ..common.encoding import contiguous_strides
from .exchange import ordered
from .layout import Demand, choose, covers, parameter_storage, selection


class Restoration(FrozenRecord):
    target: tuple
    inputs: tuple
    stage: str
    equivalence: object


class ReadSet(FrozenRecord):
    implementation: Mapping
    covered: tuple
    external: tuple
    internal: tuple
    visible: tuple
    forced: tuple


class ReadSets(FrozenRecord):
    entries: Mapping
    leaders: Mapping
    source: str
    fingerprint: str


def _port(key, name):
    if isinstance(name,tuple):
        node,port = name
        require(type(node) is int, "fusion_scope", key, name)
        return (node,*key[1:]),port
    return key,name


class KernelModel:
    def requirements(self,local,impl):
        internal = []
        declared = impl.get("internal",{})
        for name,spec in declared.items():
            where = (local.key,name)
            require(name in local.inputs and spec.get("stage") and spec.get("equivalence"),
                    "equivalence",where)
            refs = tuple(spec.get("inputs",()))
            require(refs and all(i in local.inputs and i not in declared for i in refs),
                    "restore_input",where,refs)
            internal.append(Restoration(where,tuple((local.key,i) for i in refs),
                                        spec["stage"],spec["equivalence"]))
        reads = [(local.key,i) for i in local.inputs if i not in declared]
        visible = [(local.key,i) for i in local.outputs]
        forced = tuple(_port(local.key,i) for i in impl.get("force",()))
        return ReadSet(impl,(local.key,),reads,internal,visible,forced)


class KernelPlanner:
    def __init__(self,models=None):
        self.models = models or {}
        self.default = KernelModel()

    def requirements(self, sharded, implementations=None):
        s = sharded
        impls = freeze(implementations or {})
        entries, leaders = {}, {}
        needed = {ref for demand in s.terminal for ref in demand.sources}
        for key,local in reversed(tuple(s.calls.items())):
            if key in leaders:
                continue
            options = local.kernels(s.catalog)
            choice = selection(impls,local.node,local.rank)
            impl = choose(s.catalog,options,choice,local.node,"kernel")
            model = self.models.get((impl["id"],impl["version"]),self.default)
            spec = model.requirements(local,impl)
            covered = tuple((i,*key[1:]) for i in impl.get("covers",(key[0],)))
            require(covered and all(type(m[0]) is int for m in covered) and covered[-1]==key
                    and tuple(sorted(set(covered)))==covered,
                    "fusion_scope",key,covered)
            require(all(m in s.calls and m not in leaders for m in covered), "fusion_scope", key)
            leaders.update(dict.fromkeys(covered, key))
            entries[key] = self._fuse(s, local, spec, covered) if len(covered) > 1 else spec
            needed.update(spec.forced)
            for member,port in entries[key].external:
                needed.update(s.calls[member].sources[port])
        for key,entry in entries.items():
            hidden = {_port(key, i) for i in entry.implementation.get("hide", ())}
            optional = {_port(key, i) for i in entry.implementation.get("optional", ())}
            exports = optional | set(entry.forced)
            require((hidden | exports).issubset(entry.visible), "hidden_output", key)
            # Non-leader results must be exported explicitly by the fused kernel.
            hidden.update(p for p in entry.visible if p[0] != key and p not in exports)
            missing = hidden & needed
            require(not missing,"hidden_output",key,tuple(sorted(missing,key=sort_key)))
            if hidden or optional:
                visible = [p for p in entry.visible if p not in hidden and (p not in optional or p in needed)]
                if len(visible) != len(entry.visible):
                    entries[key] = replace(entry, visible=visible)
        return ReadSets(entries,leaders,s.source,s.fingerprint)

    @staticmethod
    def _fuse(s, local, spec, covered):
        key, meta, impl = local.key, s.graph.metadata, spec.implementation
        require(impl.get("equivalence") and impl.get("key", {}).get("fusion", True),
                "equivalence", key)
        reads, outputs = [], []
        for member in covered:
            call = s.calls[member]
            node = call.node
            require((call.stage, call.phase) == (local.stage, local.phase), "fusion_scope", key, member)
            require(not node.has_effects and not node.traits.get("alias") and not node.traits.get("control")
                    and not any(b.value in s.graph.values.aliases for b in call.outputs.values()),
                    "equivalence", key, member)
            require(not meta.get("precision_policy") and
                    (node.forward or node.id) not in meta.get("precision_instances", {}),
                    "fusion_precision", key, member)
            for port, deps in call.sources.items():
                if member == key and (member, port) not in spec.external:
                    continue
                if any(origin in covered for origin, _ in deps):
                    require(len(deps) == 1 and port not in call.demands, "fusion_scope", key, port)
                    origin, label = deps[0]
                    require(s.calls[origin].outputs[label].shard.version == call.inputs[port].shard.version,
                            "version", key, port)
                else:
                    reads.append((member, port))
            outputs.extend((member, port) for port in call.outputs)
        return replace(spec, covered=covered, external=reads, visible=outputs)


class Transfer(FrozenRecord):
    demand: Demand
    sources: tuple
    result: MaterializationId


class RecoveryCall(FrozenRecord):
    local: tuple
    group: tuple
    purpose: str
    reads: Mapping
    writes: Mapping
    random_key: object
    route_key: object
    restore: tuple
    suppress: tuple
    after: tuple


class RecoveryPlan(FrozenRecord):
    sharded: object
    read_sets: ReadSets
    groups: tuple
    checkpoints: tuple
    retained: tuple
    calls: tuple
    transfers: tuple
    readers: Mapping
    source: str
    schema: str = "D04.v1"

    @cached_property
    def views(self):
        """Element offset and strides on the storage actually bound to each use."""
        graph = self.sharded.graph
        tensors = graph.metadata.get("tensors", {})
        aliases = graph.values.aliases
        views = {}
        for call in self.calls:
            for ref, material in call.reads.items():
                key, port = ref
                block = self.sharded.calls[key].inputs[port]
                source = material.shard.indices
                if source != block.indices and covers(source, block.indices):
                    layout = views.get((material, None))
                    views[material, ref] = _slice(source, block.indices, layout, ref)
            for material in call.writes.values():
                value = material.shard.version.value
                if value not in aliases and value not in tensors:
                    continue
                shape = tuple(i.extent for i in material.shard.indices)
                slot = graph.metadata.get("state_slots", {}).get(value)
                parameter = getattr(getattr(graph.values[value], "spec", None), "parameter", None)
                if parameter:
                    name = parameter.name
                    rank = self.sharded.calls[call.local].rank
                    layout = self.sharded.parameters[name, rank]
                    fmt = self.sharded.mesh.config.get("formats", {}).get(name, {}).get("store")
                    source = parameter_storage(graph, value, layout, fmt)
                    if source:
                        views[material, None] = source["offset"], source["stride"]
                elif slot:
                    if "write" not in slot:
                        views[material, None] = slot["offset"], slot["stride"]
                    elif call.reads:
                        previous = next(v for (_, port), v in call.reads.items() if port == "previous")
                        if layout := views.get((previous, None)):
                            views[material, None] = layout
                elif value in aliases:
                    parent = aliases[value]
                    ref = next((k for k,m in call.reads.items() if m.shard.version.value == parent), None)
                    require(ref is not None, "alias", call.local, parent)
                    base = call.reads[ref]
                    parent_shape = self.sharded.calls[ref[0]].inputs[ref[1]].physical
                    layout = views.get((base, ref)) or views.get((base, None)) or (0, contiguous_strides(parent_shape))
                    views[material, None] = _alias(graph.producer(value), value.port, layout, parent_shape,
                                                   tensors.get(parent), shape)
                else:
                    tensor = tensors[value]
                    if tensor["stride"] != contiguous_strides(tensor["shape"]):
                        views[material, None] = (0, _dense_strides(tensor, shape, value))
        return freeze(views)

    def view(self, material, ref=None):
        return self.views.get((material, ref)) or self.views.get((material, None))


def _slice(source, target, layout, ref):
    """A direct subregion uses the producer's pitches, even for a padded consumer."""
    offset, steps = layout or (0, contiguous_strides(tuple(i.extent for i in source)))
    result = list(steps)
    for i, (parent, child) in enumerate(zip(source, target, strict=True)):
        if parent == child or not child.valid:
            continue
        start = parent.inverse(next(iter(child)))
        offset += steps[i] * start
        if child.valid > 1:
            if len(parent.runs) == len(child.runs) == 1:
                stride = child.runs[0][2] // parent.runs[0][2]
            else:
                positions = (parent.inverse(value) for value in child)
                next(positions)
                stride = next(positions) - start
                require(stride > 0 and all(pos == start + n*stride for n,pos in enumerate(positions, 2)),
                        "stride", ref, pending=True)
            result[i] *= stride
    return offset, tuple(result)


def _dense_strides(tensor, shape, value):
    """Keep the physical axis order of a freshly allocated, dense tensor."""
    captured = tensor["shape"]
    strides = tensor["stride"]
    if shape == captured:
        return strides
    result = [0] * len(shape)
    global_step = local_step = 1
    for axis in sorted(range(len(shape)), key=lambda i: (strides[i], captured[i])):
        require(captured[axis] <= 1 or strides[axis] == global_step, "stride", value, strides, pending=True)
        result[axis] = local_step
        global_step *= max(captured[axis], 1)
        local_step *= max(shape[axis], 1)
    return tuple(result)


def _alias(node, port, layout, parent_shape, captured, shape):
    """Compose the view with the local input, including a materialized copy."""
    start, strides = layout
    view = node.attrs.get("views", {}).get(port, node.attrs)
    offset = view.get("offset", node.attrs.get("index", 0))
    steps = view.get("strides") or contiguous_strides(shape)
    if captured and (strides != captured["stride"] or parent_shape != captured["shape"]):
        target = node.attrs.get("target")
        original = captured["stride"]
        if target == "aten.t.default":
            steps = strides[::-1]
        elif target == "aten.detach.default":
            steps = strides
        elif target == "aten.expand.default":
            aligned = (0,) * (len(shape)-len(strides)) + strides
            steps = tuple(s if step else 0 for s, step in zip(aligned, steps, strict=True))
        elif target in ("aten.split.Tensor", "aten.slice.Tensor"):
            steps = tuple(s * (step // old) if old else 0
                          for s, step, old in zip(strides, steps, original, strict=True))
            if offset:
                axis = next((i for i, old in enumerate(original)
                             if old and (shape[i] != parent_shape[i] or steps[i] != strides[i])), None)
                require(axis is not None and offset % original[axis] == 0, "stride", node.id, pending=True)
                offset = offset // original[axis] * strides[axis]
        elif strides == contiguous_strides(parent_shape) and prod(parent_shape) == prod(shape):
            steps = contiguous_strides(shape)
        else:
            require(strides == original, "stride", node.id, strides, original, pending=True)
    return start + offset, steps


def _groups(mesh,policy):
    size = len(mesh.stages)
    assigned = {}
    for index, rule in enumerate((policy, *policy.get("ranges", ()))):
        mode = rule["mode"] if index else rule.get("mode", "keep")
        if index == 0 and mode == "keep":
            continue
        require(mode in ("keep","group","layer","operator"),"mode","remat",mode)
        extent = rule.get("size",1) if mode=="group" else 1
        require(type(extent) is int and extent>0,"group_size","remat",extent)
        layers = rule.get("layers")
        if layers is None:
            interval = rule.get("interval", (0, size))
            require(1 <= len(interval) <= 3 and all(type(i) is int for i in interval)
                    and (len(interval) < 3 or interval[2]), "layer", "remat", interval)
            layers = range(*interval)
            require(layers and min(layers[0], layers[-1]) >= 0 and max(layers[0], layers[-1]) < size,
                    "layer", "remat", interval)
        else:
            require(all(type(i) is int and 0 <= i < size for i in layers)
                    and len(set(layers)) == len(layers), "layer", "remat", layers)
        for layer in layers:
            prior = assigned.get(layer)
            specificity = size+1 if index == 0 else len(layers)
            value = specificity,mode,extent,index
            if prior and prior[0]==specificity:
                require(prior[1:3]==value[1:3],"strategy_conflict",layer,(prior[1:3],value[1:3]))
            elif not prior or specificity<prior[0]:
                assigned[layer] = value
    groups = []
    for (rule, stage), region in groupby(range(size), lambda i: (assigned.get(i), mesh.stages[i])):
        if rule and rule[1] != "keep":
            groups.extend((chunk[0], chunk[-1] + 1) for chunk in batched(region, rule[2]))
    return tuple(groups),{i:assigned[i][1] for i in assigned}


def recover(sharded, read_sets, policy):
    require(read_sets.fingerprint == sharded.fingerprint, "version", "read_sets")
    policy = freeze(policy or {})
    for flag in ("entire_groups", "keep_shared"):
        require(type(policy.get(flag, False)) is bool, "mode", flag)
    ops = policy.get("operators", ())
    require(isinstance(ops, tuple) and all(type(i) in (int, str) for i in ops), "strategy_target", "operators")
    return _Rewrite(sharded, read_sets, policy).build()


class _Rewrite:
    def __init__(self,sharded,read_sets,policy):
        self.s,self.rs,self.policy = sharded,read_sets,policy
        self.groups,self.modes = _groups(sharded.mesh,policy)
        self.per_layer = {i:g for g in self.groups for i in range(*g)}
        self.overrides = {}
        self.copies = set()
        self.originals = {}
        self.instances = {}
        self.readers = defaultdict(list)
        self.transfers = []
        self.calls = []
        self.retained = set()
        self.checkpoints = set()
        self.memo = {}
        self.ordinals = defaultdict(int)
        self._strategies()

    def _base(self,ref):
        key,port = ref
        value = self.s.calls[key].outputs[port].value
        aliases = self.s.graph.values.aliases
        while value in aliases:
            value = aliases[value]
        return value,key[1:]

    def _strategies(self):
        copies = self.policy.get("copies", ())
        if copies:
            ports = defaultdict(list)
            for entry in self.rs.entries.values():
                for key, port in entry.external:
                    ports[key[0], port].append((key, port))
            for spec in copies:
                matches = ports.get((spec["reader"], spec["input"]))
                require(type(spec["reader"]) is int and matches, "strategy_target", "copies", spec)
                require(self.copies.isdisjoint(matches), "strategy_conflict", matches[0])
                self.copies.update(matches)
        values = self.policy.get("values", ())
        targets = defaultdict(list)
        if values:
            for key in self.s.calls:
                targets[key[0]].append(key)
        for spec in values:
            mode = spec["mode"]
            require(mode in ("keep","offload","replay","discard"),"mode","value",mode)
            require(type(spec["node"]) is int and type(spec.get("rank", 0)) is int, "strategy_target", "values", spec)
            matches = [(key, port) for key in targets[spec["node"]] if key[-1] == spec.get("rank", key[-1])
                       for port in self.s.calls[key].outputs if port == spec.get("port", port)]
            require(matches, "strategy_target", "values", spec)
            priority = "rank" in spec, "port" in spec
            for ref in matches:
                entry = self.rs.entries[self.rs.leaders[ref[0]]]
                require(ref in entry.visible or mode == "discard", "hidden_output", ref)
                base = self._base(ref)
                earlier = self.overrides.get(base)
                if earlier and priority == earlier[0]:
                    require(earlier[1] == mode, "strategy_conflict", ref, (earlier[1], mode))
                elif not earlier or priority > earlier[0]:
                    self.overrides[base] = priority, mode
        for entry in self.rs.entries.values():
            for key,p in entry.external:
                reader = self.s.calls[key]
                if reader.phase!="forward" or reader.layer not in self.per_layer:
                    continue
                group = self.per_layer[reader.layer]
                for ref in reader.sources[p]:
                    producer = self.s.calls[ref[0]]
                    if producer.node.traits.get("parameter") or reader.node.traits.get("supervised"):
                        continue
                    external = self.per_layer.get(producer.layer) != group or producer.phase == "source"
                    if self.modes[reader.layer]=="operator":
                        external = self.selected(reader) and not self.selected(producer)
                    if external:
                        self.checkpoints.add(ref)

    def selected(self,call):
        selected = self.policy.get("operators",())
        return call.node.id.index in selected or call.op in selected

    def strategy(self,ref,group):
        producer = self.s.calls[ref[0]]
        explicit = self.overrides.get(self._base(ref))
        if explicit:
            return explicit[1]
        # A source (e.g. labels read by the loss) has no forward producer to replay.
        if producer.phase == "source":
            return "keep"
        if self.per_layer.get(producer.layer) != group or (
                ref in self.checkpoints and not (self.policy.get("entire_groups") and producer.phase == "forward")):
            return "keep"
        if self.modes[producer.layer] == "operator" and not self.selected(producer):
            return "keep"
        return "replay"

    def new(self,block,purpose,domain="device"):
        key = block.shard,purpose,domain
        index = self.ordinals[key]
        self.ordinals[key] += 1
        return MaterializationId(block.shard,domain,purpose,index)

    def transfer(self,demand,materials,purpose,scope,domain="device"):
        key = demand.kind, demand.inverse, demand.members, materials, demand.target[-1], demand.block.shard, scope, domain
        if key in self.memo:
            return self.memo[key]
        result = self.new(demand.block,purpose,domain)
        for i,material in enumerate(materials):
            self.readers[material].append(("transfer",len(self.transfers),i))
        self.transfers.append(Transfer(replace(demand,scope=scope),materials,result))
        self.memo[key] = result
        return result

    def retrieve(self,ref,group):
        key,port = ref
        local = self.s.calls[key]
        original = self.originals[ref]
        mode = self.strategy(ref,group)
        if mode=="keep":
            self.retained.add(original)
            return original
        if mode=="offload":
            block = local.outputs[port]
            d = Demand("D2H","H2D",(local.rank,),(ref,),key,port,block)
            host = self.transfer(d,(original,),"offload",(),"host")
            return self.transfer(replace(d,kind="H2D",inverse="D2H"),(host,),"fetch",group)
        leader = self.rs.leaders[key]
        require(mode=="replay" and local.phase=="forward","no_recovery",ref,mode)
        if (leader, group) not in self.instances:
            self._replay(leader, group)
        require(self.instances[leader,group] is not None, "no_recovery", ref, "cycle")
        return self.instances[leader,group][ref]

    def _replay(self, leader, group):
        # Postorder preserves the read order and shares replayed ancestors.
        pending = [(leader, False)]
        while pending:
            key, ready = pending.pop()
            if ready:
                self.emit(key, group, True)
                continue
            if (key, group) in self.instances:
                require(self.instances[key, group] is not None, "no_recovery", key, "cycle")
                continue
            self.instances[key, group] = None
            pending.append((key, True))
            for reader, port in reversed(self.rs.entries[key].external):
                call = self.s.calls[reader]
                if port not in call.node.replay.restore:
                    for src in reversed(call.sources[port]):
                        if self.s.calls[src[0]].phase == "forward" and self.strategy(src, group) == "replay":
                            pending.append((self.rs.leaders[src[0]], False))

    def row_sum(self, demand, materials):
        # Share the completed value across all consumers, including the
        # backward when storage was retained. Recomputed partials have a
        # different materialization identity and need their own reduction.
        scope = ("rows", tuple((m.purpose, m.ordinal) for m in materials))
        by_rank = defaultdict(list)
        for material in materials:
            by_rank[material.shard.rank].append(material)
        require(by_rank.keys() == set(demand.members), "no_source", demand.target, tuple(by_rank), demand.members)
        origins = defaultdict(list)
        for ref in demand.sources:
            origins[ref[0][-1]].append(ref)
        partials = []
        for rank in demand.members:
            sources = tuple(by_rank[rank])
            if len(sources) == 1:
                partials.append(sources[0])
                continue
            block = demand.block
            if len(demand.members) > 1:
                shard = replace(sources[0].shard, version=block.shard.version)
                block = replace(block, shard=shard)
            key = (*demand.target[:2], rank)
            local = Demand("Accumulate", "identity", (rank,), origins[rank], key, demand.port, block)
            partials.append(self.transfer(local, sources, "accumulate", scope))
        if len(partials) == 1:
            return partials[0]
        return self.transfer(replace(demand, kind="AllReduce"), tuple(partials), "receive", scope)

    def bind(self,key,port,group,replay):
        local = self.s.calls[key]
        reverse = local.phase=="backward" or replay
        refs = local.sources[port]
        restore = replay and port in local.node.replay.restore
        materials = []
        for ref in refs:
            producer = self.s.calls[ref[0]]
            recover = reverse and not restore and (producer.phase == "forward" or (
                producer.node.traits.get("per_wave") and not producer.node.traits.get("state_source")))
            materials.append(self.retrieve(ref,group) if recover else self.originals[ref])
        if restore:
            self.retained.update(materials)
        demand = local.demands.get(port)
        copy = (key,port) in self.copies
        if demand and demand.kind == "RowSum":
            materials = [self.row_sum(demand, materials)]
            demand = None
        if copy and demand:
            materials = [self.transfer(demand,tuple(materials),"receive",(local.wave,group))]
        if copy or not demand:
            if not copy and len(materials)==1:
                return materials[0]
            kind = "Copy" if copy else "Accumulate"
            demand = Demand(kind,"identity",(local.rank,),refs,key,port,local.inputs[port])
        purpose = "receive"
        scope = (local.wave,group if reverse else ())
        if copy:
            purpose,scope = "copy",(key,port,group)
        elif demand.kind=="Expand":
            name = local.inputs[port].parameter
            method = self.policy.get("weights",{}).get(name,self.policy.get("weight","keep"))
            require(method in ("keep","reshard"),"strategy_conflict",name,method)
            scope = () if method=="keep" else (local.wave,"backward" if reverse else "forward")
            purpose = "expand"
        elif demand.kind in ("Context","P2P") and self.policy.get("keep_shared",False):
            scope = (local.wave,)
        return self.transfer(demand,tuple(materials),purpose,scope)

    def _draw_origin(self, local):
        """A replicated tensor draws once per invocation. Streams remain rank-local."""
        mesh = self.s.mesh
        instance, wave, rank = local.key
        if wave is None:
            return local.key

        def region(call):
            return tuple((name, block.shard.version, block.indices)
                         for name, block in call.outputs.items())

        identity = region(local)
        peers = mesh.group(rank, "CP", wave).members
        for peer in peers:
            for other in mesh.groups[peer, "TP"]:
                if other >= rank:
                    continue
                replica = self.s.calls.get((instance, wave, other))
                if replica and replica.stage == local.stage and region(replica) == identity:
                    rank = other
        return instance, wave, rank

    def emit(self,leader,group,replay):
        local = self.s.calls[leader]
        entry = self.rs.entries[leader]
        purpose = "replay" if replay else "original"
        restore,suppress,after = [],[],[]
        if replay:
            for key in entry.covered:
                member = self.s.calls[key]
                rule = member.node.replay
                require(rule.allowed and member.phase=="forward","no_recovery",key)
                for port in rule.restore:
                    require(port in member.inputs or port in member.outputs,"no_recovery",key,port)
                    restore.append((key,port))
                suppress.extend(rule.suppress)
            if suppress:
                after.append(self.originals[entry.visible[0]])
            if "trigger" in self.policy:
                index,port = self.policy["trigger"]
                ref = ((index,*leader[1:]),port)
                require(ref in self.originals,"no_recovery",leader,ref)
                after.append(self.originals[ref])
        reads = {p:self.bind(*p,group,replay) for p in entry.external}
        writes = {ref:self.new(self.s.calls[ref[0]].outputs[ref[1]],purpose) for ref in entry.visible}
        for p,material in reads.items():
            self.readers[material].append(("call",len(self.calls),p))
        if replay:
            self.instances[leader,group] = writes
        else:
            self.originals.update(writes)
        versions = [m.shard.version for m in writes.values()]
        draw = self._draw_origin(local) if local.node.traits.get("rng_stream") else leader
        random = tuple((v.sequence,v.attempt,v.positions,v.parameter_version,v.random_state,draw) for v in versions)
        route = tuple(v.route for v in versions)
        self.calls.append(RecoveryCall(leader,group,purpose,reads,writes,random,route,restore,suppress,after))

    def build(self):
        order = self.rs.entries
        if len(order) != len(self.rs.leaders) or any(
                source[0] >= key[0] for key, call in self.s.calls.items()
                for refs in call.sources.values() for source, _ in refs):
            # Contracting a region can move an earlier reader after the fused launch.
            order = ordered({key: {self.rs.leaders[src] for member, port in entry.external
                                   for src, _ in self.s.calls[member].sources[port]}
                             for key, entry in order.items()})
        pending = defaultdict(list)
        for key in order:
            call = self.s.calls[key]
            group = self.per_layer.get(call.layer, ())
            if group and self.policy.get("entire_groups"):
                chunk = group, call.wave, call.rank
                visible = self.rs.entries[key].visible
                if call.phase == "forward" and visible and not call.node.traits.get("state_commit"):
                    pending[chunk].append(visible[0])
                elif call.phase == "backward":
                    for ref in pending.pop(chunk, ()):
                        self.retrieve(ref, group)
            self.emit(key, group if call.phase == "backward" else (), False)
        for demand in self.s.terminal:
            require(all(ref in self.originals for ref in demand.sources),"hidden_output",demand.target)
            materials = tuple(self.originals[ref] for ref in demand.sources)
            self.transfer(demand,materials,"gradient",("terminal",))
        for ref in self.checkpoints:
            require(ref in self.originals,"hidden_output",ref)
            if self.strategy(ref,())=="keep":
                self.retained.add(self.originals[ref])
        return RecoveryPlan(self.s,self.rs,self.groups,tuple(sorted(self.checkpoints,key=sort_key)),
                            tuple(sorted(self.retained,key=sort_key)),self.calls,self.transfers,
                            self.readers,self.s.source)
