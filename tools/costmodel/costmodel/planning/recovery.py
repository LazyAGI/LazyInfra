"""Kernel-specific external reads and per-materialization recovery, before lowering."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace

from ..common.contracts import MaterializationId, Record, digest, freeze, require, sort_key
from .exchange import ordered
from .layout import Demand, choose, selection


@dataclass(frozen=True)
class Restoration(Record):
    target: tuple
    inputs: tuple
    stage: str
    equivalence: object


@dataclass(frozen=True)
class ReadSet(Record):
    implementation: Mapping
    covered: tuple
    external: tuple
    internal: tuple
    visible: tuple
    forced: tuple


@dataclass(frozen=True)
class ReadSets(Record):
    entries: Mapping
    leaders: Mapping
    source: str
    fingerprint: str


def _port(key, name):
    if isinstance(name,tuple):
        node,port = name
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

    def requirements(self, sharded, implementations=None):
        s = sharded
        impls = freeze(implementations or {})
        entries, leaders = {}, {}
        needed = {ref for demand in s.terminal for ref in demand.sources}
        for key,local in reversed(tuple(s.calls.items())):
            if key in leaders:
                continue
            options = s.catalog.kernels(local,local.device)
            choice = selection(impls,local.node,local.rank)
            impl = choose(s.catalog,options,choice,local.node,"kernel")
            model = self.models.get((impl["id"],impl["version"]),KernelModel())
            spec = model.requirements(local,impl)
            covered = tuple((i,*key[1:]) for i in impl.get("covers",(key[0],)))
            require(covered and covered[-1]==key and tuple(sorted(set(covered)))==covered,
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
            visible = [p for p in entry.visible if p not in hidden and (p not in optional or p in needed)]
            entries[key] = replace(entry,visible=visible)
        return ReadSets(entries,leaders,s.source,digest(s))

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


@dataclass(frozen=True)
class Transfer(Record):
    demand: Demand
    sources: tuple
    result: MaterializationId


@dataclass(frozen=True)
class RecoveryCall(Record):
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


@dataclass(frozen=True)
class RecoveryPlan(Record):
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


def _groups(mesh,policy):
    size = len(mesh.stages)
    assigned = {}
    default = policy.get("mode","keep")
    rules = [dict(mode=default,size=policy.get("size",1),
                  layers=policy.get("layers",tuple(range(size))))] if default!="keep" else []
    rules.extend(policy.get("ranges",()))
    for index,rule in enumerate(rules):
        mode = rule["mode"]
        require(mode in ("keep","group","layer","operator"),"mode","remat",mode)
        extent = rule.get("size",1) if mode=="group" else 1
        require(type(extent) is int and extent>0,"group_size","remat",extent)
        layers = rule.get("layers",tuple(range(*rule.get("interval",(0,size)))))
        for layer in layers:
            require(0<=layer<size,"layer","remat",layer)
            prior = assigned.get(layer)
            specificity = size+1 if index==0 and default!="keep" else len(layers)
            value = specificity,mode,extent,index
            if prior and prior[0]==specificity:
                require(prior[1:3]==value[1:3],"strategy_conflict",layer,(prior[1:3],value[1:3]))
            elif not prior or specificity<prior[0]:
                assigned[layer] = value
    groups = []
    for i in range(size):
        rule = assigned.get(i)
        if not rule or rule[1]=="keep":
            continue
        if (groups and groups[-1][1]==i and i-groups[-1][0]<rule[2] and
                mesh.stages[i]==mesh.stages[i-1] and assigned[i-1]==rule):
            groups[-1] = (groups[-1][0],i+1)
        else:
            groups.append((i,i+1))
    return tuple(groups),{i:assigned[i][1] for i in assigned}


def recover(sharded, read_sets, policy):
    require(read_sets.fingerprint == digest(sharded), "version", "read_sets")
    return _Rewrite(sharded, read_sets, freeze(policy or {})).build()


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
        self.replaying = set()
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
        for spec in self.policy.get("copies",()):
            matches = [(key, port) for entry in self.rs.entries.values() for key, port in entry.external
                       if key[0] == spec["reader"] and port == spec["input"]]
            require(matches,"strategy_target","copies",spec)
            for match in matches:
                require(match not in self.copies, "strategy_conflict", match)
            self.copies.update(matches)
        for spec in self.policy.get("values",()):
            mode = spec["mode"]
            require(mode in ("keep","offload","replay","discard"),"mode","value",mode)
            matched = False
            for key,c in self.s.calls.items():
                if key[0]!=spec["node"] or "rank" in spec and c.rank!=spec["rank"]:
                    continue
                for p in c.outputs:
                    if "port" in spec and spec["port"]!=p:
                        continue
                    matched = True
                    leader = self.rs.leaders[key]
                    require((key,p) in self.rs.entries[leader].visible or mode=="discard",
                            "hidden_output",(key,p))
                    base = self._base((key,p))
                    priority = int("rank" in spec)*2 + int("port" in spec)
                    earlier = self.overrides.get(base)
                    if earlier and priority==earlier[0]:
                        require(earlier[1]==mode,"strategy_conflict",(key,p),(earlier[1],mode))
                    elif not earlier or priority>earlier[0]:
                        self.overrides[base] = (priority,mode)
            require(matched,"strategy_target","values",spec)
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
                    external = (producer.layer not in group_range(group) or producer.phase=="source")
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
        if ref in self.checkpoints or producer.layer not in group_range(group):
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
        key = demand.kind,materials,demand.target[-1],demand.block.shard,scope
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
        if (leader,group) not in self.instances:
            require((leader,group) not in self.replaying,"no_recovery",ref,"cycle")
            self.replaying.add((leader,group))
            self.emit(leader,group,True)
            self.replaying.remove((leader,group))
        return self.instances[leader,group][ref]

    def bind(self,key,port,group,replay):
        local = self.s.calls[key]
        reverse = local.phase=="backward" or replay
        materials = []
        for ref in local.sources[port]:
            producer = self.s.calls[ref[0]]
            if reverse and (producer.phase=="forward" or producer.node.traits.get("per_wave")):
                materials.append(self.retrieve(ref,group))
            else:
                materials.append(self.originals[ref])
        demand = local.demands.get(port)
        if (key,port) in self.copies:
            if demand is not None:
                materials = [self.transfer(demand,tuple(materials),"receive",(local.wave,group))]
            duplicate = Demand("Copy","identity",(local.rank,),local.sources[port],key,port,
                               local.inputs[port])
            return self.transfer(duplicate,tuple(materials),"copy",(key,port,group))
        if demand is None and len(materials)==1:
            return materials[0]
        if demand is None:
            demand = Demand("Accumulate","identity",(local.rank,),local.sources[port],
                            key,port,local.inputs[port])
        purpose = "receive"
        scope = (local.wave,group if reverse else ())
        if demand.kind=="Expand":
            name = local.inputs[port].parameter
            method = self.policy.get("weights",{}).get(name,self.policy.get("weight","keep"))
            require(method in ("keep","reshard"),"strategy_conflict",name,method)
            scope = () if method=="keep" else (local.wave,"backward" if reverse else "forward")
            purpose = "expand"
        elif demand.kind in ("Context","P2P") and self.policy.get("keep_shared",False):
            scope = (local.wave,)
        return self.transfer(demand,tuple(materials),purpose,scope)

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
        versions = [self.s.calls[key].outputs[p].shard.version for key,p in writes]
        random = tuple((v.sequence,v.attempt,v.positions,v.parameter_version,v.random_state) for v in versions)
        route = tuple(v.route for v in versions)
        self.calls.append(RecoveryCall(leader,group,purpose,reads,writes,random,route,restore,suppress,after))

    def build(self):
        order = self.rs.entries
        if len(order) != len(self.rs.leaders):
            # Contracting a region can move an earlier reader after the fused launch.
            order = ordered({key: {self.rs.leaders[src] for member, port in entry.external
                                   for src, _ in self.s.calls[member].sources[port]}
                             for key, entry in order.items()})
        for key in order:
            call = self.s.calls[key]
            group = self.per_layer.get(call.layer,()) if call.phase=="backward" else ()
            self.emit(key,group,False)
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


def group_range(group):
    return range(*group) if group else ()
