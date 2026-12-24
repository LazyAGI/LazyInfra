"""Immutable, rank-indexed base IR. Signals describe actual completion, not stream order."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Optional

from ..common.contracts import Incompatible, InstructionId, Record, SignalId, digest, freeze, require
from ..model.graph import MathWork
from .exchange import ordered
from .storage_plan import CostBuilder, OpCost, StoragePlanner
from .symbol_precision import enabled, lower_precision


@dataclass(frozen=True)
class InstructionTemplate(Record):
    id: InstructionId
    phase: str = "forward"
    wave: Optional[int] = 0
    stage: tuple = (0,0)
    kind: str = "compute"
    reads: Mapping = field(default_factory=dict)
    writes: Mapping = field(default_factory=dict)
    cost: OpCost = field(default_factory=OpCost)
    stages: tuple = ()
    requires: tuple = ()
    provides: tuple = ()
    allocate: tuple = ()
    release: tuple = ()
    attrs: Mapping = field(default_factory=dict)

    @property
    def predecessors(self):
        return tuple(dict.fromkeys(s.instruction for s in self.requires))


@dataclass(frozen=True)
class RankIR(Record):
    rank: int
    instructions: tuple


@dataclass(frozen=True)
class BasePlan(Record):
    task: str
    config: str
    ranks: Mapping
    messages: Mapping
    storage: object
    exchanges: object
    training: Mapping
    work: Mapping
    order: tuple
    source: str = "synthetic"
    schema: str = "D05.v1"

    @property
    def instructions(self):
        return freeze({t.id:t for rank in self.ranks.values() for t in rank.instructions})

    @property
    def fingerprint(self):
        return digest(self)


def complete(key):
    return SignalId(key,"done",key.block,"complete")


def _meta(local):
    return local.phase,local.wave,local.stage


class DependencyBuilder:
    def connect(self,recovery,kernels,exchanges,task,training):
        self.s = s = recovery.sharded
        self.ex = exchanges
        self.templates = {}
        self.producer = {}
        self.kernels = {}
        self.edges = defaultdict(dict)
        self.scratch = defaultdict(list)
        self.original = {}
        self.counts = Counter()
        self.offered = {}
        self.finished = {}
        self.arrivals = {}
        self.effects = {}
        self._kernels(recovery,kernels)
        for i, exchange in enumerate(exchanges.calls):
            self._exchange(i,exchange)
        self._dispatch()
        self._blocks()
        self._migrations()
        self._readers()
        linear = self._reader_order()
        if enabled(s.graph):
            lower_precision(self, recovery, linear)
        templates = {k:self.templates[k] for k in linear}
        storage = StoragePlanner().plan(recovery,templates,self.scratch)
        for before,after,sid in storage.aliases:
            self.edges[after][before] = "alias"
        order = self._reader_order()
        ranks = defaultdict(list)
        for key in order:
            template = self.templates[key]
            kernel = self.kernels.get(key)
            local = s.calls[kernel.local] if kernel else None
            cost = CostBuilder(s,template).measure(local,kernel,exchanges,storage)
            requires = tuple(complete(k) for k in self.edges[key])
            attrs = dict(template.attrs,edges=tuple(self.edges[key].values()))
            t = replace(template,cost=cost,requires=requires,attrs=attrs,
                        allocate=storage.acquire.get(key,()),release=storage.release.get(key,()))
            ranks[key.rank].append(t)
        records = {rank:RankIR(rank,seq) for rank,seq in ranks.items()}
        return BasePlan(task,digest((task,training)),records,{m.key:m for m in exchanges.messages},
                        storage,exchanges,training,s.graph.work,order,recovery.source)

    def _reader_order(self):
        # Linearize local readers consistently with the call cursor, without
        # publishing a completion edge that would forbid an earlier prefetch.
        hints = {}
        previous = {}
        kernels = tuple(self.kernels)
        for call in self.ex.calls:
            for rank,index in call.request.attributes.get("first_use",{}).items():
                key = kernels[index]
                lane = call.request.group,rank
                prior = previous.get(lane)
                if prior is not None and key != prior:
                    hints.setdefault(key,dict(self.edges[key]))[prior] = "first_use"
                previous[lane] = key
        return ordered({**self.edges,**hints} if hints else self.edges)

    def _add(self,rank,operation,purpose,meta,kind,layer=None,block=None,reads=None,writes=None,
             stages=(),attrs=None,work=None):
        phase,wave,stage = meta
        ident = InstructionId(rank,phase,layer,operation,self.counts[rank],block,purpose)
        self.counts[rank] += 1
        t = InstructionTemplate(ident,phase,wave,stage,kind,reads or {},writes or {},
                                OpCost(executedWork=work or MathWork()),stages,
                                provides=(complete(ident),),attrs=attrs or {})
        for material in t.writes.values():
            require(material not in self.producer,"duplicate_source",ident,material)
            self.producer[material] = ident
        self.templates[ident] = t
        self.edges[ident] = {}
        return ident

    def _kernels(self,recovery,kernels):
        for call,kp in zip(recovery.calls,kernels.plans):
            local = self.s.calls[call.local]
            impl = kp.implementation
            kind = "control" if impl.get("control") or kp.blocks else "compute"
            state = next((v.state for _,v in local.node.outputs.items() if hasattr(v,"state")),None)
            attrs = dict(local=call.local,covered=kp.covered,group=call.group,random_key=call.random_key,
                         route_key=call.route_key,suppress=call.suppress,restore=call.restore,
                         after=call.after,internal=kp.internal,implementation=(impl["id"],impl["version"]),
                         access=impl.get("access",{}),state=state,semantic=local.node.attrs,
                         schedule=impl.get("schedule",{}),expr=kp.expression)
            if local.op == "NormOverflow":
                attrs["norm_owners"] = tuple(n for n in local.node.attrs["owners"]
                    if (n,local.rank) in self.s.parameters and self.s.parameters[n,local.rank].norm_owner)
            if local.op=="Linear" and kp.emitted["m"] != kp.valid["m"]:
                attrs["emitted_rows"] = kp.emitted["m"]
            ident = self._add(local.rank,local.op,call.purpose,_meta(local),kind,local.layer,
                              reads=call.reads,writes=call.writes,stages=() if kp.blocks else kp.stages,
                              attrs=attrs)
            self.kernels[ident] = kp
            if kp.workspace:
                self.scratch[ident].append(("workspace",kp.workspace,()))
            if call.purpose == "original":
                for key in kp.covered:
                    self.original[key] = ident

    def _exchange(self,index,exchange):
        req = exchange.request
        s = self.s
        local = s.calls.get(req.attributes.get("target"))
        effect = req.attributes.get("effect")
        if effect is not None:
            local = next(c for c in s.calls.values() if c.node.id.index == effect)
        wave = req.attributes.get("wave",req.position[1])
        phase = local.phase if local else "backward" if req.purpose in (
            "gradient","replica","accumulate") else "forward"
        layer = local.layer if local else None
        if req.attributes.get("scope") and "backward" in req.attributes["scope"]:
            phase = "backward"
        kind = {"P2P":"p2p","D2H":"copy","H2D":"copy","Copy":"copy",
                "Accumulate":"compute","Finalize":"compute"}.get(req.kind,"collective")
        meta = {}
        attrs = dict(index=index,position=req.position,serial=exchange.serial,group=req.group,
                     protocol=req.kind,name=req.attributes.get("name"),inverse=req.inverse,
                     bitmap=exchange.union,skipped=exchange.skipped)
        offered, ends = {}, {}
        for rank in req.members:
            stage = s.mesh.coordinates[rank][0],local.stage[1] if local else 0
            meta[rank] = phase,wave,stage
            sources = {("input",j):v for j,v in enumerate(req.inputs) if v.shard.rank==rank}
            destinations = {("output",j):v for j,v in enumerate(req.outputs) if v.shard.rank==rank}
            command = "Pack" if req.kind in ("P2P","Direct") else "Submit"
            offered[rank] = self._add(rank,command,"submit",meta[rank],kind,layer,
                                      reads=sources,attrs=attrs)
            for prior in req.after:
                regional = self.finished[prior]
                deps = (regional[rank],) if rank in regional else tuple(regional.values())
                for dep in deps:
                    self.edges[offered[rank]][dep] = "communication"
            if effect is not None:
                origin = self.original[effect,None,rank]
                if req.purpose == "Publish":
                    item = self.templates[offered[rank]]
                    self.templates[offered[rank]] = replace(item,attrs=dict(
                        item.attrs,after=tuple(self.templates[origin].reads.values())))
                else:
                    self.edges[offered[rank]][origin] = "effect"
            extra = dict(attrs,normalized_shard=req.kind=="Finalize")
            op = "Unpack" if req.kind in ("P2P","Direct") else req.kind
            work = MathWork()
            if req.kind in ("Direct","ReduceScatter","Accumulate"):
                n = req.parts[req.members.index(rank)] if req.parts else req.size
                arity = len(req.members) if req.kind!="Accumulate" else len(sources)
                work = MathWork(counts={"reduce_bytes":max(0,arity-1)*n})
            end = self._add(rank,op,"complete",meta[rank],kind,layer,writes=destinations,
                            attrs=extra,work=work)
            self.edges[end][offered[rank]] = "communication"
            if req.kind == "Expand" and not destinations:
                self.scratch[offered[rank]].append(("idle_receive",req.size,(end,)))
            if req.kind in ("Accumulate","Finalize","Direct") or req.purpose=="gradient":
                self.scratch[offered[rank]].append(("accumulator",req.size,(end,)))
            ends[rank] = end
            if effect is not None:
                origin = self.original[effect,None,rank]
                if req.purpose == "Publish":
                    self.edges[origin][end] = "effect"
                else:
                    self.effects[origin] = end
        self.offered[req.position] = offered
        self.finished[req.position] = ends
        control = {}
        if exchange.control:
            for rank in req.members:
                key = self._add(rank,"Bitmap","control",meta[rank],"collective",layer,attrs=attrs)
                control[rank] = key
                for origin in req.attributes.get("demand_ready",{}).get(rank,()):
                    self.edges[key][self.original[origin]] = "dynamic"
                self.scratch[key].append(("bitmap",(len(exchange.union)+7)//8,(offered[rank],)))
        prior = {}
        for msg in (*exchange.control,*exchange.messages):
            k = msg.key
            src, dst = k.source,k.destination
            entry = control if k.kind=="bitmap" else offered
            exit_ = offered if k.kind=="bitmap" else ends
            service = exchange.rule.get("service")
            stages = ()
            if service:
                st = dict(service)
                st["key"] = dict(st.get("key",{}),size=msg.wire,path=msg.path,
                                 protocol=msg.protocol,channels=exchange.rule.get("channels",1))
                stages = (st,)
            info = dict(attrs,message=k)
            send = self._add(src,"Send","send",meta[src],kind,layer,k.block,attrs=info,stages=stages)
            edges = self.edges[send]
            for rank in (req.members if exchange.rule.get("barrier") else (src,dst)):
                edges[entry[rank]] = "submit"
            for before in msg.after:
                edges[self.arrivals[before]] = "block"
            if msg.credit:
                edges[self.arrivals[msg.credit]] = "credit"
            lane = k.group,src,dst,k.channel
            if lane in prior:
                edges[prior[lane]] = "channel"
            prior[lane] = send
            receive = self._add(dst,"Receive","receive",meta[dst],kind,layer,k.block,attrs=info,
                                work=MathWork(counts={"reduce_bytes":msg.payload} if msg.reduce else {}))
            self.edges[receive][send] = "arrival"
            self.arrivals[k] = receive
            self.edges[exit_[src]][send] = "safe"
            self.edges[exit_[dst]][receive] = "readable"
            self.scratch[send].append(("send",msg.wire,(receive,)))
            self.scratch[entry[dst]].append(("receive",msg.wire,(receive,exit_[dst])))
        for rank in req.members:
            if req.kind=="Direct":
                end = ends[rank]
                acc = self._add(rank,"LocalSum","reduce",meta[rank],"compute",layer,attrs=attrs)
                self.edges[acc][end] = "reduction"
                ends[rank] = acc
            if req.kind not in ("AllReduce","ReduceScatter") or not req.inputs:
                continue
            producer = s.graph.producer(req.inputs[0].shard.version.value)
            if producer.op=="Linear" and producer.inputs.get("bias") is not None:
                old = ends[rank]
                prior_end = self.templates[old]
                self.templates[old] = replace(prior_end,writes={})
                for material in prior_end.writes.values():
                    del self.producer[material]
                source = next(m for m in req.inputs if m.shard.rank==rank)
                parent = self.templates[self.producer[source]]
                bias = {p:m for p,m in parent.reads.items() if p[-1]=="bias"}
                self.templates[parent.id] = replace(parent,reads={p:m for p,m in parent.reads.items()
                                                                   if p not in bias})
                output = next(iter(prior_end.writes.values()))
                elements = 1
                for axis in output.shard.indices:
                    elements *= axis.valid
                add = self._add(rank,"Bias","post_reduce",meta[rank],"compute",layer,reads=bias,
                                writes=prior_end.writes,attrs=attrs,work=MathWork(counts={"add":elements}))
                self.edges[add][old] = "reduction"
                ends[rank] = add

    def _dispatch(self):
        """Connect each logical gate slot to the sender and the selected VJP kernel."""
        for pattern in self.s.mesh.config.get("patterns",()):
            weighting = pattern.statistics.get("weighting")
            if not weighting:
                continue
            wave = pattern.requests[0].position[1]
            positions = {req.purpose:req.position for req in pattern.requests}
            locations = defaultdict(dict)
            for (node,micro,rank),ident in self.original.items():
                if micro != wave:
                    continue
                op = self.s.calls[node,micro,rank].op
                if op in ("Combine","GateGrad","ExpertGrad","Dispatch","DispatchGrad"):
                    locations[op][rank] = ident
            active = defaultdict(list)
            for slot,(source,dest,expert,index) in pattern.inverse.items():
                owner = source if weighting=="source" else dest
                active[owner].append((slot,source,dest,expert,index))

            def wait(role,rank,op,consumer):
                position = positions.get(role)
                if position is None or rank not in locations[op]:
                    return
                task = locations[op][rank]
                if consumer:
                    self.edges[task][self.finished[position][rank]] = "route"
                else:
                    self.edges[self.offered[position][rank]][task] = "route"

            def input_ready(role,rank,op,port):
                if role not in positions or rank not in locations[op]:
                    return
                producer = self.templates[locations[op][rank]]
                for label,material in producer.reads.items():
                    if label[-1] == port:
                        submit = self.offered[positions[role]][rank]
                        self.edges[submit][self.producer[material]] = "route"

            for op in ("Combine","GateGrad","ExpertGrad"):
                for rank,ident in locations[op].items():
                    t = self.templates[ident]
                    attrs = dict(t.attrs,route_slots=tuple(active[rank]),weighting=weighting)
                    self.templates[ident] = replace(t,attrs=attrs)
                    if not active[rank]:
                        self.templates[ident] = replace(t,attrs=attrs,kind="control",stages=())
                        self.kernels[ident] = replace(self.kernels[ident],executed=MathWork(),
                                                     effective=MathWork(),stages=())
            for source,dest in sorted({(s,d) for s,d,_,_ in pattern.inverse.values()}):
                for label in ("dispatch","gateway","collect"):
                    input_ready(label,source,"Dispatch","x")
                    input_ready(label,source,"Dispatch","ids")
                for label in ("dispatch","relay","collect"):
                    wait(label,dest,"Dispatch",True)
                if weighting=="source":
                    input_ready("y",dest,"Combine","x")
                    wait("y",source,"Combine",True)
                    wait("y",source,"GateGrad",True)
                    wait("dy",source,"ExpertGrad",False)
                    if not active.get(dest):
                        wait("dy",dest,"ExpertGrad",True)
                else:
                    input_ready("gates",source,"Combine","gates")
                    wait("gates",dest,"Combine",True)
                    wait("z",dest,"Combine",False)
                    if not active.get(source):
                        wait("z",source,"Combine",True)
                    input_ready("dz",source,"GateGrad","dy")
                    wait("dz",dest,"GateGrad",True)
                    wait("dz",dest,"ExpertGrad",True)
                    wait("dg",dest,"GateGrad",False)
                    if not active.get(source):
                        wait("dg",source,"GateGrad",True)
                for label in ("dx","dRelay","dCollect"):
                    input_ready(label,dest,"DispatchGrad","dy")
                for label in ("dx","dGateway","dCollect"):
                    wait(label,source,"DispatchGrad",True)

    def _blocks(self):
        for key, plan in tuple(self.kernels.items()):
            if not plan.blocks:
                continue
            template = self.templates[key]
            for ordinal,(start,n,work,stages) in enumerate(plan.blocks):
                local_reads = {}
                signals = []
                for port,mat in template.reads.items():
                    index = self.ex.bindings.get(mat)
                    if index is None or self.ex.calls[index].request.kind != "AllGather":
                        local_reads[port] = mat
                        continue
                    req = self.ex.calls[index].request
                    consumed = list(mat.shard.indices[0])[start:start+n]
                    for source in req.inputs:
                        rows = set(source.shard.indices[0])
                        if not rows.intersection(consumed):
                            continue
                        rank = source.shard.rank
                        if rank == key.rank:
                            local_reads[port] = source
                        else:
                            shard = req.members.index(rank)
                            signals.extend(self.arrivals[m.key] for m in self.ex.calls[index].messages
                                           if m.key.destination==key.rank and m.shard==shard)
                part = self._add(key.rank,key.operation,"block", (template.phase,template.wave,template.stage),
                                 "compute",key.layer,ordinal,local_reads,stages=stages,work=work,
                                 attrs=dict(template.attrs,offset=start,rows=n))
                for source in signals:
                    self.edges[part][source] = "block"
                self.edges[key][part] = "reduction" if key.operation=="LinearDW" else "join"
            self.kernels[key] = replace(plan,executed=MathWork(counts={
                "add": plan.executed.counts.get("add",0)}))

    def _migrations(self):
        mesh = self.s.mesh
        for mig in self.ex.migration:
            for stage in range(mesh.dims["P"]):
                for tp in range(mesh.dims["T"]):
                    rank = mesh.rank(stage,mig.member,tp)
                    before = [i for i,t in self.templates.items() if i.rank==rank and t.wave==mig.wave-1]
                    after = [i for i,t in self.templates.items() if i.rank==rank and t.wave==mig.wave]
                    for name in mig.kinds:
                        new = self._add(rank,name,"migration",("source",mig.wave,(stage,0)),
                                        "copy",attrs={"migration":mig})
                        self.edges[new].update({i:"migration" for i in before})
                        before = [new]
                    for key in after:
                        self.edges[key][new] = "migration"

    def _readers(self):
        for key,t in self.templates.items():
            for material in (*t.reads.values(),*t.attrs.get("after",())):
                require(material in self.producer,"no_producer",key,material)
                src = self.producer[material]
                reason = "effect" if material.shard.version.dtype=="effect" else "data"
                if key.operation in ("Aggregate","GradSum"):
                    reason = "reduction"
                self.edges[key][src] = reason
                if src in self.effects:
                    self.edges[key][self.effects[src]] = "effect"
            if key.operation=="LossGrad":
                node = self.s.calls[t.attrs["local"]].node
                if node.forward is not None:
                    fwd = self.original[node.forward.index,t.wave,key.rank]
                    self.edges[key][fwd] = "loss"
            if key.operation=="Publish":
                for other,endpoint in self.templates.items():
                    if other.rank==key.rank and (endpoint.phase=="backward" or other.purpose=="replay"):
                        self.edges[key][other] = "drain"
            expr = t.attrs.get("expr")
            if expr:
                for scalar in expr.symbols:
                    origin = scalar.value_id.node.index,t.wave,key.rank
                    self.edges[key][self.original[origin]] = "dynamic"
            for idx in t.attrs.get("covered",()):
                if idx[0] in self.s.mesh.config.get("wait_for",{}):
                    for before in self.s.mesh.config["wait_for"][idx[0]]:
                        self.edges[key][self.finished[before][key.rank]] = "communication"


class PlanVerifier:
    def checkBase(self,base):
        try:
            seq = base.instructions
            require(len(seq) == len(base.order) and set(seq)==set(base.order),"coverage","rank_ir")
            signals = {s for t in seq.values() for s in t.provides}
            produced = {}
            sends,receives = Counter(),Counter()
            for rank,ir in base.ranks.items():
                require(rank == ir.rank and all(t.id.rank==rank for t in ir.instructions),"rank",rank)
            for key,t in seq.items():
                for material in t.writes.values():
                    require(material not in produced,"duplicate_source",key,material)
                    require(material.shard.rank==key.rank,"rank",key)
                    produced[material] = key
                for port in (*t.cost.inputs.values(),*t.cost.outputs.values()):
                    require(port.valid <= port.elements and len(port.shape)==len(port.physical)
                            and all(a<=b for a,b in zip(port.shape,port.physical)),"shape",key,port)
                if key.purpose in ("send","receive"):
                    msg = t.attrs["message"]
                    require(msg in base.messages,"message",key,msg)
                    if key.purpose=="send":
                        require(key.rank==msg.source,"send",key)
                        sends[msg] += 1
                    else:
                        require(key.rank==msg.destination,"receive",key)
                        receives[msg] += 1
                for sig in t.requires:
                    require(sig in signals,"signal",key,sig)
            ordered({key:t.predecessors for key,t in seq.items()})
            for msg in base.messages:
                require(sends[msg]==1 and receives[msg]==1,"missing_receive",
                        (msg.group,msg.call,msg.round,msg.block),msg)
            for key,t in seq.items():
                for port,mat in t.reads.items():
                    if mat not in produced:
                        same = [x for x in produced if x.shard.version.value==mat.shard.version.value]
                        raise Incompatible("version" if same else "no_producer",key,port,mat)
                    require(produced[mat] in t.predecessors,"no_producer",key,port)
                    require(mat.shard.reduction!="sum" or key.purpose=="submit","partial",key,port)
                if key.operation=="Aggregate":
                    gradients = [v for port,v in t.reads.items() if port[-1]=="gradient"]
                    require(gradients,"gradient_coverage",key)
                    require(len(gradients)==len(set(gradients)),"duplicate_gradient",key)
            for item in base.storage.objects.values():
                require(item.acquire in seq and all(k in seq for k in item.release),"storage",item.id)
            for first,last,sid in base.storage.aliases:
                require(first in seq[last].predecessors,"alias",sid)
            return base
        except Incompatible as exc:
            return replace(exc.failure,work=base.work)
