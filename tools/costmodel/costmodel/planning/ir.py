"""Immutable, rank-indexed base IR. Signals describe actual completion, not stream order."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import prod
from typing import Optional
from functools import cached_property

from ..common.contracts import Incompatible, InstructionId, Record, SignalId, digest, freeze, require
from ..common.encoding import byte_size
from ..model.graph import MathWork
from .exchange import ordered
from .storage_plan import OpCost, StoragePlanner, measure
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


def service_keys(services):
    """Hash each repeated service sequence once, regardless of object sharing."""
    keys = {}
    for key, specs in services.items():
        identity = tuple(map(id, specs))
        if identity not in keys:
            keys[identity] = digest(specs)
        yield key, keys[identity]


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

    @cached_property
    def instructions(self):
        return freeze({t.id:t for rank in self.ranks.values() for t in rank.instructions})

    @cached_property
    def endpoints(self):
        pairs = {"send": {}, "receive": {}}
        for key, template in self.instructions.items():
            if key.purpose not in pairs:
                continue
            msg = template.attrs["message"]
            require(msg in self.messages, "message", key, msg)
            rank = msg.source if key.purpose == "send" else msg.destination
            require(key.rank == rank, key.purpose, key)
            side = pairs[key.purpose]
            require(msg not in side, "missing_receive", (msg.group, msg.call, msg.round, msg.block), msg)
            side[msg] = key
        return freeze(pairs)

    @cached_property
    def fixed(self):
        return all("fixed" in t.attrs.get("schedule", {}) for t in self.instructions.values())

    @cached_property
    def fingerprint(self):
        if not self.fixed:
            return digest(self)
        keys = dict(service_keys({k: t.stages for k, t in self.instructions.items()}))
        ranks = {r: RankIR(rank.rank, tuple(replace(t, stages=(keys[t.id],)) for t in rank.instructions))
                 for r, rank in self.ranks.items()}
        return digest(replace(self, ranks=ranks))


def complete(key):
    return SignalId(key,"done",key.block,"complete")


class DependencyBuilder:
    def __init__(self):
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
        self.reuse = {}

    def connect(self,recovery,kernels,exchanges,task,training, *, assembled=False):
        self.s = s = recovery.sharded
        self.ex = exchanges
        self._kernels(recovery,kernels)
        for i, exchange in enumerate(exchanges.calls):
            self._exchange(i,exchange)
        self._dispatch()
        self._blocks(assembled)
        self._migrations()
        self._readers()
        try:
            linear = self._reader_order()
        except Incompatible as exc:
            # A downstream reader may depend on a later generation of its own slot.
            if assembled or exc.failure.reason != "cycle" or not any(
                    k in self.reuse.values() for k in exc.failure.actual):
                raise
            return DependencyBuilder().connect(recovery, kernels, exchanges, task, training, assembled=True)
        if enabled(s.graph):
            lower_precision(self, recovery, linear)
        templates = {k:self.templates[k] for k in linear}
        storage = StoragePlanner().plan(recovery,templates,self.scratch)
        for before,after,sid in storage.aliases:
            self.edges[after][before] = "alias"
        for key, template in self.templates.items():
            cost = measure(s, template, self.kernels.get(key), exchanges, storage)
            self.templates[key] = replace(template, cost=cost)
        if training.get("waves"):
            # Replay rebuilds the mesh without access to the original sample packs.
            training = {**s.mesh.config, **training}
        return self.finish(task, training, storage, exchanges, s.graph, recovery.source, self._reader_order())

    def finish(self, task, training, storage, exchanges, graph, source, order):
        ranks = defaultdict(list)
        for key in order:
            template = self.templates[key]
            requires = tuple(complete(k) for k in self.edges[key])
            attrs = dict(template.attrs,edges=tuple(self.edges[key].values()))
            t = replace(template,requires=requires,attrs=attrs,
                        allocate=storage.acquire.get(key,()),release=storage.release.get(key,()))
            ranks[key.rank].append(t)
        records = {rank:RankIR(rank,seq) for rank,seq in ranks.items()}
        return BasePlan(task,digest((task,training)),records,{m.key:m for m in exchanges.messages},
                        storage,exchanges,training,graph.work,order,source)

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
        for call,kp in zip(recovery.calls, kernels):
            local = self.s.calls[call.local]
            impl = kp.implementation
            kind = "control" if impl.get("control") or kp.blocks else "compute"
            state = next((v.state for _,v in local.node.outputs.items() if hasattr(v,"state")),None)
            attrs = dict(local=call.local,covered=kp.covered,group=call.group,random_key=call.random_key,
                         route_key=call.route_key,suppress=call.suppress,restore=call.restore,
                         after=call.after,internal=kp.internal,implementation=(impl["id"],impl["version"]),
                         access=impl.get("access",{}),state=state,semantic=local.node.attrs,
                         schedule=impl.get("schedule",{}),expr=kp.expression,traits=local.node.traits)
            direction = self.s.graph.metadata.get("precision_gradients", {}).get(local.node.id)
            if direction == "dw":
                attrs["schedule"] = {"weight_gradient": True, **attrs["schedule"]}
            if local.node.traits.get("norm_owners"):
                attrs["norm_owners"] = tuple(n for n in local.node.attrs["owners"]
                    if (n,local.rank) in self.s.parameters and self.s.parameters[n,local.rank].norm_owner)
            if local.node.traits.get("projection") == "y" and kp.emitted["m"] != kp.valid["m"]:
                attrs["emitted_rows"] = kp.emitted["m"]
            meta = local.phase, local.wave, local.stage
            ident = self._add(local.rank,local.op,call.purpose,meta,kind,local.layer,
                              reads=call.reads,writes=call.writes,stages=() if kp.blocks else kp.stages,
                              attrs=attrs)
            self.kernels[ident] = kp
            if kp.workspace and not kp.blocks:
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
        service = exchange.rule.get("service", {})
        copy = req.kind in ("D2H", "H2D") and not exchange.messages
        phased = "phase_index" in req.attributes
        if (copy or phased) and (not service or "resources" in service and not service["resources"]):
            raise Incompatible("missing_service", req.position, pending=True)
        if phased:
            require(service.get("key", {}).get("transport") in ("dma", "kernel", "offload"),
                    "transport", req.position)
        discrete = dict(service.get("discrete", {}))
        if "transport" in service.get("key", {}):
            discrete["transport"] = service["key"]["transport"]

        def transfer(size, protocol, message=None):
            if not service:
                return ()
            key = dict(service.get("key", {}), size=size, path=message.path if message else (),
                       protocol=protocol, channels=exchange.rule.get("channels", 1))
            if message is None:
                key.setdefault("kernel_version", exchange.rule["version"])
            stage = dict(service, key=key, discrete=discrete,
                         packet=message is not None and message.key.kind != "bitmap")
            if "resources" in service:
                stage.setdefault("effective", service["peaks"])
                if message and message.route:
                    # Cut-through links share one hop. Stored packets traverse hops in order.
                    return tuple(dict(stage, key=dict(key, path=hop.edges), hop=hop, totals=hop.resources)
                                 for hop in message.route.hops)
                stage["totals"] = {r:size for r in service["resources"]}
            return (stage,)

        for rank in req.members:
            stage = s.mesh.coordinates[rank][0],local.stage[1] if local else 0
            meta[rank] = phase,wave,stage
            sources = {("input",j):v for j,v in enumerate(req.inputs) if v.shard.rank==rank}
            destinations = {("output",j):v for j,v in enumerate(req.outputs) if v.shard.rank==rank}
            command = "Pack" if req.kind in ("P2P","Direct") else "Submit"
            offered[rank] = self._add(rank,command,"submit",meta[rank],kind,layer, reads=sources,
                                      attrs=attrs, stages=transfer(req.size, req.kind) if copy else ())
            for prior in req.after:
                regional = self.finished[prior]
                deps = (regional[rank],) if rank in regional else tuple(regional.values())
                for dep in deps:
                    self.edges[offered[rank]][dep] = "communication"
            if effect is not None:
                origin = self.original[effect,None,rank]
                if req.attributes.get("publish"):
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
            if discrete and exchange.messages:
                submit = self.templates[offered[rank]]
                runtime = dict(lease_until=end, discrete=discrete, joint=True,
                               duration_ns=discrete.get("launch_ns", 0))
                self.templates[submit.id] = replace(submit, attrs=dict(submit.attrs, runtime=runtime))
            handoff = exchange.rule.get("handoff", {}).get(rank)
            if handoff:
                previous = self.finished[req.after[0]][rank]
                self.scratch[previous].append(("handoff", handoff, (offered[rank], end)))
            if service.get("workspace") and not exchange.skipped:
                self.scratch[offered[rank]].append(("workspace", service["workspace"], (end,)))
            if req.kind == "Expand" and not destinations:
                self.scratch[offered[rank]].append(("idle_receive",req.size,(end,)))
            if req.kind in ("Accumulate","Finalize","Direct") or req.purpose=="gradient":
                self.scratch[offered[rank]].append(("accumulator",req.size,(end,)))
            ends[rank] = end
            if effect is not None:
                origin = self.original[effect,None,rank]
                if req.attributes.get("publish"):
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
        slots = defaultdict(list)
        buffers = exchange.rule.get("buffers") if exchange.rule.get("publish") else None
        if buffers is not None:
            require(type(buffers) is int and buffers > 0, "buffers", req.position)
        for msg in (*exchange.control,*exchange.messages):
            k = msg.key
            src, dst = k.source,k.destination
            entry = control if k.kind=="bitmap" else offered
            exit_ = offered if k.kind=="bitmap" else ends
            stages = transfer(msg.wire, msg.protocol, msg)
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
            if buffers and k.kind == "data":
                slots[dst].append((send, receive, msg.wire))
            else:
                self.scratch[entry[dst]].append(("receive",msg.wire,(receive,exit_[dst])))
        for dst, packets in slots.items():
            for slot in range(min(buffers, len(packets))):
                lane = packets[slot::buffers]
                size = max(n for _, _, n in lane)
                uses = tuple(r for _, r, _ in lane)
                self.scratch[offered[dst]].append(("receive", size, uses))
                for generation, (send, receive, _) in enumerate(lane):
                    t = self.templates[receive]
                    self.templates[receive] = replace(t, attrs=dict(t.attrs, slot=(slot, generation)))
                    if generation:
                        self.reuse[uses[generation-1]] = send
                        self.edges[send][uses[generation-1]] = "reuse"
        reductions = req.attributes.get("reduction_inputs", req.inputs)
        for rank in req.members:
            if req.kind=="Direct":
                end = ends[rank]
                acc = self._add(rank,"LocalSum","reduce",meta[rank],"compute",layer,attrs=attrs)
                self.edges[acc][end] = "reduction"
                ends[rank] = acc
            if req.kind not in ("AllReduce","ReduceScatter") or not reductions or not req.outputs:
                continue
            producer = s.graph.producer(reductions[0].shard.version.value)
            if producer.traits.get("projection") == "y" and producer.inputs.get("bias") is not None:
                old = ends[rank]
                prior_end = self.templates[old]
                self.templates[old] = replace(prior_end,writes={})
                for material in prior_end.writes.values():
                    del self.producer[material]
                source = next(m for m in reductions if m.shard.rank==rank)
                parent = self.templates[self.producer[source]]
                bias = {p:m for p,m in parent.reads.items() if p[-1]=="bias"}
                self.templates[parent.id] = replace(parent,reads={p:m for p,m in parent.reads.items()
                                                                   if p not in bias})
                output = next(iter(prior_end.writes.values()))
                elements = prod(axis.valid for axis in output.shard.indices)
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
                port = self.s.calls[node,micro,rank].node.traits.get("route_port")
                if port:
                    locations[port][rank] = ident
            active = defaultdict(list)
            for slot,(source,dest,expert,index) in pattern.inverse.items():
                owner = source if weighting=="source" else dest
                active[owner].append((slot,source,dest,expert,index))

            def route(role, source, dest, op, *inputs, readers=()):
                position = positions.get(role)
                if position is None:
                    return
                producer = locations[op].get(source)
                if producer is not None:
                    submit = self.edges[self.offered[position][source]]
                    if inputs:
                        for label, material in self.templates[producer].reads.items():
                            if label[-1] in inputs:
                                submit[self.producer[material]] = "route"
                    else:
                        submit[producer] = "route"
                # Return traffic has a consumer only on a rank with no local slots.
                if not readers and (inputs or not active.get(dest)):
                    readers = (op,)
                for reader in readers:
                    if dest in locations[reader]:
                        self.edges[locations[reader][dest]][self.finished[position][dest]] = "route"

            for op in ("weighted_output","gate_gradient","expert_gradient"):
                for rank,ident in locations[op].items():
                    t = self.templates[ident]
                    attrs = dict(t.attrs,route_slots=tuple(active[rank]),weighting=weighting)
                    self.templates[ident] = replace(t,attrs=attrs)
                    if not active[rank]:
                        self.templates[ident] = replace(t,attrs=attrs,kind="control",stages=())
                        self.kernels[ident] = replace(self.kernels[ident],executed=MathWork(),
                                                     effective=MathWork(),stages=())
            for source,dest in sorted({(s,d) for s,d,_,_ in pattern.inverse.values()}):
                route("dispatch", source, dest, "expert_input", "x", "ids")
                route("gateway", source, None, "expert_input", "x", "ids")
                route("relay", None, dest, "expert_input", "x", "ids")
                route("collect", source, dest, "expert_input", "x", "ids")
                if weighting == "source":
                    route("y", dest, source, "weighted_output", "x", readers=("weighted_output", "gate_gradient"))
                    route("dy", source, dest, "expert_gradient")
                else:
                    route("gates", source, dest, "weighted_output", "gates")
                    route("z", dest, source, "weighted_output")
                    route("dz", source, dest, "gate_gradient", "dy", readers=("gate_gradient", "expert_gradient"))
                    route("dg", dest, source, "gate_gradient")
                route("dx", dest, source, "token_gradient", "dy")
                route("dRelay", dest, None, "token_gradient", "dy")
                route("dGateway", None, source, "token_gradient", "dy")
                route("dCollect", dest, source, "token_gradient", "dy")

    def _blocks(self, assembled):
        published = {}
        for key, plan in self.kernels.items():
            if not plan.blocks:
                continue
            t = self.templates[key]
            meta = t.phase, t.wave, t.stage
            impl = plan.implementation
            rule = t.attrs["traits"]["partition"]
            merge = impl.get("merge") if rule.get("reduce") else None
            output, = t.writes.values()
            attrs = dict(t.attrs)
            partials, events = {}, []
            if not merge:
                attrs["reserve"] = self._add(key.rank, "Reserve", "reserve", meta, "control", key.layer)
            for port, mat in t.reads.items():
                if not assembled and mat in self.ex.bindings and mat not in published:
                    ex = self.ex.calls[self.ex.bindings[mat]]
                    published[mat] = ex.regions(mat)
            for ordinal, (start, n, work, stages) in enumerate(plan.blocks):
                reads, writes, regions = dict(t.reads), {}, []
                if merge:
                    version = replace(output.shard.version, dtype=merge["dtype"])
                    partial = replace(output, shard=replace(output.shard, version=version),
                                      purpose="partial", ordinal=self.counts[key.rank])
                    writes["partial"] = partials[f"partial{ordinal}"] = partial
                else:
                    width = byte_size(tuple(i.valid for i in output.shard.indices[1:]), output.shard.version.dtype)
                    regions.append((next(iter(t.writes)), "write", output, None, start*width, (start+n)*width))
                for port, mat in t.reads.items():
                    if port[-1] not in rule["inputs"]:
                        continue
                    rows, *tail = mat.shard.indices
                    stride = byte_size(tuple(i.valid for i in tail), mat.shard.version.dtype)
                    halo = impl.get("halo", {}).get(port[-1], 0)
                    require(type(halo) is int and halo >= 0, "halo", key)
                    lo, hi = max(0, start-halo)*stride, min(rows.valid, start+n+halo)*stride
                    same_phase = self.templates[self.producer[mat]].phase == t.phase
                    slices = self._slices(mat, lo, hi, published.get(mat, ()) if same_phase else ())
                    for source, signal, first, last in slices:
                        regions.append((port, "read", source, signal, first, last))
                    del reads[port]
                part = self._add(key.rank, key.operation, "block", meta, "compute", key.layer, ordinal,
                                 reads, writes, stages, dict(t.attrs, parent=key, offset=start, rows=n,
                                                             regions=regions), work)
                if plan.workspace:
                    self.scratch[part].append(("workspace", plan.workspace, ()))
                for _, mode, _, source, _, _ in regions:
                    if mode == "read":
                        self.edges[part][source] = "region"
                        if source in self.effects:
                            self.edges[part][self.effects[source]] = "effect"
                        if source in self.reuse:
                            self.edges[self.reuse[source]][part] = "reuse"
                if not merge:
                    self.edges[part][attrs["reserve"]] = "storage"
                    events.append((start*width, (start+n)*width, part))
                self.edges[key][part] = "reduction" if merge else "join"
            cost = MathWork()
            if merge:
                size = prod(index.valid for index in output.shard.indices)
                cost = MathWork(counts={"add": (len(partials)-1)*size})
                attrs["reduction_order"] = tuple(partials)
            elif impl.get("publish") is True:
                published[output] = events
            self.templates[key] = replace(t, reads=partials, attrs=attrs, kind="compute" if merge else "control",
                                          stages=tuple({"discrete": {}, **s} for s in merge["stages"]) if merge else ())
            self.kernels[key] = replace(plan, executed=cost)

    def _slices(self, mat, lo, hi, publications):
        result, slots = [], set()
        for start, end, source in publications:
            if start >= hi or end <= lo:
                continue
            first, last = max(lo,start), min(hi,end)
            if isinstance(source, InstructionId):
                result.append((mat, source, first, last))
            elif source in self.arrivals:
                signal = self.arrivals[source]
                slot = self.templates[signal].attrs.get("slot")
                if slot and slot[0] in slots:
                    # This reader cannot fit in the available window. Use the assembled value.
                    return [(mat, self.producer[mat], lo, hi)]
                if slot:
                    slots.add(slot[0])
                result.append((mat, signal, first-start, last-start))
            else:
                result.append((source, self.producer[source], first-start, last-start))
        return result or [(mat, self.producer[mat], lo, hi)]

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
            traits = t.attrs.get("traits", {})
            for material in (*t.reads.values(),*t.attrs.get("after",())):
                require(material in self.producer,"no_producer",key,material)
                src = self.producer[material]
                reason = "effect" if material.shard.version.dtype=="effect" else "data"
                if traits.get("reduction"):
                    reason = "reduction"
                self.edges[key][src] = reason
                if src in self.effects:
                    self.edges[key][self.effects[src]] = "effect"
            if traits.get("wait_forward"):
                node = self.s.calls[t.attrs["local"]].node
                if node.forward is not None:
                    fwd = self.original[node.forward.index,t.wave,key.rank]
                    self.edges[key][fwd] = "loss"
            if traits.get("publish"):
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
            endpoints = base.endpoints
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
                for sig in t.requires:
                    require(sig in signals,"signal",key,sig)
            ordered({key:t.predecessors for key,t in seq.items()})
            for msg in base.messages:
                require(msg in endpoints["send"] and msg in endpoints["receive"],"missing_receive",
                        (msg.group,msg.call,msg.round,msg.block),msg)
            for key,t in seq.items():
                for port,mat in t.reads.items():
                    if mat not in produced:
                        same = [x for x in produced if x.shard.version.value==mat.shard.version.value]
                        raise Incompatible("version" if same else "no_producer",key,port,mat)
                    require(produced[mat] in t.predecessors,"no_producer",key,port)
                    require(mat.shard.reduction!="sum" or key.purpose=="submit","partial",key,port)
                for _, mode, mat, signal, lo, hi in t.attrs.get("regions", ()):
                    require(mat in produced and 0 <= lo <= hi, "region", key, mat)
                    if mode == "read":
                        require(signal in t.predecessors, "region", key, signal)
                    else:
                        require(produced[mat] == t.attrs["parent"] and key in seq[produced[mat]].predecessors,
                                "region", key, mat)
                if t.attrs.get("traits", {}).get("aggregate"):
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
