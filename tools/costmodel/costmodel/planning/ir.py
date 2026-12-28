"""Immutable, rank-indexed base IR. Signals describe actual completion, not stream order."""
from array import array
from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, field, replace
from math import ceil, prod
from graphlib import TopologicalSorter
from typing import Optional
from functools import cache, cached_property

from ..common.contracts import (FrozenRecord, Incompatible, InstructionId, MessageKey, SignalId, StorageId,
                                digest, freeze, require, journal_digest, legacy_record_digest,
                                record_digest, FrozenMap)
from ..common.encoding import byte_size, contiguous_strides
from ..model.graph import MathWork
from ..hardware.performance import primitive_duration, stages
from .exchange import prepare_graph, ExchangeRule, Message, Request, ordered
from .layout import _projection_owner, parameter_storage
from .schedule import Schedule
from .columns import (PackedData, Projection, RowBatch, admit, certified, certify,
                      seal_legacy, view)
from .extension import seal_graph
from .projection import GeneratedKeys, Items, NamedRows, RowMap, key_order, ordinals
from .storage_plan import OpCost, StorageObject, StoragePlan, StoragePlanner, measure
from .symbol_precision import enabled, lower_precision


_EMPTY_COST = OpCost()


class InstructionTemplate(FrozenRecord):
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


class RankIR(FrozenRecord):
    rank: int
    instructions: tuple


class Columns:
    """Dense ordinal access to physical launches. Offsets and parents form CSR."""

    def __init__(self, keys):
        self.keys = keys
        self.index = {key:i for i,key in enumerate(keys)}
        self.headers = dict(rank="I",kind="",duration="Q",released="Q",allowed="",group="i",
                            demand="I",slots="Q")
        for name,code in self.headers.items():
            setattr(self,name,array(code) if code else [])
        self.parents = array("I")
        self.offset = array("I", [0])
        self.optional = []

    def deps(self, i):
        return self.parents[self.offset[i]:self.offset[i+1]]

    def readers(self, i):
        if hasattr(self, "_read_targets"):
            start = self.out_offset[i]
            return self._read_targets[start:start+self.read_count[i]]
        return self.uses[self.ends[i]:self.ends[i+1]]

    def append(self, rank, kind, ns, deps, released=0, allowed=0, group=-1, demand=0, slots=0):
        for name,value in zip(self.headers,(rank,kind,ns,released,allowed,group,demand,slots)):
            getattr(self,name).append(value)
        self.parents.extend(deps)
        self.offset.append(len(self.parents))

    @staticmethod
    def resources(stages,ns=None):
        if ns is None:
            ns = sum(s.get("launch_ns",0)+ceil(primitive_duration(s["totals"],s["effective"],estimate=True))
                     if "effective" in s else 1 for s in stages)
        sms = max((d.get("sm",0) for stage in stages if
                   (d := stage.get("discrete", {})).get("exclusive_sm",True)),default=0)
        return ceil(ns),sms

    @classmethod
    def project(cls, base, *, consume=False):
        admit("graph.columns", 320 * len(base.order), ordinary=base.packed is None)
        columns = cls(base.order)
        indices = columns.index
        groups = {}
        memory = base.storage.objects
        for i,key in enumerate(base.order):
            t = base.instructions[key]
            runtime = t.attrs.get("runtime", {})
            spec = t.attrs.get("schedule", {})
            joint = -1
            if runtime.get("joint"):
                token = t.attrs["group"], t.attrs["serial"]
                joint = groups.setdefault(token, len(groups))
            fixed = spec.get("fixed")
            if "fixed" in spec:
                require(type(fixed) is int and 0 <= fixed < 256, "stream", key, fixed)
            ns,sms = cls.resources(t.stages,runtime.get("duration_ns",t.attrs.get("estimate_ns")))
            columns.append(key.rank, t.kind, ns, (indices[p] for p in t.predecessors),
                           sum(memory[s].size for s in t.release), 0 if fixed is None else 1 << fixed,
                           joint, sms, sum(memory[s].size for s in t.allocate))
            columns.optional.extend((indices[parent], i) for parent in spec.get("optional", ()))
        if base.packed is None:
            seal_graph(base, columns, consume=consume)
        return columns


class SealedColumns(Columns):
    def __init__(self, data, profiles):
        self.data = data
        self.handle = handle = data.handle
        self.keys = range(len(handle))
        self.index = {}
        self.optional = ()
        for key in ("rank", "peer", "layer", "wave", "block", "node", "persistent",
                    "profile", "reads", "parents", "offset", "out_offset", "target", "read_count"):
            setattr(self, key, view(handle, key))
        self._read_targets = self.target
        for key, name in (("slots", "size"), ("duration", "duration"), ("demand", "demand")):
            values = view(handle, "profile_" + name)
            setattr(self, key, Projection(self.profile, values.__getitem__))
        self.kind = Projection(self.profile, tuple(p["kind"] for p in profiles).__getitem__)
        self.allowed = Projection(self.keys, lambda _: 0)
        self.group = Projection(self.keys, lambda _: -1)
        self.released = Projection(self.keys, self.release_bytes)

    def release_bytes(self, i):
        start = self.offset[i]
        return self.slots[i] + sum(map(self.slots.__getitem__, self.parents[start:start+self.reads[i]]))

    @cached_property
    def ends(self):
        return memoryview(self.data["ends"][1]).cast("I")

    @cached_property
    def uses(self):
        return memoryview(self.data["uses"][1]).cast("I")


class Packed(FrozenRecord):
    """Columnar encoding of repeated physical launches with static resource profiles."""
    data: Mapping
    profiles: tuple
    terminals: tuple
    hardware: Mapping
    owners: tuple
    templates: object = None

    @cached_property
    def fingerprint(self):
        from hashlib import sha256
        admit("signature.packed", 2**20)
        if isinstance(self.data, PackedData):
            columns = self.data.signatures()
        else:
            columns = {key:(code,sha256(blob).hexdigest()) for key,(code,blob) in self.data.items()}
        return record_digest(replace(self, data=columns))

    @cached_property
    def columns(self):
        if isinstance(self.data, PackedData):
            return SealedColumns(self.data, self.profiles)
        c = Columns(())
        for name,(code,blob) in self.data.items():
            setattr(c, name, memoryview(blob).cast(code))
        c.keys = range(len(c.rank))
        c.kind = tuple(self.profiles[i]["kind"] for i in c.profile)
        c.handle = seal_legacy(c, self.profiles, dict(hardware=self.hardware, terminals=self.terminals))
        return c

    def key(self, i):
        c = self.columns
        p = self.profiles[c.profile[i]]
        if p["role"]=="publish":
            return InstructionId(c.rank[i],"update",None,"publish",i,None,"control")
        return InstructionId(c.rank[i],p.get("phase",p["role"]),c.layer[i],p["role"],i,c.block[i],
                             p.get("purpose","original"))

    @cached_property
    def prototypes(self):
        return tuple(InstructionTemplate(None,p.get("phase",p["role"]),None,kind=p["kind"],stages=p["stages"],
                                         cost=OpCost(executedWork=MathWork(p["flops"])),
                                         attrs=dict(traits=p.get("traits",{"publish":p["role"]=="publish"})))
                     for p in self.profiles)

    @cached_property
    def objects(self):
        return RowObjects(self)

    @cached_property
    def states(self):
        c = self.columns
        states = {}
        for i in c.keys:
            names = self.profiles[c.profile[i]].get("buffers")
            if not names:
                break
            for name in names:
                states[c.rank[i],name,"buffer"] = StorageId(c.rank[i],"device",i)
        return freeze(states)

    @cached_property
    def initial(self):
        # W denotes an existing physical version. Its command can be emitted
        # at first use, independently of when its backing storage is admitted.
        c = self.columns
        weights = tuple(p["role"] == "W" for p in self.profiles)
        owners = set(self.states.values())
        owners.update(StorageId(c.peer[i], "device", i)
                      for i, profile in enumerate(c.profile) if weights[profile])
        return tuple(sorted(owners, key=lambda sid: (sid.device, sid.domain, sid.ordinal)))

    def has_object(self, i):
        c = self.columns
        return bool(c.slots[i] or c.persistent[i] or self.profiles[c.profile[i]]["role"] == "W")

    def object(self,i):
        c = self.columns
        return self.objects[StorageId(c.peer[i],"device",i)]

    def validate(self,base):
        require(self.templates is not None and isinstance(self.owners,tuple), "recompile","columns")
        c = self.columns
        sealed = isinstance(self.data, PackedData)
        require(all(len(getattr(c,k))==len(c.rank) for k in self.data if k not in
                    ("offset","parents","ends","uses")), "coverage","columns")
        if not sealed:
            require(len(c.rank)+1==len(c.offset)==len(c.ends) and not c.offset[0] and not c.ends[0] and
                    c.offset[-1]==len(c.parents) and c.ends[-1]==len(c.uses),"coverage","columns")
        require(set(c.rank)==set(base.ranks)==set(c.peer), "rank","columns")
        direct = isinstance(base.messages, DirectMessages) and base.messages.packed.data is self.data and base.messages.packed.profiles is self.profiles
        if direct:
            previous = ()
            for i in base.messages.order:
                require(i in c.keys and c.rank[i] != c.peer[i], "message", i)
                current = base.messages.sort_key(i)
                require(previous < current, "message", i)
                previous = current
        messages = {} if direct else {m.call:m for m in base.messages}
        remaining = len(base.messages)
        require(direct or len(messages)==remaining, "message", "ordinal")
        expected = None if sealed else array("I", c.ends[:-1])
        for i in c.keys:
            first,last = c.offset[i],c.offset[i+1]
            require(first+c.reads[i]<=last and (sealed or c.ends[i]<=c.ends[i+1]),"region",i)
            require(c.slots[i]==self.profiles[c.profile[i]]["size"],"storage",i)
            for j in range(first,last):
                p = c.parents[j]
                require(p<i,"cycle",i,p)
                if j-first < c.reads[i]:
                    require(c.peer[p] in (c.rank[i],c.peer[i]) and c.slots[p], "no_producer", i, p)
                    if not sealed:
                        require(expected[p]<c.ends[p+1] and c.uses[expected[p]]==i, "no_producer", i, p)
                        expected[p] += 1
            if c.rank[i]!=c.peer[i]:
                require(c.reads[i] and c.peer[c.parents[first]] == c.rank[i], "no_producer", i)
                remaining -= 1
                key = base.messages.key(i) if direct else messages.pop(i,None)
                require(key and key.source==c.rank[i] and key.destination==c.peer[i] and
                        key.block==c.block[i] and key.microbatch==c.wave[i],"missing_receive",i,key)
                msg = base.messages[key]
                require(msg.key==key and msg.payload==msg.wire==c.slots[i]==c.slots[c.parents[first]],
                        "message",i,key)
        require(not remaining and not messages and (sealed or expected==c.ends[1:]),"coverage","publication")
        require(Counter(s.instruction.rank for s in self.terminals)==Counter(base.ranks.keys()),"terminal","ranks")
        for terminal in self.terminals:
            key = terminal.instruction
            require(key.call in c.keys and not c.slots[key.call] and key.operation=="publish" and
                    terminal==SignalId(self.key(key.call),"publish",None,"complete"),"terminal",key)


@dataclass(frozen=True)
class RowObjects(Mapping):
    """Immutable storage index. Every tile has its own version and reader set."""
    packed: Packed

    def __len__(self):
        return len(self.packed.columns.rank)

    def __iter__(self):
        c = self.packed.columns
        return (StorageId(c.peer[i],"device",i) for i in c.keys)

    def __getitem__(self, sid):
        if not isinstance(sid, StorageId):
            raise KeyError(sid)
        c = self.packed.columns
        i = sid.ordinal
        if sid.domain!="device" or i not in c.keys or sid.device!=c.peer[i]:
            raise KeyError(sid)
        users = c.readers(i)
        return StorageObject(sid,self.packed.profiles[c.profile[i]]["role"],c.slots[i],i,(i,*users),
                             bool(c.persistent[i]))

    def values(self):
        return map(self.__getitem__,self)


def _block_routes(graph, mesh, coords, count, block):
    """Prove the per-sequence permutation before assigning physical tiles."""
    routes, projections = {}, {}
    for layer in graph.metadata.get("partitions", ()):
        route = layer["route"]
        if not route:
            continue
        number = layer["layer"]
        matrix = mesh.config["training"].get("route_blocks", {}).get(number, ())
        require(route["topk"] == 1 and not route["padding"] and route["merge"] == "permutation"
                and route["order"] == "source" and route["overflow"] == "none",
                "route", number, route, "unmodified top-1 permutation in source order", pending=True)
        cp = mesh.dims["C"]
        experts = route["experts"]
        require(type(experts) is int and experts > 0 and type(route["capacity"]) is int and
                isinstance(matrix, tuple) and len(matrix) == cp and
                all(isinstance(line, tuple) and len(line) == count and
                    all(type(e) is int and 0 <= e < experts for e in line) for line in matrix),
                "route", number, matrix, (cp, count))
        histogram = Counter(expert for line in matrix for expert in line)
        require(max(histogram.values()) * block <= route["capacity"], "route", number,
                histogram, route["capacity"])
        assignments = tuple(matrix[m % cp][tile] for _, m, tile in coords)
        groups = [[] for _ in range(experts)]
        for i, expert in enumerate(assignments):
            groups[expert].append(i)
        # A stable grouping preserves source order within each invocation.
        permutation = tuple(i for group in groups for i in group)
        pair = (route["index"], route["inverse"])
        require(pair[0] != pair[1], "route", number, pair)
        size = sum(byte_size((block,), graph.values[k].spec.dtype) for k in pair)
        for key in pair:
            spec = graph.values[key].spec
            require(spec.shape == (count * cp * block,) and spec.dtype in ("int32", "int64"),
                    "route", number, key, "one integer index per row")
            if key in routes:
                prior, old_pair, old_assignments, _, _ = routes[key]
                require(pair == old_pair and assignments == old_assignments and
                        mesh.expert_count(prior) == experts and
                        mesh.expert_map.get(prior) == mesh.expert_map.get(number),
                        "route", number, key, "one permutation per index pair")
            routes[key] = number, pair, assignments, permutation, size
        for projection in layer["projections"]:
            expert, owner = projection.get("expert"), projection["owner"]
            require(type(expert) is int and 0 <= expert < experts and owner not in projections,
                    "route", number, (expert, owner), "one binding per expert weight")
            # Capture stores one representative per direction. All occurrences
            # are checked against the true owner below, including recomputation.
            require("forward" in projection, "route", number, owner, "forward projection")
            for phase in ("forward", "dw", "dx"):
                if phase in projection:
                    ordinal = projection[phase]
                    require(type(ordinal) is int and 0 <= ordinal < len(graph.calls), "route", number, ordinal)
                    product = graph.calls[ordinal]
                    require(product.traits.get("partition") and product.traits.get("direction", "forward") == phase
                            and _projection_owner(graph, product) == owner, "route", number, (owner, phase))
            projections[owner] = number, expert, pair, tuple(groups[expert]), projection
    return routes, projections


def _block_split(graph, node, ref, dest, source, block, tiles):
    """Split the ordered tiles within each invocation. Column views share storage."""
    axis = graph.metadata.get("tile_axes", {}).get(node.id)
    source_id = ref.shard.version.value
    tensors = graph.metadata.get("tensors", {})
    base = tensors.get(source_id)
    require(axis is not None and base and source, "row_layout", node.id, pending=True)
    shape = graph.values[source_id].spec.shape
    stride = base["stride"][axis]
    # Captured offsets count elements from the beginning of the backing.
    cursor = 0
    result = {}
    for mat in dest:
        value = mat.shard.version.value
        view = tensors.get(value)
        target = graph.values[value].spec.shape
        require(view and view["storage"] == base["storage"] and
                target[:axis] + target[axis+1:] == shape[:axis] + shape[axis+1:],
                "row_layout", node.id, value, "view of the source", pending=True)
        steps, original = view["stride"], base["stride"]
        require(steps[:axis] + steps[axis+1:] == original[:axis] + original[axis+1:],
                "row_layout", node.id, value, "one sliced dimension", pending=True)
        delta = view["offset"] - base["offset"]
        if axis and not stride and not steps[axis] and not delta:
            start, step = cursor, 1  # A broadcast feature aliases one address.
        else:
            require(stride > 0 and delta >= 0 and not delta % stride and
                    steps[axis] > 0 and not steps[axis] % stride,
                    "row_layout", node.id, value, "addressable slice", pending=True)
            start, step = delta // stride, steps[axis] // stride
        if not axis or len(dest) > 1:
            require(step == 1, "row_layout", node.id, step, "unit step", pending=True)
        end = start + (target[axis] - 1)*step + 1 if target[axis] else start
        require((len(dest) == 1 or cursor == start) and (axis or start < end) and end <= shape[axis],
                "row_layout", node.id, (start, end), shape, pending=True)
        cursor = end
        if axis:
            result[mat] = source
            continue
        require(not start % block and not end % block, "row_layout", node.id,
                (start, end), "tile-aligned row slice", pending=True)
        positions = Counter()
        part = {}
        for i, owner in source.items():
            invocation = i // tiles
            if start <= positions[invocation] < end:
                part[i] = owner
            positions[invocation] += block
        require(set(positions.values()) == {shape[0]}, "row_layout", node.id, pending=True)
        result[mat] = part
    require(len(dest) == 1 or cursor == shape[axis], "row_layout", node.id, cursor, shape[axis], pending=True)
    return result, axis


def _row_join(streams, routed, rows, index, block, tiles, invocations):
    # Only routed joins need the original tile IDs for the inverse permutation.
    if routed:
        joined = {i: value for stream in streams for i, value in stream.items()}
        require(len(joined) == sum(map(len, streams)) and len(joined) * block == rows * invocations,
                "row_layout", index, "overlapping route windows", pending=True)
        return joined
    # Concatenate within each invocation, also when an input appears twice.
    groups = defaultdict(list)
    for stream in streams:
        for i, value in stream.items():
            groups[i // tiles].append(value)
    require(len(groups) == invocations and all(len(g) <= tiles and len(g)*block == rows for g in groups.values()),
            "row_layout", index, "row join exceeds the sequence layout", pending=True)
    return {slot*tiles+j: value for slot in sorted(groups) for j, value in enumerate(groups[slot])}


class Blocks:
    """Publish a distinct value version per launch. A DMA's output lives at its peer."""
    def __init__(self, hardware):
        self.hardware = hardware
        self.profiles = []
        self.estimates = []
        self.describe = cache(self.describe)
        self.batch_rows = RowBatch()
        self.destinations = array("I")
        self.peer = Projection(self.batch_rows.profile, self.destinations.__getitem__)
        self.slots = Projection(self.batch_rows.profile, lambda index, profiles=self.profiles: profiles[index]["size"])
        self.sent = Counter()
        self.received = Counter()
        self.executed = Counter()
        self.messages = array("I")
        self.current = self.batch = self.tile = 0
        self.ready = {}

    def describe(self, role, service, rank, peer, size, phase, purpose, direction, demand, buffers):
        if demand is not None:
            spec = self.hardware["service"].get(service,{})
            measured = spec.get("flops"),spec.get("hbm_bytes")
            require(measured==demand,"missing_service",service,spec,demand,pending=True)
        op = dict(name=service,destination=peer,bytes=size)
        specs = stages(rank,(op,),self.training,self.hardware,role)
        kind = "p2p" if peer!=rank else "compute" if specs else "control"
        ns,sm = Columns.resources(specs)
        flops = sum(spec["key"]["primitive"].get("flops",0) for spec in specs)
        traits = dict(direction=direction, publish=role=="publish")
        self.profiles.append(dict(role=role,kind=kind,stages=specs,flops=flops,size=size,service=service,
                                  phase=phase,purpose=purpose,traits=traits))
        if buffers:
            self.profiles[-1]["buffers"] = buffers
        self.estimates.append((ns, sm))
        self.destinations.append(peer)
        return len(self.profiles)-1, flops

    def emit(self, role, rank, service, size, *deps, peer=None, node=0, after=(), keep=False,
             direction=None, demand=None, buffers=()):
        i = len(self.batch_rows.profile)
        dest = rank if peer is None else peer
        if ready := self.ready.get(dest):
            parents = (*deps,*after)
            if not any(self.peer[p] == dest and p >= self.first_work for p in parents):
                after = (*after, *(p for p in ready if p not in parents))
        index, flops = self.describe(role,service,rank,dest,size,*self.origin,direction,demand,buffers)
        self.batch_rows.append(rank, dest, index, keep, self.current, self.batch, self.tile, node, deps, after)
        self.executed[rank] += flops
        if rank != dest:
            self.sent[rank] += size
            self.received[dest] += size
            self.messages.append(i)
        return i

    def move(self, role, dest, value, *metadata):
        src = self.peer[value]
        if src == dest:
            return value
        return self.emit(role, src, "dma", self.slots[value], value, *metadata, peer=dest)

    def reduce(self, values, add, elements):
        members = tuple(sorted(values))
        size = self.slots[next(value for value in values.values() if value is not None)]
        collective = self.hardware["service"].get("collective")
        if collective == "binary_tree":
            edges = [(members[j & (j-1)],members[j]) for j in range(1,len(members))]
            collective = dict(algorithm="tree",edges=edges)
        require(isinstance(collective,Mapping) and collective.get("algorithm")=="tree",
                "missing_service","collective",collective,pending=True)
        request = Request("AllReduce",(0,self.batch),members,size)
        for msg in ExchangeRule(collective).plan(request).messages:
            src,dest = msg.key.source,msg.key.destination
            require(msg.payload==msg.wire==size,"collective_mismatch",msg.key)
            # Replicas without rows contribute the additive identity. Forward
            # only populated subtrees and broadcast the sum to every owner.
            if msg.reduce and values[src] is None:
                continue
            moved = self.move("reduce" if msg.reduce else "broadcast",dest,values[src])
            if msg.reduce and values[dest] is not None:
                moved = self.emit(add,dest,add,size,values[dest],moved,demand=(elements,3*size))
            values[dest] = moved

    def pack(self, terminals, owners):
        del self.describe, self.peer, self.slots
        data = self.batch_rows.seal(self.profiles, self.estimates, dict(hardware=self.hardware, terminals=terminals))
        packed = Packed(data, self.profiles, terminals, self.hardware, owners)
        self.messages = DirectMessages(packed, self.messages)
        return packed

    def map_ports(self, sharded, templates):
        """Vectorize independent materializations. Logical port and version order
        comes from the same recovery graph as the scalar lowering.
        """
        mesh,graph = sharded.mesh,sharded.graph
        self.training = train = mesh.config["training"]
        dims = mesh.dims
        block, size = mesh.config["row_block"],train["sequence_length"]
        count,tail = divmod(size,dims["C"]*block)
        require(not tail and count and train["expand_replicas"] and train["micro_batch_size"]==1,
                "layout","row_block")
        # A logical row keeps its identity across permutations, slices and replay.
        members = range(dims["D"] * dims["C"])
        coords = [(w,m,b) for w in range(dims["M"]) for m in members for b in range(count)]
        stages = [[mesh.rank(p,m,0) for m in members] for p in range(dims["P"])]
        routes, projections = _block_routes(graph, mesh, coords, count, block)
        source_order = tuple(range(len(coords)))
        axes = graph.metadata.get("tile_axes", {})
        routed, loss_tiles, projected = {}, {}, set()
        metadata, seeds = {}, {}
        destination = cache(mesh.expert_destinations)
        owners = {v.value_id:k for k,v in graph.gradients.items() if graph.values[k].spec.parameter}
        weights,totals = {},defaultdict(dict)
        source_storage = {}
        readers,packets,values = defaultdict(list),{},{}

        def weight(param, rank):
            if (param,rank) in weights:
                return weights[param,rank]
            spec = graph.values[param].spec
            require(spec.parameter,"missing_input",param.node.index,param)
            view = parameter_storage(graph, param, None)
            owner = view["storage"] if view else param
            if (owner,rank) not in source_storage:
                width = view["storage_bytes"] if view else byte_size(spec.shape,spec.dtype)
                source_storage[owner,rank] = self.emit("W",rank,"control",width,
                        node=owner.node.index,keep=spec.parameter.frozen)
            weights[param,rank] = source_storage[owner,rank]
            return weights[param,rank]

        def local(value,rank,meta=(),scope=None,ref=None):
            if self.peer[value] == rank:
                return value
            if ref in partial_views:
                raise Incompatible("row_layout",("buffer",self.batch_rows.node[value]),(self.peer[value],rank),
                                   "DMA for a resident row view",pending=True)
            pair = value,rank,meta,scope
            if pair not in packets:
                team = mesh.groups[rank,"E"]
                role = "EP" if self.peer[value] in team else "PP"
                packets[pair] = self.move(role,rank,value,*meta)
            return packets[pair]

        # Buffer views read one resident backing per stage replica. Unused
        # registrations still own capacity. Keep their headers in the prefix.
        slots = graph.metadata.get("state_slots", {})
        buffers = {}
        partial_views = set()
        if slots:
            aliases = defaultdict(list)
            for slot in slots.values():
                aliases[slot["owner"]].append(slot["name"])
            self.origin = "source","original"
            for t in templates:
                for material in t.writes.values():
                    value = material.shard.version.value
                    if value not in slots:
                        continue
                    slot = slots[value]
                    owner = graph.metadata["buffers"][slot["owner"]]
                    self.current = t.id.layer or 0
                    for rank in stages[t.stage[0]]:
                        if (owner,rank) not in buffers:
                            buffers[owner,rank] = self.emit("buffer",rank,"control",slot["size"],
                                node=owner.node.index,keep=True,buffers=tuple(aliases[slot["owner"]]))

        # Emit explicit sources for frozen weights and replicas without local
        # work. Packed.initial also covers sources emitted at their first use.
        for t in templates:
            for material in t.writes.values():
                value = material.shard.version.value
                param = graph.values[value].spec.parameter
                if not param:
                    continue
                if param.name in projections:
                    layer, expert, _, assigned, _ = projections[param.name]
                    stage = stages[mesh.stages[layer][0]]
                    residents = {destination(r, layer, expert)[0] for r in stage}
                    if not param.frozen:
                        residents.difference_update(destination(stage[coords[i][1]], layer, expert)[0] for i in assigned)
                else:
                    # A partial row view can exclude an entire CP member.
                    users = (graph.calls[use.node.index] for use in graph.uses(value))
                    if not param.frozen and all(u.domain[rule["axis"]] == size for u in users
                                                if (rule := u.traits.get("partition"))):
                        continue
                    residents = set(stages[t.stage[0]])
                self.current = t.id.layer or 0
                self.origin = t.phase,t.id.purpose
                for rank in sorted(residents):
                    weight(value, rank)
        for (_,rank),source in source_storage.items():
            self.ready.setdefault(rank, []).append(source)
        self.first_work = len(self.batch_rows.profile)

        for t in templates:
            self.current = t.id.layer or 0
            self.origin = t.phase,t.id.purpose
            rank_for = stages[t.stage[0]]
            local_call = sharded.calls[t.attrs["local"]]
            n,impl = local_call.node,local_call.choice.declaration
            action,service = impl["action"],impl["service"]
            refs = [t.reads[local_call.key,k] for k,_ in local_call.operands()]
            dest = [t.writes[local_call.key,k] for k,_ in local_call.operands(True)]
            out = dest[0]
            data = out.shard.version.value
            index = n.id.index
            tensor = graph.values[data].spec
            rule = n.traits.get("partition")
            if data in slots and not graph.uses(data):
                continue
            if data not in routes:
                require(tensor.dtype == "FP32", "missing_service", (index,"dtype"), tensor.dtype,
                        "FP32", pending=True)
            if tensor.parameter or data in routes:
                values[out] = None
                continue
            if action=="input":
                if data in slots:
                    require(tensor.shape and tensor.shape[0]==size,"row_layout",data,tensor.shape,
                            f"{size} rows",pending=True)
                    owner = graph.metadata["buffers"][slots[data]["owner"]]
                    values[out] = {i:buffers[owner, rank_for[m]] for i, (_,m,_) in enumerate(coords)}
                    slot = slots[data]
                    if (size != block or slot["offset"] or slot["stride"] != contiguous_strides(tensor.shape)
                            or slot["size"] != byte_size(tensor.shape,tensor.dtype)):
                        partial_views.add(out)
                    continue
                require(tensor.shape[0]==size,"shape",data,tensor.shape[0],size)
            if action in ("zeros","ones"):
                uses = graph.uses(data)
                consumer = "scatter" if action=="zeros" else "broadcast"
                require(len(uses)==1 and mesh.config["layouts"][uses[0].node.index]["action"]==consumer,
                        "fusion",index)
                seeds[out] = refs[0]
                continue
            if action == "concat":
                axis = axes.get(n.id)
                streams = [values[ref] for ref in refs]
                if any(ref in routed for ref in refs):
                    require(len({routed.get(ref) for ref in refs}) == 1, "route", index,
                            "different permutations at a join")
                    routed[out] = routed[refs[0]]
                require(axis is not None and streams and all(streams), "row_layout", index, pending=True)
                specs = [graph.values[ref.shard.version.value].spec for ref in refs]
                require(all(spec.shape[:axis] + spec.shape[axis+1:] ==
                            tensor.shape[:axis] + tensor.shape[axis+1:] for spec in specs)
                        and sum(spec.shape[axis] for spec in specs) == tensor.shape[axis],
                        "row_layout", index, "incompatible concatenation shapes", pending=True)
                if axis == 0:
                    values[out] = _row_join(streams, out in routed, tensor.shape[0], index, block,
                                            count * dims["C"], dims["M"] * dims["D"])
                    if any(ref in partial_views for ref in refs):
                        partial_views.add(out)
                else:
                    # Feature concatenation copies every nonempty port in order,
                    # including repeated reads of the same backing.
                    scope = tuple(streams[0])
                    require(all(tuple(rows) == scope for rows in streams[1:]),
                            "row_layout", index, "unaligned feature join", pending=True)
                    width = byte_size((block, *tensor.shape[1:]), tensor.dtype)
                    require(width > 0, "row_layout", index, "empty output tile", pending=True)
                    ports = [(ref, rows) for ref, rows, spec in zip(refs, streams, specs)
                             if spec.shape[axis]]
                    values[out] = {}
                    for i in scope:
                        self.batch, member, self.tile = coords[i]
                        rank = rank_for[member]
                        inputs = [local(rows[i], rank, ref=ref) for ref, rows in ports]
                        values[out][i] = self.emit("concat", rank, service, width, *inputs,
                                                   node=index, demand=(0, 2*width))
                continue
            if action == "split":
                source = refs[0]
                parts, axis = _block_split(graph, n, source, dest, values[source], block, count*dims["C"])
                values.update(parts)
                if source in routed:
                    routed.update(dict.fromkeys(dest, routed[source]))
                if axis or source in partial_views:
                    partial_views.update(dest)
                continue
            if action in ("gather","scatter"):
                key = refs[1].shard.version.value
                require(key in routes and axes.get(n.id) == 0, "row_layout", index, key,
                        "declared axis-0 permutation", pending=True)
                layer, pair, assignments, permutation, width = routes[key]
                direct = (key == pair[0]) == (action=="gather")
                source = refs[0] if action=="gather" else refs[2]
                if action=="scatter":
                    require(refs[0] in seeds and seeds[refs[0]]==source,"fusion",index)
                require(routed.get(source) == (None if direct else pair), "route", index, source, pair)
                if direct:
                    routed[out] = pair
                expected = source_order if direct else permutation
                require(values[source] and tuple(values[source]) == expected,
                        "route", index, source, "ordered complete permutation input")
                rows = {}
                for i in source_order:
                    v = values[source][i]
                    self.batch,member,self.tile = coords[i]
                    r = rank_for[member] if direct else stages[mesh.coordinates[self.peer[v]][0]][member]
                    x = local(v,r,ref=source) if direct else v
                    table = pair,r,i
                    if table not in metadata:
                        # Only actual transfers read the pair. A local permutation
                        # is a static view of the original tile, with no gather copy.
                        metadata[table] = (self.emit("index", r, "control", width, node=pair[0].node.index),)
                    if direct:
                        target, = destination(r,layer,assignments[i])
                        rows[i] = local(x,target,metadata[table],t.id.purpose,ref=source)
                    else:
                        rows[i] = local(x,r,metadata[table],ref=source)
                values[out] = {i:rows[i] for i in permutation} if direct else rows
                if source in partial_views:
                    partial_views.add(out)
                continue
            scalar = action=="sum"
            reduction = rule and rule.get("reduce")
            row_size = byte_size(tensor.shape if scalar or reduction else (block,*tensor.shape[1:]),tensor.dtype)
            values[out] = {}
            rows = totals[owners[data]] if reduction else values[out]
            scope = range(len(coords))
            direction = n.traits.get("direction")
            parameters = {}
            if rule:
                signature = t.stages[0]["key"]
                hbm = sum(map(byte_size,signature["shape"],(*signature["inputs"],*signature["outputs"])))
                demand = t.attrs["vector"].flops,hbm
                sources = [values[ref] for ref in refs]
                parameters = {j:ref.shard.version.value for j,ref in enumerate(refs) if sources[j] is None}
                streams = [s for s in sources if s is not None]
                require(streams and all(tuple(v)==tuple(streams[0]) for v in streams[1:]),
                        "row_layout", index, "misaligned operand tiles", pending=True)
                scope = streams[0]
                if any(ref in routed for ref in refs):
                    require(len({routed.get(ref) for ref in refs if values[ref] is not None}) == 1,
                            "route", index, "misaligned routing inputs")
                    routed[out] = next(routed[ref] for ref in refs if ref in routed)
                if out in routed:
                    owner = _projection_owner(graph, n)
                    require(owner in projections, "route", index, owner, "declared expert weight")
                    layer, expert, pair, assigned, projection = projections[owner]
                    require(n.layer == layer and routed[out] == pair and (direction or "forward") in projection,
                            "route", index, owner, (layer, pair))
                    service = projection["role"]
                    received = tuple(scope)
                    require(received == assigned, "route", (layer, expert, index), received, assigned)
                    if not direction:
                        projected.add(owner)
                require(len(scope)*block==n.domain[rule["axis"]]*dims["D"]*dims["M"],"shape",index)
                role = "R" if t.id.purpose=="replay" else (direction or "F").upper()
            elif action=="broadcast":
                seed = values[seeds[refs[0]]]
                require(seeds[refs[0]] in loss_tiles, "row_layout", index, "missing scalar domain", pending=True)
                scope = loss_tiles[seeds[refs[0]]]
                role,demand = "seed",(0,row_size)
            elif scalar:
                role = "loss"
                scope = values[refs[0]]
                require(scope and refs[0] not in routed, "row_layout", index,
                        "unclosed permutation before reduction", pending=True)
                loss_tiles[out] = tuple(scope)
            elif not refs:
                role,service,demand = "input","control",None
            else:
                raise Incompatible("missing_implementation",n.key,pending=True)
            for i in scope:
                self.batch,m,self.tile = coords[i]
                r = rank_for[m]
                if rule:
                    if out in routed:
                        r, = destination(r, layer, expert)
                    inputs = []
                    for j,source in enumerate(sources):
                        if source is not None:
                            inputs.append(local(source[i],r,ref=refs[j]))
                            continue
                        inputs.append(weight(parameters[j],r))
                elif scalar:
                    x = local(scope[i],r,ref=refs[0])
                    width = self.slots[x]
                    if refs[0] in partial_views or x < len(buffers):
                        spec = graph.values[refs[0].shard.version.value].spec
                        width = byte_size((block,*spec.shape[1:]),spec.dtype)
                    inputs = (x,)
                    require(width > 0, "row_layout", index, "empty reduction tile", pending=True)
                    demand = width//row_size-1,width+row_size
                else:
                    inputs = (seed[r],) if refs else ()
                y = self.emit(role,r,service,row_size,*inputs,node=index,direction=direction,demand=demand)
                for j in parameters:
                    readers[inputs[j]].append(y)
                if scalar or reduction:
                    if r in rows:
                        op, add = ("loss_add","loss_scalar_add") if scalar else ("accumulate","add")
                        elements = 1 if scalar else prod(tensor.shape)
                        y = self.emit(op,r,add,row_size,rows[r],y,demand=(elements,3*row_size))
                    rows[r] = y
                else:
                    rows[i] = y
            if scalar:
                self.reduce(rows,"loss_scalar_add",1)
        require(projected == projections.keys(), "route", "unbound projections",
                tuple(sorted(projections.keys() - projected)))
        trainable = {(p,r) for p,r in weights if not graph.values[p].spec.parameter.frozen}
        for (param, rank), old in weights.items():
            if param in totals and not readers[old]:
                totals[param].setdefault(rank, None)
        require({(p,r) for p,team in totals.items() for r in team}==trainable and
                set(owners.values())==totals.keys(),"gradient_coverage","parameters")
        from ..model.operators.optimizer import UpdateBuilder
        self.origin = "update","original"
        fields, init, step, ops = UpdateBuilder.elementwise(train["optimizer"])
        writes = 1 + len(fields)
        for param,replicas in totals.items():
            spec = graph.values[param].spec
            width = byte_size(spec.shape,spec.dtype)
            elements = prod(spec.shape)
            self.current = self.batch_rows.layer[next(iter(replicas.values()))]
            self.reduce(replicas,"add",elements)
            for r,total in replicas.items():
                # The old allocation survives through this read. The independent
                # output packs the new logical weight and its optimizer fields.
                old = weights[param,r]
                size = width*len(fields)
                state = [self.emit("init",r,init,size,demand=(0,size))] if init else ()
                self.emit("update",r,step,width*writes,total,*state,old,
                          after=readers[old],node=param.node.index,keep=True,demand=(ops*elements,(2*writes+1)*width))
        # Drain every terminal version, including input gradients without a downstream reader.
        terminals, outputs = [], defaultdict(list)
        for i, used in enumerate(self.batch_rows.users):
            if not used:
                outputs[self.peer[i]].append(i)
        for r in mesh.physical:
            i = self.emit("publish",r,"control",0,after=outputs[r])
            key = InstructionId(r,"update",None,"publish",i,None,"control")
            terminals.append(SignalId(key,"publish",None,"complete"))
        values.clear()
        readers.clear()
        packets.clear()
        return self.pack(terminals,tuple(totals))


class DirectMessages(FrozenMap):
    """Project the original direct DMA declarations in D01 key order."""
    __slots__ = ("packed", "order")

    def __init__(self, packed, calls):
        admit("graph.messages", 160 * len(calls))
        object.__setattr__(self, "packed", packed)
        object.__setattr__(self, "order", ordinals(sorted(calls, key=self.sort_key)))

    def sort_key(self, i):
        c = self.packed.columns
        return self.packed.profiles[c.profile[i]]["role"], c.rank[i], c.peer[i], c.wave[i], i

    @classmethod
    def project(cls, messages, order=None):
        obj = cls.__new__(cls)
        object.__setattr__(obj, "packed", messages.packed)
        object.__setattr__(obj, "order", messages.order if order is None else order)
        return obj

    def key(self, i):
        c = self.packed.columns
        rank, dest = c.rank[i], c.peer[i]
        role = self.packed.profiles[c.profile[i]]["role"]
        return MessageKey((role,rank,dest),0,c.wave[i],role,i,0,0,rank,dest,"data",c.block[i])

    def _ordinal(self, key):
        c = self.packed.columns
        if (not isinstance(key, MessageKey) or key.call not in c.keys or key.source == key.destination
                or key != self.key(key.call)):
            raise KeyError(key)
        return key.call

    def __getitem__(self, key):
        size = self.packed.columns.slots[self._ordinal(key)]
        return Message(key, size, size, (), False, (), None, "dma", 0, 0)

    def __iter__(self):
        return map(self.key, self.order)

    def __len__(self):
        return len(self.order)

    def __eq__(self, other):
        # Compare by key without materializing two dictionaries.
        if not isinstance(other, Mapping):
            return NotImplemented
        if type(self) is type(other) and self.packed is other.packed:
            return self.order == other.order
        return len(self) == len(other) and all(other.get(k) == v for k, v in self.items())

    __hash__ = FrozenMap.__hash__

    def _rows(self):
        return self.items()


class DirectEndpoints(DirectMessages):
    def __getitem__(self, key):
        return self.packed.key(self._ordinal(key))


def _named_object(obj, keys):
    return replace(obj, acquire=keys[obj.acquire], release=tuple(keys[p] for p in obj.release))


def _rank_rows(entries):
    rows = defaultdict(lambda: array("I"))
    for i, rank in entries:
        rows[rank].append(i)
    return {r: ordinals(indices) for r, indices in rows.items()}


class NamedObjects(FrozenMap):
    """Index storage in physical order; stream records in D01 key order."""
    __slots__ = ("packed", "anchors", "ids", "ordered")

    def __init__(self, packed, keys):
        c = packed.columns
        ids = ordinals(i for i in c.keys if packed.has_object(i))
        object.__setattr__(self, "packed", packed)
        object.__setattr__(self, "anchors", keys)
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "ordered", ordinals(sorted(ids, key=c.peer.__getitem__)))

    def __len__(self):
        return len(self.ids)

    def _key(self, i):
        return StorageId(self.packed.columns.peer[i], "device", i)

    def __iter__(self):
        return map(self._key, self.ids)

    def __getitem__(self, key):
        obj = self.packed.objects[key]
        if not self.packed.has_object(obj.id.ordinal):
            raise KeyError(key)
        return _named_object(obj, self.anchors)

    def _rows(self):
        for i in self.ordered:
            key = self._key(i)
            yield key, self[key]


@dataclass(frozen=True)
class NamedTemplates:
    packed: Packed
    keys: object
    storage: StoragePlan
    messages: object
    publication: object

    @property
    def schedule(self):
        return {"submit_ns": self.packed.hardware["device"]["host_issue_ns"]}

    def output(self, key):
        return self.publication.get(key, complete(key))

    def __call__(self, i):
        rows, storage = self.packed, self.storage
        c, k = rows.columns, self.keys[i]
        prototype = rows.prototypes[c.profile[i]]
        attrs = dict(prototype.attrs, ordinal=i, estimate_ns=c.duration[i], schedule=self.schedule)
        if isinstance(self.messages, DirectMessages):
            if c.rank[i] != c.peer[i]:
                attrs["direct"] = self.messages.key(i)
        elif i in self.messages:
            attrs["direct"] = self.messages[i]
        return replace(prototype, id=k, wave=c.wave[i],
                       requires=tuple(complete(self.keys[p]) for p in c.deps(i)),
                       provides=(self.output(k),), attrs=attrs,
                       allocate=storage.acquire.get(k, ()), release=storage.release.get(k, ()))


class BasePlan(FrozenRecord):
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
    packed: object = None

    @cached_property
    def columns(self):
        return self.packed.columns if self.packed is not None else Columns.project(self)

    @cached_property
    def instructions(self):
        return freeze({t.id:t for rank in self.ranks.values() for t in rank.instructions})

    def sealed(self):
        if self.packed or isinstance(self.order, Items) and self.order.owner is self.columns.handle:
            return self
        columns = self.columns
        ranks = {r: ordinals(columns.index[t.id] for t in ir.instructions)
                 for r, ir in self.ranks.items()}
        return self._project(columns, ranks, self.endpoints, certified(self))

    def _project(self, columns, ranks, endpoints=None, verified=False):
        programs = {r: RankIR(r, Items(columns.handle, ids, "instruction")) for r, ids in ranks.items()}
        plan = replace(self, ranks=programs, order=columns.keys)
        object.__setattr__(plan, "columns", columns)
        object.__setattr__(plan, "instructions", columns.instructions)
        if endpoints is not None:
            object.__setattr__(plan, "endpoints", endpoints)
        if verified:
            certify(plan)
        return plan

    def _named_rows(self, keys, objects):
        rows = self.packed
        storage = StoragePlan.indexed(objects, {}, {}, (), rows.states)
        messages = self.messages
        if not isinstance(messages, DirectMessages):
            messages = freeze({m.call: m for m in messages})
        publication = freeze({s.instruction: s for s in rows.terminals})
        return NamedTemplates(rows, keys, storage, messages, publication)

    def materialize(self):
        """Expose the same launches as explicit rank IR for detailed replay."""
        if not self.packed:
            return self
        c, rows = self.columns, self.packed
        admit("graph.materialize", 2048 * len(c.keys))
        keys = tuple(map(rows.key, c.keys))
        objects = {obj.id: _named_object(obj, keys) for obj in rows.objects.values()
                   if rows.has_object(obj.id.ordinal)}
        template = self._named_rows(keys, objects)
        ranks = defaultdict(list)
        for i, k in enumerate(keys):
            ranks[k.rank].append(template(i))
        return replace(self, ranks={r: RankIR(r, v) for r, v in ranks.items()}, order=keys,
                       packed=None, storage=template.storage, messages=dict(self.messages))

    def _named_view(self):
        """Read the expanded D01 fields over the original physical columns."""
        rows = self.packed
        c = copy(self.columns)
        admit("graph.named", 2048 * len(c.keys) + 8 * len(c.parents))
        ids = c.keys
        keys = Projection(ids, rows.key)
        templates = self._named_rows(keys, NamedObjects(rows, keys))
        ordered, positions = key_order(keys)
        c.handle = NamedRows(templates, ordinals(positions))
        c.keys = Items(c.handle, ids)
        c.index = GeneratedKeys(rows)
        c.ordered = Items(c.handle, ordered)
        c.instructions = RowMap(c.ordered, c.index, templates)
        c.allowed = Projection(ids, lambda _: 0)
        c.group = Projection(ids, lambda _: -1)
        c.optional = c.conditional = ()
        c.publications = tuple(templates.output(keys[i]) for i in ordered
                               if rows.prototypes[c.profile[i]].attrs["traits"].get("publish"))
        header = replace(self, packed=None, storage=templates.storage)
        return header._project(c, _rank_rows(enumerate(c.rank)))

    @cached_property
    def endpoints(self):
        if isinstance(self.messages, DirectMessages):
            endpoints = DirectEndpoints.project(self.messages)
            return freeze(dict(send=endpoints, receive=endpoints))
        direct = {m:self.packed.key(m.call) for m in self.messages} if self.packed else {}
        pairs = {"send":direct.copy(),"receive":direct.copy()}
        for key, template in self.instructions.items():
            if "direct" in template.attrs:
                msg = template.attrs["direct"]
                require(key.rank==msg.source and msg in self.messages and msg not in pairs["send"],
                        "message",msg)
                pairs["send"][msg] = pairs["receive"][msg] = key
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
        admit("signature.ranks", 2**20, ordinary=self.packed is None)
        if isinstance(self.order, Items) and isinstance(self.order.owner, NamedRows):
            from .archive import signature
            pages = {r: journal_digest(ir.instructions, (InstructionId, SignalId)) for r, ir in self.ranks.items()}
            return signature(replace(self, ranks=pages), ordinary=True)
        pages = {r: tuple(ir.instructions.owner.pages(ir.instructions.rows))
                 if isinstance(ir.instructions, Items) else journal_digest(ir.instructions, (InstructionId, SignalId))
                 for r, ir in self.ranks.items()}
        packed = self.packed.fingerprint if self.packed else None
        admit("signature.base", 2**20, ordinary=self.packed is None)
        if not packed and isinstance(self.order, Items) and "columns" in self.__dict__:
            header = replace(self, ranks=pages, order=(), storage=None, messages={}, exchanges=None)
            return self.columns.handle.plan_digest(header)
        return record_digest(replace(self,ranks=pages,packed=packed,storage=packed or self.storage))

    def matches_lock(self, schedule, prepared=None):
        if not isinstance(schedule, Schedule) or schedule.schema not in ("Schedule.v2", "D06.v1"):
            return False
        if schedule.base == self.fingerprint:
            return True
        legacy = schedule.schema == "D06.v1"
        if legacy and (self.packed is not None or self.fixed):
            return False
        if legacy and schedule.base == legacy_record_digest(self, "packed"):
            return True
        if prepared is None:
            return False
        if self.config != digest((self.task, self.training)):
            return False
        from .compiler import task_key
        from ..model.model import prior_parameters

        def prior_graph(graph, added):
            attempts = {key: prior_graph(g, added) for key, g in graph.attempts.items()}
            if added.isdisjoint(graph.metadata) and all(g is graph.attempts[k] for k, g in attempts.items()):
                return graph
            metadata = {k: v for k, v in graph.metadata.items() if k not in added}
            return replace(graph, metadata=metadata, attempts=attempts)

        # Only reconstruct the old binder identity. The candidate must match
        # every byte of the freshly lowered physical plan under that identity.
        root, snapshot = prepared.graph, prepared.snapshot
        if snapshot.implementation.get("graph") != root.fingerprint:
            return False
        # Project one binder revision at a time, preserving every physical
        # launch, access and dependency. Several revisions shared D05.v6.
        for version, added in (
                ("D05.v7", set()),
                ("D05.v7", {"tile_axes"}),
                ("D05.v6", {"row_inputs", "invocation_ports"}),
                ("D05.v6", None),  # Parameter evidence also changed the bundle.
                ("D05.v5", {"port_layouts"}),
                ("D05.v4", set()),
                ("D05.v3", {"row_axes", "row_dims", "row_work", "row_gaps"}),
                ("D05.v2", set())):
            if version == "D05.v7" and not added and not snapshot.row_block:
                continue
            previous = root
            if added is None:
                root, snapshot = prior_parameters(root, snapshot)
            elif added:
                projected = prior_graph(root, added)
                if projected is not root:
                    root = projected
                    snapshot = replace(snapshot, implementation=dict(snapshot.implementation, graph=root.fingerprint))
            if added is None and root is previous:
                continue
            graph = root.at(self.training.get("sequence", 0), self.training.get("attempt", 0))
            task = task_key(snapshot._keys(version).prediction, graph)
            old = replace(self, task=task, config=digest((task, self.training)))
            signature = legacy_record_digest(old, "packed") if legacy else old.fingerprint
            if schedule.base == signature:
                return True
        return False

    @property
    def verified(self):
        result = PlanVerifier().checkBase(self)
        return None if result is self else result


def complete(key):
    return SignalId(key,"done",key.block,"complete")


class DependencyBuilder:
    def __init__(self,machine=None):
        self.machine = machine
        self.packed = None
        self.vector = False
        self.leases = {}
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
        kernels = tuple(kernels)
        require(len(kernels) == len(recovery.calls), "coverage", "kernels", len(kernels), len(recovery.calls))
        self.vector = any(k.implementation.get("vector") for k in kernels)
        admit("graph.templates", 4096 * len(recovery.calls), ordinary=not self.vector)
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
            return DependencyBuilder(self.machine).connect(recovery, kernels, exchanges, task, training, assembled=True)
        if enabled(s.graph):
            lower_precision(self, recovery, linear)
        templates = {k:self.templates[k] for k in linear}
        if self.vector:
            blocks = Blocks(s.mesh.config["hardware"])
            self.packed = blocks.map_ports(s,templates.values())
            self.work = dict(sent=blocks.sent,received=blocks.received,static_execution=blocks.executed)
            self.messages = blocks.messages
        admit("graph.storage", 1024 * len(templates), ordinary=not self.vector)
        storage = StoragePlanner().plan(recovery,templates,self.scratch)
        del templates
        if storage.aliases:
            for before,after,sid in storage.aliases:
                self.edges[after][before] = "alias"
            linear = self._reader_order()
        if s.mesh.config.get("expert_rows"):
            training = dict(training,expert_rows=s.mesh.config["expert_rows"],patterns=s.mesh.config["patterns"])
        if training.get("waves"):
            # Replay rebuilds the mesh without access to the original sample packs.
            training = {**s.mesh.config, **training}
        return self.finish(task, training, storage, exchanges, s.graph, recovery.source, linear, sharded=s)

    def finish(self, task, training, storage, exchanges, graph, source, order, *, sharded=None):
        admit("graph.instructions", 2048 * len(order), ordinary=self.packed is None)
        ranks = defaultdict(list)
        for key in order:
            template = self.templates.pop(key) if sharded else self.templates[key]
            requires = tuple(complete(k) for k in self.edges[key])
            attrs = dict(template.attrs,edges=tuple(self.edges[key].values()))
            cost = measure(sharded,template,self.kernels.get(key),exchanges,storage) if sharded else template.cost
            t = replace(template,requires=requires,attrs=attrs,cost=cost,
                        allocate=storage.acquire.get(key,()),release=storage.release.get(key,()))
            ranks[key.rank].append(t)
        records = {rank:RankIR(rank,seq) for rank,seq in ranks.items()}
        if self.packed:
            self.packed = replace(self.packed,templates=storage)
            for r in self.s.mesh.physical:
                records.setdefault(r,RankIR(r,()))
        messages = self.messages if self.packed else {m.key:m for m in exchanges.messages}
        base = BasePlan(task,digest((task,training)),records,messages,
                        self.packed or storage,exchanges,training,dict(graph.work,**getattr(self,"work",{})),order,source,
                        packed=self.packed)
        if self.packed or PlanVerifier().checkBase(base) is not base:
            return base
        # These dictionaries belong only to this just-verified draft. Release
        # each batch's IR before importing the next batch into native memory.
        ids = _rank_rows((i, key.rank) for i, key in enumerate(base.order))
        header = replace(base, ranks={})
        endpoints = base.endpoints
        object.__setattr__(header, "instructions", dict(base.instructions))
        del base, records, ranks
        columns = Columns.project(header, consume=True)
        return header._project(columns, ids, endpoints, True)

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
        if len(self.templates) % 1024 == 0:
            admit("graph.expand", 4096 * 1024, ordinary=not self.vector)
        phase,wave,stage = meta
        ident = InstructionId(rank,phase,layer,operation,self.counts[rank],block,purpose)
        self.counts[rank] += 1
        t = InstructionTemplate(ident,phase,wave,stage,kind,reads or {},writes or {},
                                OpCost(executedWork=work) if work else _EMPTY_COST,stages,
                                provides=(complete(ident),),attrs=attrs or {})
        for material in t.writes.values():
            require(material not in self.producer,"duplicate_source",ident,material)
            self.producer[material] = ident
        self.templates[ident] = t
        self.edges[ident] = {}
        return ident

    def _kernels(self,recovery,kernels):
        self.first = {}
        endpoints = defaultdict(set)
        occurrences = Counter()
        for call,kp in zip(recovery.calls, kernels):
            local = self.s.calls[call.local]
            if local.node.traits.get("state_copy"):
                kp = replace(kp, effective=MathWork())
            impl = kp.implementation
            kind = "control" if impl.get("control") or kp.blocks else impl.get("kind","compute")
            state = next((v.state for _,v in local.node.outputs.items() if hasattr(v,"state")),None)
            attrs = dict(local=call.local,covered=kp.covered,group=call.group,random_key=call.random_key,
                         route_key=call.route_key,suppress=call.suppress,restore=call.restore,
                         after=call.after,internal=kp.internal,implementation=(impl["id"],impl["version"]),
                         access=impl.get("access",{}),state=state,semantic=local.node.attrs,
                         schedule=impl.get("schedule",{}),expr=kp.expression,traits=local.node.traits)
            if impl.get("vector"):
                attrs["vector"] = kp.executed
            purpose = impl.get("purpose",call.purpose)
            if "chain" in impl:
                attrs.update(traits=impl["traits"],shape=impl["shape"],suppress=purpose=="replay")
            if attrs["traits"].get("norm_owners"):
                attrs["norm_owners"] = tuple(n for n in local.node.attrs["owners"]
                    if (n,local.rank) in self.s.parameters and self.s.parameters[n,local.rank].norm_owner)
            if attrs["traits"].get("projection") == "y" and kp.emitted["m"] != kp.valid["m"]:
                attrs["emitted_rows"] = kp.emitted["m"]
            meta = local.phase, local.wave, local.stage
            layer = local.layer if local.layer is None or local.layer >= 0 else None
            parts = tuple((stage,) for stage in kp.stages) if "chain" in impl else ()
            parts = parts or (kp.stages,)
            traits = local.node.traits
            commit = traits.get("state_commit")
            if commit or (traits.get("state_source") and traits.get("per_wave") and not call.reads):
                # A logical Commit copies one view back to the durable slot.
                # Only the initial read needs a separate retained snapshot.
                block = local.inputs["value"] if commit else local.outputs["value"]
                size = byte_size(block.shape, block.shard.version.dtype)
                device = local.device
                hbm = f"{device}.hbm"
                totals = {f"{hbm}.read": size, f"{hbm}.write": size}
                require(self.machine is not None and totals.keys() <= self.machine.capacities.keys(),
                        "missing_resource", hbm, pending=True)
                if hbm in self.machine.capacities:
                    totals[hbm] = 2 * size
                peaks = {k: self.machine.capacities[k] for k in totals}
                key = dict(device=device, kind="state_copy", size=size, operation=local.op)
                parts = ((dict(key=key, totals=totals, peaks=peaks, effective=peaks, discrete={}),),)
                kind = "copy"
            prev = None
            for n,part in enumerate(parts):
                op = {}
                details = attrs
                if "chain" in impl:
                    op = part[0]["key"]["primitive"] if part else {}
                    attrs["covered"] = local.choice.declaration["covered"] if not n else ()
                    kind = "control" if not part else "collective" if "collective" in op else "compute"
                    if part and (members := part[0]["key"].get("participants")):
                        position = local.node.id, local.wave, purpose, n, op["name"]
                        cursor = position, members, local.rank
                        serial = (*position, occurrences[cursor])
                        occurrences[cursor] += 1
                        endpoints[members,serial,op].add(local.rank)
                        details = dict(attrs, group=("region", members), serial=serial, runtime=dict(joint=True))
                ident = self._add(local.rank,op.get("name",local.op),purpose,meta,kind,layer,
                                  reads=call.reads if not prev else {},writes=call.writes if n+1==len(parts) else {},
                                  stages=() if kp.blocks else part,attrs=details)
                if prev is None:
                    self.first[call.local] = ident
                else:
                    self.edges[ident][prev] = "implementation"
                self.kernels[ident] = kp if not op else replace(kp,executed=MathWork(op.get("flops",0)),
                                                               effective=MathWork(op.get("flops",0)))
                prev = ident
            if kp.workspace and not kp.blocks:
                self.scratch[ident].append(("workspace",kp.workspace,()))
            if call.purpose == "original":
                for key in kp.covered:
                    self.original[key] = ident
        for (members,serial,op), ranks in endpoints.items():
            require(set(members)==ranks,"collective_mismatch",serial,tuple(sorted(ranks)),members)
        self.packet_buffers = {}
        if not any(local.choice.declaration.get("buffers") for local in self.s.calls.values()):
            return
        leaves = defaultdict(list)
        for ident in self.kernels:
            leaves[self.templates[ident].attrs["local"]].append(ident)
        for key, local in self.s.calls.items():
            chain = local.choice.declaration["kernel"]["chain"]
            if chain and len(chain) != len(leaves[key]):
                # A zero-traffic transport emits no service. Retain the positions
                # of all other leaves when converting local indices to signals.
                emitted = iter(leaves[key])
                ident = next(emitted, None)
                projected = []
                for op in chain:
                    stages = self.templates[ident].stages if ident else ()
                    if stages and stages[0]["key"]["primitive"] == op:
                        projected.append(ident)
                        ident = next(emitted, None)
                    else:
                        projected.append(None)
                leaves[key] = projected
        for key, local in self.s.calls.items():
            for left, (inputs, readers, write) in local.choice.declaration.get("packets", {}).items():
                owners = tuple((leaves[k][i], kind, size) for (k,i),kind,size in inputs)
                self.packet_buffers[left,key] = owners, tuple(leaves[k][i] for k,i in readers), leaves[left][write]
            for category, size, start, until in local.choice.declaration.get("buffers", ()):
                first = leaves[key][start]
                last = None if until is None else tuple(leaves[k][i] for k, i in until)
                require(first and (last is None or all(last)), "missing_storage_leaf", key)
                self.scratch[first].append((category, size, last))

    def _exchange(self,index,exchange):
        req = exchange.request
        s = self.s
        local = s.calls.get(req.attributes.get("target"))
        effect = req.attributes.get("effect")
        if effect is not None:
            local = s.calls[effect, None, req.members[0]]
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
        scoped = exchange.rule.get("scope")=="packet"
        phased = "phase_index" in req.attributes
        require(not (copy or phased) or service and service.get("resources",True),
                "missing_service",req.position,pending=True)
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
            if req.attributes.get("row_sum"):
                key.update(arity=len(req.inputs) if message is None else len(req.members),
                           shape=req.attributes["shape"], dtype=req.attributes["dtype"],
                           reduce=message is None or message.reduce)
            stage = dict(service, key=key, discrete=discrete,
                         packet=not scoped and message is not None and message.key.kind != "bitmap")
            if "resources" in service:
                stage.setdefault("effective", service["peaks"])
                if message and message.route:
                    # Cut-through links share one hop. Stored packets traverse hops in order.
                    return tuple(dict(stage, key=dict(key, path=hop.edges), hop=hop, totals=hop.resources)
                                 for hop in message.route.hops)
                stage["totals"] = {r:size for r in service["resources"]}
            return (stage,)

        reductions = req.attributes.get("reduction_inputs", req.inputs)
        bias = False
        if req.kind in ("AllReduce","ReduceScatter") and reductions and req.outputs:
            producer = s.graph.producer(reductions[0].shard.version.value)
            bias = producer.traits.get("projection")=="y" and producer.inputs.get("bias") is not None
        inputs, results = defaultdict(dict), defaultdict(dict)
        for table,port,items in ((inputs,"input",req.inputs),(results,"output",req.outputs)):
            for j,material in enumerate(items):
                table[material.shard.rank][port,j] = material
        for n,rank in enumerate(req.members):
            stage = s.mesh.coordinates[rank][0],local.stage[1] if local else 0
            meta[rank] = phase,wave,stage
            command = "Pack" if req.kind in ("P2P","Direct") else "Submit"
            offered[rank] = self._add(rank,command,"submit",meta[rank],kind,layer, reads=inputs[rank],
                                      attrs=attrs, stages=transfer(req.size, req.kind) if copy else ())
            for prior in req.after:
                regional = self.finished[prior]
                deps = (regional[rank],) if rank in regional else regional.values()
                self.edges[offered[rank]].update(dict.fromkeys(deps,"communication"))
            extra = dict(attrs,normalized_shard=req.kind=="Finalize")
            op = "Unpack" if req.kind in ("P2P","Direct") else req.kind
            work = MathWork()
            if req.kind in ("Direct","ReduceScatter","Accumulate"):
                amount = req.parts[n] if req.parts else req.size
                arity = len(req.members) if req.kind!="Accumulate" else len(inputs[rank])
                work = MathWork(counts={"reduce_bytes":max(0,arity-1)*amount})
            stages = ()
            if req.kind == "Accumulate" and req.attributes.get("row_sum"):
                stages = transfer(work.counts["reduce_bytes"], req.kind)
            end = self._add(rank,op,"complete",meta[rank],kind,layer,writes={} if bias else results[rank],
                            attrs=extra,work=work,stages=stages)
            self.edges[end][offered[rank]] = "communication"
            if discrete and exchange.messages and not scoped:
                engine = discrete.get("engines")
                if self.machine and isinstance(engine,str):
                    device = tuple(self.machine.devices.values())[rank]
                    if device.get("dma",{}).get(engine)==1:
                        token = req.group,rank,engine
                        if token in self.leases:
                            self.edges[offered[rank]][self.leases[token]] = "lease"
                        self.leases[token] = end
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
            if req.kind == "Expand" and not results[rank]:
                self.scratch[offered[rank]].append(("idle_receive",req.size,(end,)))
            if req.kind in ("Accumulate","Finalize","Direct") or req.purpose=="gradient":
                self.scratch[offered[rank]].append(("accumulator",req.size,(end,)))
            ends[rank] = end
            if effect is not None:
                origin = self.original[effect,None,rank]
                if req.attributes.get("publish"):
                    self.edges[origin][end] = "effect"
                    submit = self.templates[offered[rank]]
                    reads = tuple(self.templates[origin].reads.values())
                    self.templates[submit.id] = replace(submit,attrs=dict(submit.attrs,after=reads))
                else:
                    self.edges[offered[rank]][origin] = "effect"
                    self.effects[origin] = end
        if "endpoints" in req.attributes:
            left,right = req.attributes["endpoints"]
            origin,consumer = self.original[left],self.first[right]
            self.edges[offered[origin.rank]][origin] = "data"
            self.edges[consumer][ends[consumer.rank]] = "receive"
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
            start, consumers, owners = send, (), ()
            if endpoints := req.attributes.get("endpoints"):
                left, right = endpoints
                owners, consumers, start = self.packet_buffers.get(
                    endpoints, ((), (self.original[right],), self.original[left]))
            if owners and sum(n for _, _, n in owners) == msg.wire:
                for producer, kind, size in owners:
                    slots_at_start = self.scratch[producer]
                    index = next(i for i, row in enumerate(slots_at_start) if row[:2] == (kind,size))
                    slots_at_start[index] = kind,size,(*slots_at_start[index][2],send)
            else:
                self.scratch[start].append(("send",msg.wire,(receive,)))
            if buffers and k.kind == "data":
                slots[dst].append((send, receive, msg.wire))
            else:
                self.scratch[entry[dst]].append(("receive",msg.wire,(receive,exit_[dst],*consumers)))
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
        if req.kind=="Direct":
            for rank,end in ends.items():
                acc = self._add(rank,"LocalSum","reduce",meta[rank],"compute",layer,attrs=attrs)
                self.edges[acc][end] = "reduction"
                ends[rank] = acc
        if bias:
            for rank,old in ends.items():
                source = next(m for m in reductions if m.shard.rank==rank)
                parent = self.templates[self.producer[source]]
                reads = dict(parent.reads)
                operands = {p:reads.pop(p) for p in parent.reads if p[-1]=="bias"}
                self.templates[parent.id] = replace(parent,reads=reads)
                output = next(iter(results[rank].values()))
                elements = prod(axis.valid for axis in output.shard.indices)
                add = self._add(rank,"Bias","post_reduce",meta[rank],"compute",layer,reads=operands,
                                writes=results[rank],attrs=attrs,work=MathWork(counts={"add":elements}))
                self.edges[add][old] = "reduction"
                ends[rank] = add

    def _dispatch(self):
        """Connect each logical gate slot to the sender and the selected VJP kernel."""
        patterns = [p for p in self.s.mesh.config.get("patterns", ()) if p.statistics.get("weighting")]
        if not patterns:
            return
        # A short position prefix is valid only for a single routed layer in the wave.
        ports = {p.requests[0].position[1:-2]: defaultdict(dict) for p in patterns}
        for key, ident in self.original.items():
            local = self.s.calls[key]
            port = local.node.traits.get("route_port")
            if port:
                wave, rank = key[1:]
                group = ports.get((wave, local.layer), ports.get((wave,)))
                if group is not None:
                    group[port][rank] = ident
        for pattern in patterns:
            weighting = pattern.statistics["weighting"]
            locations = ports[pattern.requests[0].position[1:-2]]
            positions = {req.purpose:req.position for req in pattern.requests}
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
                # A mixed rank contributes its own partial result before the
                # return transfer. Its readers need the completed remote slots
                # too, but delaying the producer itself would create a cycle.
                if not inputs and source != dest and dest in locations[op]:
                    local = locations[op][dest]
                    done = self.finished[position][dest]
                    require(self.effects.setdefault(local, done) == done, "dispatch_layout", local)
                if not readers and (inputs or not active.get(dest)):
                    readers = (op,)
                for reader in readers:
                    if dest in locations[reader]:
                        self.edges[locations[reader][dest]][self.finished[position][dest]] = "route"

            for op in ("weighted_output","gate_gradient","expert_gradient"):
                for rank,ident in locations[op].items():
                    t = self.templates[ident]
                    attrs = dict(t.attrs,route_slots=tuple(active[rank]),weighting=weighting)
                    if active[rank]:
                        self.templates[ident] = replace(t,attrs=attrs)
                    else:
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
                    gradient = "gate_gradient" if source in locations["gate_gradient"] else "expert_gradient"
                    route("dz", source, dest, gradient, "dy", readers=("gate_gradient", "expert_gradient"))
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
        if not self.ex.migration:
            return
        mesh = self.s.mesh
        waves = defaultdict(list)
        for key, t in self.templates.items():
            waves[key.rank, t.wave].append(key)
        for mig in self.ex.migration:
            for stage in range(mesh.dims["P"]):
                for tp in range(mesh.dims["T"]):
                    rank = mesh.rank(stage,mig.member,tp)
                    before = waves[rank, mig.wave-1]
                    after = waves[rank, mig.wave]
                    added = []
                    for name in mig.kinds:
                        new = self._add(rank,name,"migration",("source",mig.wave,(stage,0)),
                                        "copy",attrs={"migration":mig})
                        self.edges[new].update(dict.fromkeys(before, "migration"))
                        added.append(new)
                        before = [new]
                    for key in after:
                        self.edges[key][new] = "migration"
                    after.extend(added)

    def _read(self, key, source, reason):
        self.edges[key][source] = reason
        if source in self.effects:
            self.edges[key][self.effects[source]] = "effect"

    def _readers(self):
        waits = self.s.mesh.config.get("wait_for",{})
        drains = defaultdict(list)
        for key, t in self.templates.items():
            if t.phase == "backward" or key.purpose == "replay" or t.attrs.get("traits", {}).get("writes"):
                drains[key.rank].append(key)
        for key,t in self.templates.items():
            traits = t.attrs.get("traits", {})
            for material in (*t.reads.values(),*t.attrs.get("after",())):
                require(material in self.producer,"no_producer",key,material)
                src = self.producer[material]
                reason = "effect" if material.shard.version.dtype=="effect" else "data"
                if traits.get("reduction"):
                    reason = "reduction"
                self._read(key, src, reason)
            for _,mode,_,signal,_,_ in t.attrs.get("regions",()):
                if mode=="read":
                    self._read(key,signal,"region")
                    if signal in self.reuse:
                        self.edges[self.reuse[signal]][key] = "reuse"
            if traits.get("wait_forward"):
                node = self.s.calls[t.attrs["local"]].node
                if node.forward is not None:
                    fwd = self.original[node.forward.index,t.wave,key.rank]
                    self.edges[key][fwd] = "loss"
            if traits.get("publish") and t.attrs.get("local"):
                self.edges[key].update(dict.fromkeys(drains[key.rank], "drain"))
            expr = t.attrs.get("expr")
            if expr:
                for scalar in expr.symbols:
                    origin = scalar.value_id.node.index,t.wave,key.rank
                    self.edges[key][self.original[origin]] = "dynamic"
            if waits:
                for idx in t.attrs.get("covered",()):
                    for before in waits.get(idx[0],()):
                        self.edges[key][self.finished[before][key.rank]] = "communication"


class PlanVerifier:
    def checkBase(self,base):
        if certified(base):
            return base
        failure = self.validate(base)
        if failure is not None:
            return failure
        certify(base)
        return base

    def validate(self,base):
        try:
            if base.packed is not None:
                require(base.storage==base.packed,"storage","columns")
                base.packed.validate(base)
            storage = base.packed.templates if base.packed else base.storage
            seq = base.instructions
            count = sum(len(ir.instructions) for ir in base.ranks.values())
            require(count == len(seq) == len(base.order) and set(seq)==set(base.order),"coverage","rank_ir")
            signals = set()
            produced = {}
            endpoints = base.endpoints
            for rank,ir in base.ranks.items():
                require(type(rank) is int and rank == ir.rank and all(t.id.rank == rank for t in ir.instructions),
                        "rank", rank)
            for key,t in seq.items():
                for signal in t.provides:
                    require(signal.instruction == key and signal not in signals, "signal", key, signal)
                    signals.add(signal)
                for material in t.writes.values():
                    require(material not in produced,"duplicate_source",key,material)
                    require(material.shard.rank==key.rank,"rank",key)
                    produced[material] = key
                for port in (*t.cost.inputs.values(),*t.cost.outputs.values()):
                    require(len(port.shape) == len(port.physical) and port.valid == prod(port.shape)
                            and port.elements == prod(port.physical)
                            and all(0 <= a <= b for a,b in zip(port.shape,port.physical)), "shape",key,port)
            prepare_graph(TopologicalSorter({key:t.predecessors for key,t in seq.items()}),"dependencies")
            if not isinstance(base.messages, DirectMessages):
                for msg in base.messages:
                    require(msg in endpoints["send"] and msg in endpoints["receive"],"missing_receive",
                            (msg.group,msg.call,msg.round,msg.block),msg)
            allocations = 0
            for key,t in seq.items():
                require(t.allocate == storage.acquire.get(key, ()) and t.release == storage.release.get(key, ()),
                        "storage", key)
                if t.allocate:
                    allocations += len(t.allocate)
                    require(len(set(t.allocate)) == len(t.allocate) and
                            all(sid in storage.objects and storage.objects[sid].acquire == key for sid in t.allocate),
                            "storage", key)
                # A many-input reduction needs one membership index, not a
                # fresh traversal of every prerequisite at every input port.
                parents = set()
                for sig in t.requires:
                    require(sig in signals, "signal", key, sig)
                    parents.add(sig.instruction)
                for port,mat in t.reads.items():
                    if mat not in produced:
                        same = [x for x in produced if x.shard.version.value==mat.shard.version.value]
                        raise Incompatible("version" if same else "no_producer",key,port,mat)
                    require(produced[mat] in parents,"no_producer",key,port)
                    require(mat.shard.reduction!="sum" or key.purpose=="submit","partial",key,port)
                for i, (port, mode, mat, signal, lo, hi) in enumerate(t.attrs.get("regions", ())):
                    # StoragePlanner records regions first, including packet-buffer reads.
                    accesses = storage.accesses.get(key, ())
                    require(mat in produced and mode in ("read", "write") and i < len(accesses), "region", key, mat)
                    access = accesses[i]
                    require((port, mode, mat, (lo, hi)) == (access.port, access.mode, access.material, access.interval)
                            and 0 <= lo <= hi <= storage.objects[access.storage].size, "region", key, mat)
                    if mode == "read":
                        require(signal in parents, "region", key, signal)
                    else:
                        require(produced[mat] == t.attrs["parent"] and key in seq[produced[mat]].predecessors,
                                "region", key, mat)
                if t.attrs.get("traits", {}).get("aggregate"):
                    gradients = [v for port,v in t.reads.items() if port[-1]=="gradient"]
                    require(gradients,"gradient_coverage",key)
                    require(len(gradients)==len(set(gradients)),"duplicate_gradient",key)
            require(allocations == len(storage.objects), "storage", "allocations")
            # Expanded row blocks can read the same buffer through several ports.
            releases = Counter((sid, k) for k, ids in storage.release.items() for sid in ids)
            for sid, item in storage.objects.items():
                require(item.id == sid and item.acquire in seq and all(k in seq for k in item.release),"storage",sid)
                for k in item.release:
                    releases[sid, k] -= 1
            require(not any(releases.values()), "storage", "releases")
            for first,last,sid in storage.aliases:
                require(first in seq[last].predecessors,"alias",sid)
        except Incompatible as exc:
            return replace(exc.failure,work=base.work)
        except (TypeError,ValueError,LookupError,AttributeError) as exc:
            return Incompatible("schema","base",str(exc)).failure
