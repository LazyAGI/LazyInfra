"""Symbolic allocation conditions, alias dependencies and per-instruction accounting."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from itertools import product
from math import prod
from types import SimpleNamespace

from ..common.contracts import Record, StorageId, require
from ..common.encoding import BITS, byte_size
from ..model.graph import MathWork
from ..model.precision import layout


@dataclass(frozen=True)
class StorageObject(Record):
    id: StorageId
    category: str
    size: int
    acquire: object
    release: tuple
    persistent: bool = False
    name: object = None
    dtype: object = None
    expression: object = None


@dataclass(frozen=True)
class Access(Record):
    material: object
    storage: StorageId
    port: object
    mode: str
    interval: tuple
    logical: int
    requested: int
    count: int = 1
    transactions: tuple = ()
    actual: object = None
    scope: object = None


@dataclass(frozen=True)
class StoragePlan(Record):
    objects: Mapping
    bindings: Mapping
    accesses: Mapping
    aliases: tuple
    states: Mapping
    acquire: Mapping
    release: Mapping

    def coexist(self, materials):
        unique = {self.bindings[m] for m in materials}
        return sum(self.objects[k].size for k in unique)


@dataclass(frozen=True)
class PortCost(Record):
    role: str
    shape: tuple
    physical: tuple
    dtype: str
    valid: int
    elements: int
    logical: int
    size: int
    material: object


@dataclass(frozen=True)
class ParameterCost(Record):
    name: str
    global_elements: int
    compute: int
    resident: int
    dtype: str
    storage: StorageId
    formats: Mapping


@dataclass(frozen=True)
class OpCost(Record):
    inputs: Mapping = field(default_factory=dict)
    outputs: Mapping = field(default_factory=dict)
    parameters: Mapping = field(default_factory=dict)
    effectiveWork: MathWork = field(default_factory=MathWork)
    executedWork: MathWork = field(default_factory=MathWork)
    accesses: tuple = ()
    allocations: tuple = ()
    exchanges: tuple = ()
    sources: tuple = ()
    expression: object = None

    @property
    def logical(self):
        return sum(a.logical for a in self.accesses)

    @property
    def requested(self):
        return sum(a.requested for a in self.accesses)


def transactions(shape, strides, offset, width, line):
    """Exact line runs for affine physical addresses, including zero-stride dimensions."""
    require(line > 0 and len(shape)==len(strides), "stride", (shape,strides))
    if prod(shape)==0:
        return ()
    axes = [(size,step) for size,step in zip(shape,strides) if step and size > 1]
    span = 1
    while axes and axes[-1][1] == span:
        span *= axes.pop()[0]
    touched = set()
    for coord in product(*(range(n) for n,_ in axes)):
        start = offset + sum(i*stride for i,(_,stride) in zip(coord,axes))
        touched.update(range(start*width//line, ((start+span)*width-1)//line+1))
    return tuple(sorted(touched))


def alias_edges(accesses):
    """Input order is a legal generation order. A write closes overlapping previous uses."""
    history = defaultdict(list)
    edges = []
    for instruction, records in accesses.items():
        for item in records:
            if item.mode == "write":
                for prior, other in history[item.storage]:
                    a,b = other.interval
                    c,d = item.interval
                    if prior != instruction and a < d and c < b:
                        edges.append((prior,instruction,item.storage))
            history[item.storage].append((instruction,item))
    return tuple(dict.fromkeys(edges))


class StoragePlanner:
    def plan(self, values, accesses, scratch):
        """values is a recovery plan, accesses maps instruction ids to lowered templates."""
        self.objects = {}
        self.bindings = {}
        self.states = {}
        self.views = {}
        self.s = values.sharded
        self.accesses = defaultdict(list)
        self.uses = defaultdict(list)
        cfg = self.s.mesh.config
        self.formats = cfg.get("formats",{})
        self.retained = set(values.retained)
        self.physical = {}
        self.access_bytes = {}
        per_rank = defaultdict(list)
        for key,t in accesses.items():
            per_rank[key.rank].append(key)
        for (name,rank),layout in self.s.parameters.items():
            ref = self.s.graph.parameters[name]
            metadata = self.s.graph.metadata.get("states",{}).get(name,{"weight":(ref.dtype,"logical")})
            for role,(dtype,_) in metadata.items():
                fmt = self.formats.get(name,{}).get("store" if role=="weight" else role)
                n = byte_size((layout.resident.extent,),dtype,fmt)
                sid = self._new(rank,"device",role,n,per_rank[rank][0],True,name,dtype)
                self.states[rank,name,role] = sid
        for key,t in accesses.items():
            self._writes(key,t)
        self.precision_buffers = {}
        for key,t in accesses.items():
            for category, n, until in scratch.get(key,()):
                if n:
                    sid = self._new(key.rank,"device",category,n,key)
                    self.uses[sid].extend((key,*until))
                    if category.startswith("precision_") and "precision" in t.attrs:
                        self.precision_buffers[t.attrs["precision"]["precision_id"], category] = sid
            self._access(key,t)
        # Async source references survive submission until that endpoint has drained.
        complete = {(t.attrs["index"],k.rank):k for k,t in accesses.items()
                    if k.purpose=="complete" and "index" in t.attrs}
        for key,t in accesses.items():
            if key.purpose=="submit":
                end = complete[t.attrs["index"],key.rank]
                for material in t.reads.values():
                    if material in self.bindings:
                        self.uses[self.bindings[material]].append(end)
        acquire,release = defaultdict(list),defaultdict(list)
        for sid,item in self.objects.items():
            uses = tuple(dict.fromkeys(self.uses[sid]))
            if not item.persistent:
                require(uses, "unreferenced", sid)
            self.objects[sid] = replace(item,release=uses)
            acquire[item.acquire].append(sid)
            for key in uses:
                release[key].append(sid)
        return StoragePlan(self.objects,self.bindings,self.accesses,alias_edges(self.accesses),
                           self.states,acquire,release)

    def _new(self,rank,domain,category,n,first,persistent=False,name=None,dtype=None,expression=None):
        sid = StorageId(rank,domain,len(self.objects))
        self.objects[sid] = StorageObject(sid,category,n,first,(),persistent,name,dtype,expression)
        return sid

    def _writes(self,key,t):
        graph = self.s.graph
        for port,m in t.writes.items():
            v = m.shard.version
            if v.dtype == "effect":
                continue
            tag = v.value
            origin = graph.producer(tag)
            name = origin.attrs.get("name")
            shape = tuple(i.extent for i in m.shard.indices)
            fmt = None
            if tag in graph.values.aliases and m.purpose in ("original","replay"):
                base_id = graph.values.aliases[tag]
                base = next((src for src in t.reads.values() if src.shard.version.value == base_id),None)
                require(base in self.bindings,"alias",key,tag)
                sid = self.bindings[base]
                offsets = self.views.get(base,(0,()))[0]
                stride = origin.attrs.get("strides")
                if not stride:
                    stride = tuple(prod(shape[i+1:]) for i in range(len(shape)))
                offset = offsets + origin.attrs.get("offset",origin.attrs.get("index",0))
                end = offset+1+sum((n-1)*step for n,step in zip(shape,stride)) if prod(shape) else offset
                require(byte_size((end,),v.dtype) <= self.objects[sid].size,"alias",key)
                self.views[m] = (offset,stride)
            elif origin.op=="Parameter" and m.purpose=="original":
                sid = self.states[key.rank,name,"weight"]
                shape = (self.s.parameters[name,key.rank].resident.extent,)
            elif origin.op=="Aggregate" and m.purpose=="original" and (key.rank,name,"gradient") in self.states:
                sid = self.states[key.rank,name,"gradient"]
                shape = (self.s.parameters[name,key.rank].resident.extent,)
            else:
                category = {"expand":"expanded","offload":"offload","fetch":"fetch",
                            "copy":"copy","receive":"receive","gradient":"gradient",
                            "replay":"replay"}.get(m.purpose,"retained" if m in self.retained else "activation")
                if origin.op=="Parameter":
                    fmt = self.formats.get(name,{}).get("compute")
                if t.attrs.get("normalized_shard") and t.attrs.get("name"):
                    shape = (self.s.parameters[t.attrs["name"],key.rank].resident.extent,)
                if t.attrs.get("emitted_rows") is not None and shape:
                    shape = (t.attrs["emitted_rows"],*shape[1:])
                spec = t.attrs.get("storage_formats", {}).get(port)
                dtype = v.dtype
                if spec:
                    physical = layout(shape, spec["format"], spec)
                    n, dtype = physical["bytes"], physical["dtype"].upper()
                else:
                    n = byte_size(shape,v.dtype,fmt)
                sid = self._new(key.rank,m.domain,category,n,key,False,name,dtype,t.attrs.get("expr"))
                if spec:
                    self.access_bytes[sid] = physical["access_bytes"]
            self.bindings[m] = sid
            self.physical[m] = shape

    def _access(self,key,t):
        audit = t.attrs.get("precision", {})
        for mode,ports in (("read",t.reads),("write",t.writes)):
            for port,m in ports.items():
                v = m.shard.version
                if v.dtype == "effect":
                    continue
                require(m in self.bindings,"no_producer",key,port)
                if mode == "read" and audit:
                    name = port[-1] if port[0] == t.attrs["local"] else f"{port[0][0]}.{port[-1]}"
                    trace = audit["inputs"].get(name)
                    if trace and trace["reused"]:
                        category = "precision_weight_cache" if trace["weight"] else "precision_cache"
                        sid = self.precision_buffers[trace["producer"], category]
                        n = trace["result"]["access_bytes"]
                        self.accesses[key].append(Access(m, sid, port, mode, (0,n), n, n))
                        self.uses[sid].append(key)
                        continue
                sid = self.bindings[m]
                item = self.objects[sid]
                shape = tuple(i.valid for i in m.shard.indices)
                if item.persistent or t.attrs.get("normalized_shard"):
                    shape = self.physical[m]
                sliced = False
                if mode=="read" and "local" in t.attrs and port[0] in self.s.calls:
                    block = self.s.calls[port[0]].inputs[port[1]]
                    if prod(block.shape)<prod(shape) and not item.persistent:
                        shape = block.shape
                        sliced = True
                interval = (0,item.size)
                lines = ()
                if m in self.views:
                    start, strides = self.views[m]
                    width = BITS[v.dtype]//8
                    stop = start+1+sum((n-1)*step for n,step in zip(shape,strides)) if prod(shape) else start
                    interval = start*width,stop*width
                    lines = transactions(shape,strides,start,width,self.s.mesh.config.get("line",128))
                spec = t.attrs.get("access",{}).get(port[-1] if isinstance(port,tuple) else port,{})
                control = key.operation in ("View","Element","Parameter","Input")
                logical = 0 if control else byte_size(shape,v.dtype)
                count = spec.get("count",1)
                default = logical if m in self.views or sliced else self.access_bytes.get(sid, item.size)
                requested = 0 if control else spec.get("bytes",default)*count
                observed = spec.get("actual") if spec.get("scope") and spec.get("verified") else None
                record = Access(m,sid,port,mode,interval,logical,requested,count,
                                lines,observed,spec.get("scope"))
                self.accesses[key].append(record)
                self.uses[sid].append(key)
        # Each materialized conversion result is written once and consumed once.
        # Subsequent cache hits are ordinary reads on the consuming instruction.
        for kind, size in audit.get("intermediates", ()):
            if size:
                category = "precision_" + kind
                sid = self.precision_buffers[audit["precision_id"], category]
                for mode in ("write", "read"):
                    self.accesses[key].append(Access(None, sid, category, mode, (0,size), size, size))
        owner = t.attrs.get("state")
        if key.operation in ("Elementwise","MatrixUpdate","Refresh","Initialize","PreviousState"):
            for (rank,name,role),sid in self.states.items():
                if (rank,name) != (key.rank,owner):
                    continue
                if key.operation == "Refresh" and role not in ("master","weight"):
                    continue
                modes = []
                if key.operation == "Refresh":
                    modes = ["write" if role=="weight" else "read"]
                elif key.operation in ("Initialize","PreviousState"):
                    modes = ["write"]
                else:
                    if role not in ("gradient","weight"):
                        modes.append("read")
                    if role != "gradient":
                        modes.append("write")
                for mode in modes:
                    n = self.objects[sid].size
                    self.accesses[key].append(Access(None,sid,role,mode,(0,n),n,n))
                    self.uses[sid].append(key)


class CostBuilder:
    def __init__(self,sharded=None,template=None):
        self.sharded = sharded
        self.template = template

    def measure(self, local, kernelPlan, exchanges, storage):
        s,template = self.sharded,self.template
        if template is None:
            # Inspect a standalone original local invocation by its exact logical ports.
            match = next((k for k,rows in storage.accesses.items() if k.purpose=="original"
                          and any(isinstance(a.port,tuple) and a.port[0]==local.key for a in rows)),None)
            require(match is not None,"no_producer",local.key)
            def ports(mode):
                return {a.port:a.material for a in storage.accesses[match]
                        if a.material is not None and a.mode==mode}
            template = SimpleNamespace(id=match,reads=ports("read"),writes=ports("write"),attrs={})
        key = template.id
        params = {}
        fields = []
        for mode, ports in (("read",template.reads),("write",template.writes)):
            details = {}
            for port,material in ports.items():
                v = material.shard.version
                if v.dtype=="effect":
                    continue
                axes = material.shard.indices
                valid = tuple(i.valid for i in axes)
                physical = tuple(i.extent for i in axes)
                if kernelPlan and isinstance(port,tuple) and (s is not None or port[0]==local.key):
                    c = s.calls[port[0]] if s is not None else local
                    block = (c.inputs if mode=="read" else c.outputs)[port[1]]
                    valid,physical = block.shape,block.physical
                sid = storage.bindings[material]
                obj = storage.objects[sid]
                if s is not None:
                    ref = s.graph.values[v.value]
                else:
                    pack = local.node.inputs if mode=="read" else local.node.outputs
                    ref = next((r for label,r in pack.items() if str(label)==port[-1]),None)
                param = getattr(getattr(ref,"spec",None),"parameter",None)
                if param and s is None:
                    weight = storage.states[key.rank,param.name,"weight"]
                    item = storage.objects[weight]
                    resident = item.size*8//BITS[item.dtype]
                    params[param.name] = ParameterCost(param.name,prod(param.shape),prod(valid),
                                                       resident,param.dtype,weight,{})
                elif param and (param.name,key.rank) in s.parameters:
                    pl = s.parameters[param.name,key.rank]
                    fmt = s.mesh.config.get("formats",{}).get(param.name,{})
                    params[param.name] = ParameterCost(param.name,prod(param.shape),prod(pl.shape),
                                                       pl.resident.valid,param.dtype,
                                                       storage.states[key.rank,param.name,"weight"],fmt)
                dtype = obj.dtype if "storage_formats" in template.attrs or "precision" in template.attrs else v.dtype
                details[port] = PortCost(mode,valid,physical,dtype,prod(valid),prod(physical),
                                         byte_size(valid,v.dtype),obj.size,material)
            fields.append(details)
        indexes = {exchanges.bindings[m] for m in (*template.reads.values(),*template.writes.values())
                   if m in exchanges.bindings}
        if "index" in template.attrs:
            indexes.add(template.attrs["index"])
        if "message" in template.attrs:
            links = (template.attrs["message"],)
        else:
            links = tuple(m.key for i in sorted(indexes)
                          for m in (*exchanges.calls[i].control,*exchanges.calls[i].messages)
                          if key.rank in (m.key.source,m.key.destination))
        effective = kernelPlan.effective if kernelPlan else MathWork()
        executed = kernelPlan.executed if kernelPlan else template.cost.executedWork
        return OpCost(*fields,params,effective,executed,storage.accesses.get(key,()),
                      storage.acquire.get(key,()),links,kernelPlan.covered if kernelPlan else (),
                      kernelPlan.expression if kernelPlan else None)
