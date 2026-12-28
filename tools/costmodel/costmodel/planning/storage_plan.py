"""Symbolic allocation conditions, alias dependencies and per-instruction accounting."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import field, replace
from functools import cached_property
from itertools import product
from math import prod

from ..common.contracts import FrozenRecord, StorageId, require
from ..common.encoding import BITS, byte_size
from ..model.graph import MathWork
from ..model.model import _injective
from ..model.precision import layout
from .layout import parameter_storage


class StorageObject(FrozenRecord):
    id: StorageId
    category: str
    size: int
    acquire: object
    release: tuple
    persistent: bool = False
    name: object = None
    dtype: object = None
    expression: object = None


class Access(FrozenRecord):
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


class StoragePlan(FrozenRecord):
    objects: Mapping
    bindings: Mapping
    accesses: Mapping
    aliases: tuple
    states: Mapping
    acquire: Mapping
    release: Mapping

    @cached_property
    def initial(self):
        """Physical owners present at entry, independent of their template anchor."""
        owners = set(self.states.values())
        # Replicated regions declare their permanent reservations in bytes.
        # Weight conversions and published outputs instead start at their writer.
        for sid, obj in self.objects.items():
            if obj.category == "W" or (obj.persistent and not obj.release
                                       and obj.category in ("parameter", "gradient", "optimizer", "host")):
                owners.add(sid)
        return tuple(sorted(owners, key=lambda sid: (sid.device, sid.domain, sid.ordinal)))

    @classmethod
    def indexed(cls, objects, bindings, accesses, aliases, states):
        acquire, release = defaultdict(list), defaultdict(list)
        for sid, item in objects.items():
            acquire[item.acquire].append(sid)
            for key in item.release:
                release[key].append(sid)
        return cls(objects, bindings, accesses, aliases, states, acquire, release)


class PortCost(FrozenRecord):
    role: str
    shape: tuple
    physical: tuple
    dtype: str
    valid: int
    elements: int
    logical: int
    size: int
    material: object


class ParameterCost(FrozenRecord):
    name: str
    global_elements: int
    compute: int
    resident: int
    dtype: str
    storage: StorageId
    formats: Mapping


class OpCost(FrozenRecord):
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


def _view_interval(shape, strides, offset, width, capacity):
    """The offset labels a view, but addresses no byte if any dimension is empty."""
    start = offset * width
    if 0 in shape:
        boundary = min(start, capacity)
        return boundary, boundary
    span = 1 + sum((n - 1) * step for n, step in zip(shape, strides, strict=True))
    return start, start + span * width


def transactions(shape, strides, offset, width, line):
    """Exact line runs for affine physical addresses, including zero-stride dimensions."""
    require(type(line) is int and line > 0 and type(width) is int and width > 0 and
            len(shape) == len(strides) and all(type(v) is int and v >= 0 for v in (*shape, *strides, offset)),
            "stride", (shape, strides, offset, width, line))
    if prod(shape)==0:
        return ()
    axes = sorted(((step, n) for n, step in zip(shape, strides) if step and n > 1), reverse=True)
    span = 1
    while axes and axes[-1][0] == span:
        span *= axes.pop()[1]
    if not axes:
        return tuple(range(offset * width // line, ((offset + span) * width - 1) // line + 1))
    touched = set()
    for coord in product(*(range(n) for _, n in axes)):
        start = offset + sum(i*stride for i,(stride,_) in zip(coord,axes))
        touched.update(range(start*width//line, ((start+span)*width-1)//line+1))
    return tuple(sorted(touched))


def alias_edges(accesses, states=()):
    """Input order is a legal generation order. A write closes overlapping previous uses."""
    history = defaultdict(list)
    edges = []
    for instruction, records in accesses.items():
        for item in records:
            if item.interval[0] == item.interval[1]:
                continue
            if item.mode == "write":
                c, d = item.interval
                pending = []
                for prior, other in history[item.storage]:
                    a, b = other.interval
                    if prior != instruction and a < d and c < b:
                        edges.append((prior,instruction,item.storage))
                    # State writes can be conditional (initialization or skipped
                    # updates). Only transient storage has an unconditional writer.
                    if item.storage in states or a < c or d < b:
                        pending.append((prior, other))
                history[item.storage] = pending
            history[item.storage].append((instruction,item))
    return tuple(dict.fromkeys(edges))


class StoragePlanner:
    state_modes = {"refresh":{"weight":("write",),"master":("read",)}, "initialize":{None:("write",)},
                   "update":{"weight":("write",),"gradient":(),None:("read","write")}}

    def plan(self, values, accesses, scratch):
        """values is a recovery plan, accesses maps instruction ids to lowered templates."""
        self.objects = {}
        self.bindings = {}
        self.states = {}
        self.by_owner = defaultdict(dict)
        self.view = values.view
        self.s = values.sharded
        self.accesses = defaultdict(list)
        self.uses = defaultdict(list)
        self.formats = self.s.mesh.config.get("formats",{})
        self.retained = set(values.retained)
        self.physical = {}
        self.access_bytes = {}
        first = {key.rank:key for key in reversed(tuple(accesses))}
        self.weight_views = {}
        self.frozen_initial = {}
        self.initial_edges = []
        owners = {}
        sources = {node.attrs["name"]: node.outputs["value"].value_id for node in self.s.graph.calls
                   if node.traits.get("parameter")}
        for (name,rank),local in self.s.parameters.items():
            ref = self.s.graph.parameters[name]
            metadata = self.s.graph.metadata.get("states",{}).get(name,{"weight":(ref.dtype,"logical")})
            for role,(dtype,_) in metadata.items():
                fmt = self.formats.get(name,{}).get("store" if role=="weight" else role)
                n = byte_size((local.resident.extent,),dtype,fmt)
                tensor = parameter_storage(self.s.graph, sources[name], local, fmt) if role == "weight" else None
                if tensor:
                    require(dtype == ref.dtype, "storage_dtype", name, dtype, ref.dtype, pending=True)
                    owner = rank, tensor["storage"]
                    n = tensor["storage_bytes"]
                    if owner not in owners:
                        owners[owner] = self._new(rank,"device",role,n,first[rank],True,name,dtype)
                    sid = owners[owner]
                    require(self.objects[sid].size == n, "alias", name)
                    logical = byte_size(ref.shape, dtype)
                    if ref.frozen and (n != logical or tensor["offset"] or self.s.graph.metadata.get("shared_storage")
                                       or not _injective(ref.shape, tensor["stride"])):
                        self.frozen_initial[sid] = None
                    elif n != logical or tensor["offset"]:
                        self.weight_views[rank,name] = ref, tensor
                else:
                    sid = self._new(rank,"device",role,n,first[rank],True,name,dtype)
                self.states[rank,name,role] = self.by_owner[rank,name][role] = sid
        self.slots = self.s.graph.metadata.get("state_slots", {})
        self.buffers = {}
        if self.slots:
            for call in self.s.calls.values():
                if not call.node.traits.get("state_source"):
                    continue
                source = call.node.outputs["value"]
                slot = self.slots[source.value_id]
                owner = call.rank, slot["owner"], "buffer"
                if owner not in self.states:
                    self.states[owner] = self._new(call.rank, "device", "buffer", slot["size"],
                                                   first[call.rank], True, slot["owner"], source.spec.dtype)
                self.states[call.rank, slot["name"], "buffer"] = self.states[owner]
                self.buffers[slot["name"]] = source.spec, slot
        for key,t in accesses.items():
            self._writes(key,t)
        self.precision_buffers = {}
        self.receives = {}
        for key,t in accesses.items():
            for category, n, until in scratch.get(key,()):
                if n:
                    domain = "host" if category == "host" else "device"
                    sid = self._new(key.rank,domain,category,n,key,until is None)
                    if until is None:
                        continue
                    self.uses[sid].extend((key,*until))
                    if category == "handoff":
                        for owner, mode in ((key, "write"), (until[0], "read")):
                            self._touch(owner,sid,category,mode,n)
                    if category == "receive":
                        self.receives.update((k, sid) for k in until if k.purpose == "receive")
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
        for sid,item in self.objects.items():
            uses = tuple(dict.fromkeys(self.uses[sid]))
            require(item.persistent or uses,"unreferenced",sid)
            self.objects[sid] = replace(item,release=uses)
        aliases = (*self.initial_edges, *alias_edges(self.accesses, set(self.states.values())))
        return StoragePlan.indexed(self.objects, self.bindings, self.accesses, aliases, self.states)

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
            slot = self.slots.get(tag)
            if slot and m.purpose == "original":
                if "write" not in slot:
                    sid = self.states[key.rank, name, "buffer"]
                elif t.reads:
                    previous = next(v for (_, port), v in t.reads.items() if port == "previous")
                    sid = self.bindings[previous]
                else:
                    sid = self._new(key.rank, "device", "snapshot", byte_size(shape, v.dtype),
                                    key, False, name, v.dtype)
            elif tag in graph.values.aliases and m.purpose in ("original","replay"):
                base_id = graph.values.aliases[tag]
                base = next((src for src in t.reads.values() if src.shard.version.value == base_id),None)
                require(base in self.bindings,"alias",key,tag)
                sid = self.bindings[base]
            elif m.purpose=="original" and (origin.traits.get("parameter") or
                    origin.traits.get("aggregate") and (key.rank,name,"gradient") in self.states):
                role = "weight" if origin.traits.get("parameter") else "gradient"
                sid = self.states[key.rank,name,role]
                shape = (self.s.parameters[name,key.rank].resident.extent,)
            else:
                category = {"expand":"expanded","offload":"offload","fetch":"fetch",
                            "copy":"copy","receive":"receive","gradient":"gradient",
                            "replay":"replay"}.get(m.purpose,"retained" if m in self.retained else "activation")
                if origin.traits.get("parameter"):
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
                sid = self._new(key.rank,m.domain,category,n,t.attrs.get("reserve",key),False,name,dtype,t.attrs.get("expr"))
                if spec:
                    self.access_bytes[sid] = physical["access_bytes"]
            if view := self.view(m):
                offset, stride = view
                capacity = self.objects[sid].size
                extent = tuple(i.extent for i in m.shard.indices)
                start, end = _view_interval(extent, stride, offset, BITS[v.dtype] // 8, capacity)
                require(0 <= start <= end <= capacity, "alias", key)
            self.bindings[m] = sid
            self.physical[m] = shape

    def _touch(self,key,sid,port,mode,size,material=None,start=0):
        self.accesses[key].append(Access(material,sid,port,mode,(start,start+size),size,size))
        self.uses[sid].append(key)

    def _access(self,key,t):
        audit = t.attrs.get("precision", {})
        for port, mode, m, signal, lo, hi in t.attrs.get("regions", ()):
            sid = self.receives.get(signal, self.bindings[m])
            require(0 <= lo <= hi <= self.objects[sid].size, "region", key, (lo, hi))
            self._touch(key,sid,port,mode,hi-lo,m,lo)
        writes = {} if "reserve" in t.attrs else t.writes
        for mode,ports in (("read",t.reads),("write",writes)):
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
                        self._touch(key,sid,port,mode,trace["result"]["access_bytes"],m)
                        continue
                sid = self.bindings[m]
                item = self.objects[sid]
                shape = tuple(i.valid for i in m.shard.indices)
                view = self.view(m, port)
                if not view and (item.persistent or t.attrs.get("normalized_shard")):
                    shape = self.physical[m]
                sliced = False
                if mode=="read" and "local" in t.attrs and port[0] in self.s.calls:
                    block = self.s.calls[port[0]].inputs[port[1]]
                    if prod(block.shape) < prod(shape) and (view or not item.persistent):
                        shape = block.shape
                        sliced = True
                interval = (0,item.size)
                lines = ()
                if view:
                    start, strides = view
                    width = BITS[v.dtype]//8
                    interval = _view_interval(shape, strides, start, width, item.size)
                    # Vector templates have no physical cache addresses until instantiated.
                    if not t.attrs.get("vector"):
                        lines = transactions(shape,strides,start,width,self.s.mesh.config.get("line",128))
                spec = t.attrs.get("access",{}).get(port[-1] if isinstance(port,tuple) else port,{})
                control = t.attrs.get("traits", {}).get("alias")
                logical = 0 if control else byte_size(shape,v.dtype)
                count = spec.get("count",1)
                default = logical if view or sliced else self.access_bytes.get(sid, item.size)
                requested = 0 if control else spec.get("bytes",default)*count
                verified = spec.get("verified", False)
                observed = spec.get("actual") if spec.get("scope") and verified else None
                require(type(verified) is bool and (observed is None or type(observed) is int and observed >= 0),
                        "access", (key, port), observed)
                if mode == "write" and control and (t.attrs["traits"].get("state_source")
                                                    or sid in self.frozen_initial):
                    continue  # An immutable alias exposes the previous slot without writing it.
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
                    self._touch(key,sid,category,mode,size)
        traits = t.attrs.get("traits", {})
        commit = traits.get("state_commit")
        if commit or (traits.get("state_source") and traits.get("per_wave") and not t.reads):
            name = t.attrs["state"] if commit else t.attrs["semantic"]["name"]
            sid = self.states[key.rank, name, "buffer"]
            spec, slot = self.buffers[name]
            self._state_access(key, sid, "buffer", "write" if commit else "read", spec, slot)
        access = traits.get("state_access")
        if not access:
            return
        modes = self.state_modes.get(access,self.state_modes["update"])
        owner = key.rank,t.attrs.get("state")
        for role,sid in self.by_owner[owner].items():
            if sid in self.frozen_initial:
                # Only the allocation is initialized, never a broadcast or overlapping alias.
                require(access == "initialize", "frozen_write", owner)
                if first := self.frozen_initial[sid]:
                    self.initial_edges.append((first, key, sid))
                    continue
                self.frozen_initial[sid] = key
            for mode in modes.get(role,modes.get(None,())):
                if role == "weight" and owner in self.weight_views:
                    self._state_access(key, sid, role, mode, *self.weight_views[owner])
                else:
                    self._touch(key,sid,role,mode,self.objects[sid].size)

    def _state_access(self, key, sid, role, mode, spec, slot):
        # The allocation covers the backing store, the transaction covers only this view.
        start, stride = slot["offset"], slot["stride"]
        width = BITS[spec.dtype] // 8
        size = byte_size(spec.shape, spec.dtype)
        interval = _view_interval(spec.shape, stride, start, width, self.objects[sid].size)
        require(0 <= interval[0] <= interval[1] <= self.objects[sid].size, "alias", key, interval)
        lines = transactions(spec.shape, stride, start, width, self.s.mesh.config.get("line", 128))
        self.accesses[key].append(Access(None, sid, role, mode, interval, size, size, transactions=lines))
        self.uses[sid].append(key)


def measure(s, template, kernel, exchanges, storage):
    """Measure one lowered instruction against the exact bound graph and storage."""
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
            if kernel and isinstance(port,tuple):
                c = s.calls[port[0]]
                block = (c.inputs if mode=="read" else c.outputs)[port[1]]
                valid,physical = block.shape,block.physical
            sid = storage.bindings[material]
            obj = storage.objects[sid]
            ref = s.graph.values[v.value]
            param = getattr(getattr(ref,"spec",None),"parameter",None)
            if param and (param.name,key.rank) in s.parameters:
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
    effective = kernel.effective if kernel else MathWork()
    executed = kernel.executed if kernel else template.cost.executedWork
    return OpCost(*fields,params,effective,executed,storage.accesses.get(key,()),
                  storage.acquire.get(key,()),links,kernel.covered if kernel else (),
                  kernel.expression if kernel else None)
