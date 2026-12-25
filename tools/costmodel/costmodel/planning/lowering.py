"""Physical launch domains and calibrated-service requests. No execution or timing."""
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import prod

from ..common.contracts import Incompatible, Record, require
from ..common.encoding import align, byte_size
from ..model.graph import DimExpr, MathWork, WorkDomain
from ..model.operators import default_registry
from .symbol_precision import enabled
from .recovery import KernelModel as Requirements, KernelPlanner as Readers


def total(works):
    flops = 0
    counts = Counter()
    for w in works:
        counts.update(w.counts)
        flops += w.flops
    return MathWork(flops, counts, "sum")


@dataclass(frozen=True)
class BoundCost(Record):
    valid: WorkDomain
    emitted: WorkDomain
    effective: MathWork
    executed: MathWork
    payload: int = 0
    buffer: int = 0
    branch: object = None


@dataclass(frozen=True)
class CostExpr(Record):
    op: str
    domain: WorkDomain
    attrs: Mapping = field(default_factory=dict)
    emission: Mapping = field(default_factory=dict)
    branches: tuple = ()
    dtype: str = "BF16"
    traits: Mapping = field(default_factory=dict)
    version: int = 1

    @property
    def symbols(self):
        result = []
        for value in self.domain.dims.values():
            for d in value if isinstance(value, tuple) else (value,):
                if isinstance(d, DimExpr):
                    result.extend(d.symbols)
        return tuple(dict.fromkeys(result))

    def evaluate(self, bindings=None, registry=None):
        def resolve(v):
            if isinstance(v, DimExpr):
                return v.evaluate(bindings or {})
            if isinstance(v, tuple):
                return tuple(map(resolve,v))
            return v
        required = tuple(r for r in self.symbols if r not in (bindings or {}))
        if required:
            raise Incompatible("unbound",self.op,required=required,pending=True)
        dims = {k:resolve(v) for k,v in self.domain.dims.items()}
        spec = dict(self.emission)
        selected = None
        if self.branches:
            rows = sum(dims["rows"]) if "rows" in dims else dims["m"]
            for branch in self.branches:
                if branch["min"] <= rows <= branch["max"]:
                    selected = branch["id"]
                    spec.update(branch.get("emission",{}))
                    break
            require(selected is not None,"range",self.op,rows,self.branches)
        issued = dict(dims,**spec.get("dims",{}))
        if self.traits.get("scan_pairs"):
            issued["pairs"] = issued.get("scanned",issued["pairs"])
        if "rows" in issued and isinstance(issued["rows"],tuple):
            issued["rows"] = tuple(align(v,spec.get("tile",1)) for v in issued["rows"])
        for name, unit in spec.get("alignment",{}).items():
            issued[name] = align(issued[name],unit)
        for name, size in dims.items():
            if name in issued and type(size) is int:
                require(issued[name] >= size,"shape",(self.op,name),issued[name],size)
        valid, emitted = WorkDomain(dims), WorkDomain(issued)
        payload = buffer = 0
        key = self.traits.get("work_key", (self.op, self.version))
        definition = (registry or default_registry()).resolve(key)
        if self.traits.get("grouped"):
            payload = byte_size((sum(dims["rows"]),dims["k"]),self.dtype)
            buffer = byte_size((sum(issued["rows"]),issued["k"]),self.dtype)
        elif self.traits.get("matrix"):
            payload = byte_size((dims["m"],dims["k"]),self.dtype)
            buffer = byte_size((issued["m"],issued["n"]),self.dtype)
        actual = definition.work(emitted,self.attrs)
        if spec.get("rebuild"):
            require(hasattr(definition, "rebuild_work"), "incompatible", self.op, "rebuild")
            actual = total((actual, definition.rebuild_work(emitted)))
        return BoundCost(valid,emitted,definition.work(valid,self.attrs),actual,payload,buffer,selected)


@dataclass(frozen=True)
class KernelPlan(Record):
    local: tuple
    implementation: Mapping
    covered: tuple
    valid: WorkDomain
    emitted: WorkDomain
    effective: MathWork
    executed: MathWork
    stages: tuple
    workspace: int
    visible: tuple
    internal: tuple
    expression: object = None
    blocks: tuple = ()


def _shape(local, emitted, partition=None):
    shape, inputs, outputs = [], [], []
    for pack, blocks, types in ((local.node.inputs,local.inputs,inputs),
                               (local.node.outputs,local.outputs,outputs)):
        for key, ref in pack.items():
            if ref is None or not hasattr(ref,"spec"):
                continue
            item = blocks[str(key)]
            sizes = item.physical
            if partition and (str(key) in partition["inputs"] or
                              (types is outputs and not partition.get("reduce"))):
                sizes = (emitted[partition["axis"]], *sizes[1:])
            shape.append(sizes)
            types.append(item.shard.version.dtype)
    if local.node.traits.get("projection") == "y":
        m,k,n = (emitted[i] for i in ("m","k","n"))
        shape[0] = (k,m) if local.node.attrs.get("transpose_x") else (m,k)
        shape[1] = (n,k) if local.node.attrs.get("transpose_w") else (k,n)
        shape[-1] = (m,n)
    strides = tuple(tuple(prod(dims[i+1:]) for i in range(len(dims))) for dims in shape)
    return dict(inputs=inputs,outputs=outputs,shape=shape,strides=strides)


def _stage(local, impl, device, emitted, work, partition=None):
    if impl.get("control"):
        return ()
    params = {k:impl[k] for k in ("discrete","peaks","workspace","required_resources","essential",
                                   "duration_ns","resources") if k in impl}
    key = dict(impl.get("key",{}),device=device)
    key.update(_shape(local,emitted,partition))
    if partition and partition.get("reduce"):
        key["outputs"] = (impl["merge"]["dtype"],)
    if "rows" in emitted.dims and isinstance(emitted["rows"],tuple):
        key["grouped"] = emitted["rows"]
    if (partition or "essential" not in params) and work.flops:
        params["essential"] = ({key.get("precision","BF16"):work.flops},)
    params.update(key=key,location=str(local.key))
    return tuple(dict(params,**stage) for stage in impl.get("stages",({},)))


class KernelModel(Requirements):
    def __init__(self, registry=None):
        self.registry = registry or default_registry()

    def describe(self, local, impl, device):
        node = local.node
        domain = local.domain
        spec = impl.get("emission",{})
        if impl.get("dynamic"):
            domain = WorkDomain(dict(domain.dims,**impl["dynamic"]))
        if local.node.traits.get("projection") == "y" and local.choice.kind == "row":
            domain = WorkDomain(dict(domain.dims,bias=False))
        if node.traits.get("reduce_axis"):
            x = local.inputs["x"]
            axis = node.attrs.get("axis",-1)
            domain = WorkDomain(dict(g=prod(local.outputs["y"].shape),k=x.shape[axis]))
        if "input_dims" in node.traits:
            dims = zip(node.traits["input_dims"], local.inputs["x"].shape)
            domain = WorkDomain({**domain.dims, **dict(dims)})
        expr = CostExpr(local.op,domain,node.attrs,spec,impl.get("branches",()),
                        traits=node.traits, version=node.version)
        dynamic = expr.symbols or expr.branches
        if expr.symbols:
            result = BoundCost(domain,domain,node.work,MathWork(expression="dynamic"))
        elif node.key in self.registry.definitions or "work_key" in node.traits:
            result = expr.evaluate(registry=self.registry)
        else:
            work = node.work
            if node.traits.get("split_columns"):
                attrs = node.attrs
                cols, tail = divmod(attrs["b"],attrs["columns"])
                width = cols + int(local.rank % attrs["columns"] < tail)
                work = MathWork(2*attrs["a"]**2*width*attrs["matrices"])
            if node.traits.get("projection") == "bias":
                m,n = local.inputs["dy"].shape
                work = MathWork(counts={"add":max(0,m-1)*n})
            result = BoundCost(domain,domain,work,work)
        effective = result.effective if local.phase in ("forward","backward") else MathWork()
        stages = _stage(local,impl,device,result.emitted,result.executed) if not expr.symbols else ()
        return KernelPlan(local.key,impl,(local.key,),domain,result.emitted,effective,result.executed,
                          stages,impl.get("workspace",0),tuple(local.outputs),(),expr if dynamic else None)


def _partition(local, plan, tile, registry, call, aliases):
    rule = local.node.traits.get("partition")
    impl = plan.implementation
    if (not rule or plan.expression or impl.get("control") or local.node.attrs.get("transpose_x")
            or len(call.writes) != 1 or local.node.has_effects or impl.get("extra") or impl.get("access")):
        return plan
    axis = rule["axis"]
    merge = impl.get("merge", {})
    require(type(tile) is int and tile > 0, "block", local.key)
    rows = plan.valid[axis]
    ports = [local.inputs[k] for k in rule["inputs"]]
    if any(p.shard.reduction == "sum" or p.value in aliases or
           call.reads[local.key, name].shard.indices != p.indices for name, p in zip(rule["inputs"], ports)):
        return plan
    if not rule.get("reduce"):
        ports.extend(local.outputs.values())
    if (impl.get("block_axis", axis) != axis or tile % rule.get("grain", 1)
            or plan.emitted != plan.valid or any(p.shape[0] != rows or p.physical != p.shape for p in ports)
            or (rule.get("reduce") and not (merge.get("stages") and merge.get("dtype")))):
        return plan
    definition = registry.resolve(local.node.traits.get("work_key", local.node.key))
    blocks = []
    for start in range(0, rows, tile):
        length = min(tile, rows-start)
        part = WorkDomain(dict(plan.valid.dims, **{axis:length}))
        work = definition.work(part, local.node.attrs)
        spec = impl
        if length < tile and any("totals" in stage for stage in impl.get("stages", ())):
            if not impl.get("tail_stages"):
                return plan
            spec = dict(impl, stages=impl["tail_stages"])
        stages = _stage(local, spec, local.device, part, work, rule)
        blocks.append((start, length, work, stages))
    return replace(plan, blocks=blocks)


class KernelPlanner(Readers):
    def __init__(self, models=None, registry=None):
        super().__init__(models)
        self.default = KernelModel(registry)

    def lower(self, recovery, exchanges):
        s = recovery.sharded
        plans = []
        for call in recovery.calls:
            entry = recovery.read_sets.entries[call.local]
            spec = entry.implementation
            local = s.calls[call.local]
            rows_key = (local.layer,local.wave,local.rank)
            observed = s.mesh.config.get("expert_rows",{}).get(rows_key)
            if observed is not None and local.choice.declaration.get("expert") and "rows" in local.domain.dims:
                require(len(observed)==len(local.domain["rows"]),"expert_rows",local.key)
                local = replace(local,domain=WorkDomain(dict(local.domain.dims,rows=observed)))
            model = self.models.get((spec["id"],spec["version"]), self.default)
            plan = model.describe(local,spec,local.device)
            rules = (exchanges.calls[exchanges.bindings[m]].rule
                     for m in call.reads.values() if m in exchanges.bindings)
            tile = spec.get("row_block") or next((r["row_block"] for r in rules if "row_block" in r), None)
            if tile and len(entry.covered) == 1 and not entry.internal and not enabled(s.graph):
                plan = _partition(local, plan, tile, self.default.registry, call, s.graph.values.aliases)
            covered = [plan]
            for key in entry.covered:
                if key != call.local:
                    c = s.calls[key]
                    covered.append(self.default.describe(c,{},c.device))
            work = [p.executed for p in covered]
            for item in entry.internal:
                target = local.inputs[item.target[-1]]
                source = local.inputs[item.inputs[0][-1]]
                rows = prod(target.shape)
                work.append(MathWork(counts={item.stage:1,"square":prod(source.shape),
                                              "add":max(0,prod(source.shape)-rows),"rsqrt":rows}))
            if spec.get("extra"):
                work.append(MathWork(**spec["extra"]))
            effective = total(p.effective for p in covered) if call.purpose=="original" else MathWork()
            executed = total(work)
            stages = _stage(local, spec, local.device, plan.emitted, executed) if len(covered) > 1 else plan.stages
            plans.append(replace(plan,covered=entry.covered,visible=entry.visible,internal=entry.internal,
                                 effective=effective,executed=executed,stages=stages))
        return tuple(plans)
