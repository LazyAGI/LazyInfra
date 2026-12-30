"""Physical launch domains and calibrated-service requests. No execution or timing."""
from collections import Counter
from collections.abc import Mapping
from dataclasses import field, replace
from functools import cached_property, lru_cache
from math import prod

from ..common.contracts import FrozenRecord, freeze, require
from ..common.encoding import align, byte_size, contiguous_strides
from ..model.graph import DimExpr, MathWork, WorkDomain
from ..model.operators import default_registry
from .layout import tensor_dimensions
from .symbol_precision import enabled
from .recovery import KernelModel as Requirements, KernelPlanner as Readers


def total(works):
    flops = 0
    counts = Counter()
    for w in works:
        counts.update(w.counts)
        flops += w.flops
    return MathWork(flops, counts, "sum")


class BoundCost(FrozenRecord):
    valid: WorkDomain
    emitted: WorkDomain
    effective: MathWork
    executed: MathWork
    payload: int = 0
    buffer: int = 0
    branch: object = None


def _symbols(dims):
    for value in dims:
        if isinstance(value, tuple):
            yield from _symbols(value)
        elif isinstance(value, DimExpr):
            yield from value.symbols


class CostExpr(FrozenRecord):
    op: str
    domain: WorkDomain
    attrs: Mapping = field(default_factory=dict)
    emission: Mapping = field(default_factory=dict)
    branches: tuple = ()
    dtype: str = "BF16"
    traits: Mapping = field(default_factory=dict)
    version: int = 1

    @cached_property
    def symbols(self):
        return tuple(dict.fromkeys(_symbols(self.domain.dims.values())))

    def evaluate(self, bindings=None, registry=None):
        required = tuple(r for r in self.symbols if r not in (bindings or {}))
        require(not required,"unbound",self.op,required=required,pending=True)

        def resolve(v):
            if isinstance(v, DimExpr):
                return v.evaluate(bindings or {})
            if isinstance(v, tuple):
                return tuple(map(resolve,v))
            return v

        try:
            dims = {k:resolve(v) for k,v in self.domain.dims.items()}
        finally:
            # Do not keep runtime bindings alive through the recursive cell.
            del resolve
        spec = dict(self.emission)
        selected = None
        if self.branches:
            rows = dims.get("rows", dims.get("m"))
            if isinstance(rows, tuple):
                rows = sum(rows)
            matches = [b for b in self.branches if type(rows) is int and b["min"] <= rows <= b["max"]]
            require(len(matches) == 1 and matches[0]["id"] is not None, "range", self.op, rows, self.branches)
            selected = matches[0]["id"]
            spec.update(matches[0].get("emission", {}))
        issued = dict(dims,**spec.get("dims",{}))
        if self.traits.get("scan_pairs"):
            issued["pairs"] = issued.get("scanned",issued["pairs"])
        if isinstance(dims.get("rows"), tuple):
            rows = issued["rows"]
            require(isinstance(rows, tuple) and len(rows) == len(dims["rows"]) and
                    all(type(v) is int and v >= n for v, n in zip(rows, dims["rows"])),
                    "shape", (self.op, "rows"), rows, dims["rows"])
            issued["rows"] = tuple(align(v, spec.get("tile", 1)) for v in rows)
        for name, unit in spec.get("alignment",{}).items():
            issued[name] = align(issued[name],unit)
        for name, size in dims.items():
            if type(size) is int:
                require(type(issued[name]) is int and issued[name] >= size,"shape",(self.op,name),issued[name],size)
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
        effective = definition.work(valid, self.attrs)
        actual = effective if emitted == valid else definition.work(emitted, self.attrs)
        if spec.get("rebuild"):
            require(hasattr(definition, "rebuild_work"), "incompatible", self.op, "rebuild")
            actual = total((actual, definition.rebuild_work(emitted)))
        return BoundCost(valid,emitted,effective,actual,payload,buffer,selected)


class KernelPlan(FrozenRecord):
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


def _shape(local, emitted, partition=None, views=None):
    shape, inputs, outputs, ports = [], [], [], []
    for output,types in enumerate((inputs,outputs)):
        for name,item in local.operands(output):
            sizes = item.physical
            if partition and (name in partition["inputs"] or output and not partition.get("reduce")):
                sizes = (emitted[partition["axis"]], *sizes[1:])
            shape.append(sizes)
            ports.append((output, name))
            types.append(item.shard.version.dtype)
    if local.node.traits.get("projection") == "y":
        m,k,n = (emitted[i] for i in ("m","k","n"))
        shape[0] = (k,m) if local.node.attrs.get("transpose_x") else (m,k)
        shape[1] = (n,k) if local.node.attrs.get("transpose_w") else (k,n)
        shape[-1] = (m,n)
    strides = tuple(views[port] if views and port in views else contiguous_strides(size)
                    for port, size in zip(ports, shape))
    return dict(inputs=inputs,outputs=outputs,shape=shape,strides=strides)


def _stage(local, impl, device, emitted, work, partition=None, views=None):
    if impl.get("control"):
        return ()
    params = {k:impl[k] for k in ("discrete","peaks","workspace","required_resources","essential",
                                   "duration_ns","resources") if k in impl}
    physical = _shape(local, emitted, partition, views)
    physical["device"] = device
    if "alpha" in local.node.attrs:
        physical["alpha"] = local.node.attrs["alpha"]
    if partition and partition.get("reduce") and "merge" in impl:
        physical["outputs"] = (impl["merge"]["dtype"],)
    if "rows" in emitted.dims and isinstance(emitted["rows"],tuple):
        physical["grouped"] = emitted["rows"]
    stages = []
    for stage in impl.get("stages", ({},)):
        # A stage can refine the implementation, never its bound tensor ports.
        key = dict(impl.get("key", {}), **stage.get("key", {}))
        for field in ("alpha", "grouped"):
            if field not in physical:
                key.pop(field, None)
        key.update(physical)
        service = dict(params, location=str(local.key))
        if (partition or "essential" not in params) and work.flops:
            service["essential"] = ({key.get("precision", "BF16"): work.flops},)
        service.update(stage)
        service["key"] = key
        stages.append(service)
    return tuple(stages)


class KernelModel(Requirements):
    def __init__(self, registry=None):
        self.registry = registry or default_registry()

    def describe(self, local, impl, device, views=None):
        node = local.node
        domain = local.domain
        if "chain" in impl:
            work = MathWork(sum(op.get("flops",0) for op in impl["chain"]))
            return KernelPlan(local.key,impl,(local.key,),domain,domain,work,work,
                              (),0,tuple(local.outputs),())
        spec = impl.get("emission",{})
        if node.traits.get("captured") and "size" in domain.dims:
            physical = tensor_dimensions(node, local.inputs, local.outputs, "physical")
            padded = {k: v for k, v in physical.items() if v != domain[k]}
            if padded:
                # The service key uses the padded extents. An implementation
                # with predicated work can state its emitted dimensions.
                spec = dict(spec, dims={**padded, **spec.get("dims", {})})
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
        row = node.traits.get("partition") if impl.get("vector") else None
        if row:
            axis, tile = row["axis"], impl["vector"]
            require(type(tile) is int and tile > 0 and not domain[axis] % tile and not tile % row.get("grain",1),
                    "block",local.key)
            domain = WorkDomain(dict(domain.dims, **{axis:tile}))
        dtype = next(local.operands())[1].shard.version.dtype if node.traits.get("matrix") else "BF16"
        expr = CostExpr(local.op, domain, node.attrs, spec, impl.get("branches", ()), dtype, node.traits, node.version)
        dynamic = expr.symbols or expr.branches
        if expr.symbols:
            result = BoundCost(domain,domain,node.work,MathWork(expression="dynamic"))
        elif node.key in self.registry.definitions or "work_key" in node.traits:
            result = expr.evaluate(registry=self.registry)
        else:
            work = node.work
            if node.traits.get("split_columns"):
                attrs = node.attrs
                work = MathWork(2*attrs["a"]**2*domain["width"]*attrs["matrices"])
            if node.traits.get("projection") == "bias":
                m,n = local.inputs["dy"].shape
                work = MathWork(counts={"add":max(0,m-1)*n})
            result = BoundCost(domain,domain,work,work)
        effective = result.effective if local.phase in ("forward","backward") else MathWork()
        stages = _stage(local,impl,device,result.emitted,result.executed,row,views) if not expr.symbols else ()
        if row:
            effective = node.work
        return KernelPlan(local.key,impl,(local.key,),domain,result.emitted,effective,result.executed,
                          stages,impl.get("workspace",0),tuple(local.outputs),(),expr if dynamic else None)


def _partition(local, plan, tile, registry, call, views):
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
    if any(p.shard.reduction == "sum" or (0,name) in views or
           call.reads[local.key, name].shard.indices != p.indices for name, p in zip(rule["inputs"], ports)):
        return plan
    if not rule.get("reduce"):
        if any((1, name) in views for name in local.outputs):
            return plan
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
        stages = _stage(local, spec, local.device, part, work, rule, views)
        blocks.append((start, length, work, stages))
    return replace(plan, blocks=blocks)


class KernelPlanner(Readers):
    def __init__(self, models=None, registry=None):
        super().__init__(models)
        self.default = KernelModel(registry)

    def lower(self, recovery, exchanges):
        s = recovery.sharded
        # Cache only within this mesh. Frozen declarations include data type,
        # work, launch geometry, endpoints and any implementation override.
        @lru_cache(maxsize=4096)
        def price(rank, phase, chain, participants):
            from ..hardware.performance import stages
            cfg = s.mesh.config
            services = stages(rank, chain, cfg["training"], cfg["hardware"], phase,
                              participants=participants)
            # Traffic is computed on the full team. Local binding needs just
            # the endpoints inside this repeat of the executable.
            if cfg["training"].get("expand_replicas") and len(s.mesh.physical) < cfg["training"]["world_size"]:
                for service in services:
                    key = service["key"]
                    if "participants" in key:
                        key["participants"] = tuple(r for r in key["participants"] if r in s.mesh.physical)
            return freeze(services)

        plans = []
        for call in recovery.calls:
            entry = recovery.read_sets.entries[call.local]
            spec = entry.implementation
            local = s.calls[call.local]
            model = self.models.get((spec["id"],spec["version"]), self.default)
            views = {(output, port):layout[1]
                     for output, ports in enumerate((call.reads, call.writes))
                     for (key, port), m in ports.items()
                     if key == local.key and (layout := recovery.view(m, (key,port)))}
            if model is self.default:
                plan = model.describe(local, spec, local.device, freeze(views))
            else:
                plan = model.describe(local, spec, local.device)
            if "chain" in spec and spec["chain"]:
                services = price(local.rank, local.phase, spec["chain"], spec.get("participants"))
                plan = replace(plan, stages=services)
            rules = (exchanges.calls[exchanges.bindings[m]].rule
                     for m in call.reads.values() if m in exchanges.bindings)
            tile = spec.get("row_block") or next((r["row_block"] for r in rules if "row_block" in r), None)
            if tile and len(entry.covered) == 1 and not entry.internal and not enabled(s.graph):
                plan = _partition(local, plan, tile, self.default.registry, call, views)
            covered = [plan]
            for key in entry.covered:
                if key != call.local:
                    c = s.calls[key]
                    covered.append(self.default.describe(c, freeze({}), c.device))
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
            stages = (_stage(local, spec, local.device, plan.emitted, executed, views=views)
                      if len(covered) > 1 else plan.stages)
            plans.append(replace(plan,covered=entry.covered,visible=entry.visible,internal=entry.internal,
                                 effective=effective,executed=executed,stages=stages))
        return tuple(plans)
