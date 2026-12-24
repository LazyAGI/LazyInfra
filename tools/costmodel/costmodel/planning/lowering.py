"""Physical launch domains and calibrated-service requests. No execution or timing."""
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import prod

from ..common.contracts import Incompatible, Record, freeze, require
from ..common.encoding import align, byte_size
from ..model.graph import DimExpr, MathWork, WorkDomain
from ..model.operators import default_registry
from ..model.operators.attention import SparseAttentionOp
from ..model.operators.linear import GroupedMatmulOp, LinearOp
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
        if self.op in ("Index","SparseAttention"):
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
        if self.op in ("GroupedMatmul","GroupedDX","GroupedDW"):
            definition = GroupedMatmulOp()
            payload = byte_size((sum(dims["rows"]),dims["k"]),self.dtype)
            buffer = byte_size((sum(issued["rows"]),issued["k"]),self.dtype)
        elif self.op in ("Linear","LinearDX","LinearDW"):
            definition = LinearOp()
            payload = byte_size((dims["m"],dims["k"]),self.dtype)
            buffer = byte_size((issued["m"],issued["n"]),self.dtype)
        else:
            definition = (registry or default_registry()).resolve(self.op)
        actual = definition.work(emitted,self.attrs)
        if spec.get("rebuild"):
            actual = total((actual,SparseAttentionOp.rebuild_work(emitted)))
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


@dataclass(frozen=True)
class KernelPlans(Record):
    plans: tuple
    source: str


def _shape(local, emitted):
    shape, inputs, outputs = [], [], []
    for pack, blocks, types in ((local.node.inputs,local.inputs,inputs),
                               (local.node.outputs,local.outputs,outputs)):
        for key, ref in pack.items():
            if ref is None or not hasattr(ref,"spec"):
                continue
            item = blocks[str(key)]
            shape.append(item.physical)
            types.append(item.shard.version.dtype)
    if local.op == "Linear":
        m,k,n = (emitted[i] for i in ("m","k","n"))
        shape[0] = (k,m) if local.node.attrs.get("transpose_x") else (m,k)
        shape[1] = (n,k) if local.node.attrs.get("transpose_w") else (k,n)
        shape[-1] = (m,n)
    strides = tuple(tuple(prod(dims[i+1:]) for i in range(len(dims))) for dims in shape)
    return dict(inputs=inputs,outputs=outputs,shape=shape,strides=strides)


def _stage(local, impl, device, emitted, work):
    if impl.get("control"):
        return ()
    params = {k:impl[k] for k in ("discrete","peaks","workspace","required_resources","essential",
                                   "duration_ns","resources") if k in impl}
    key = dict(impl.get("key",{}),device=device)
    key.update(_shape(local,emitted))
    if "rows" in emitted.dims and isinstance(emitted["rows"],tuple):
        key["grouped"] = emitted["rows"]
    if "essential" not in params and work.flops:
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
        if local.op == "Linear" and local.choice.kind == "row":
            domain = WorkDomain(dict(domain.dims,bias=False))
        if local.op == "Reduce":
            x = local.inputs["x"]
            axis = node.attrs.get("axis",-1)
            domain = WorkDomain(dict(g=prod(local.outputs["y"].shape),k=x.shape[axis]))
        if local.op in ("RMSNorm","Loss"):
            m,n = local.inputs["x"].shape
            domain = WorkDomain(dict(domain.dims,m=m,**{"h" if local.op=="RMSNorm" else "n":n}))
        expr = CostExpr(local.op,domain,node.attrs,spec,impl.get("branches",()))
        dynamic = expr.symbols or expr.branches
        if expr.symbols:
            result = BoundCost(domain,domain,node.work,MathWork(expression="dynamic"))
        elif node.key in self.registry.definitions or local.op in (
                "LinearDX","LinearDW","GroupedDX","GroupedDW"):
            result = expr.evaluate(registry=self.registry)
        else:
            work = node.work
            if local.op in ("Gram","LeftMultiply"):
                attrs = node.attrs
                cols, tail = divmod(attrs["b"],attrs["columns"])
                width = cols + int(local.rank % attrs["columns"] < tail)
                work = MathWork(2*attrs["a"]**2*width*attrs["matrices"])
            if local.op == "BiasGrad":
                m,n = local.inputs["dy"].shape
                work = MathWork(counts={"add":max(0,m-1)*n})
            result = BoundCost(domain,domain,work,work)
        effective = result.effective if local.phase in ("forward","backward") else MathWork()
        stages = _stage(local,impl,device,result.emitted,result.executed) if not expr.symbols else ()
        return KernelPlan(local.key,impl,(local.key,),domain,result.emitted,effective,result.executed,
                          stages,impl.get("workspace",0),tuple(local.outputs),(),expr if dynamic else None)


class GemmKernel(KernelModel):
    def describe(self, local, impl, device):
        plan = super().describe(local,impl,device)
        tile = impl.get("row_block")
        if not tile:
            return plan
        axis = "k" if local.op == "LinearDW" else "m"
        require(type(tile) is int and tile > 0,"block",local.key)
        rows = plan.emitted[axis]
        blocks = []
        for start in range(0,rows,tile):
            length = min(tile,rows-start)
            part = WorkDomain(dict(plan.emitted.dims,**{axis:length}))
            work = LinearOp().work(part,local.node.attrs)
            blocks.append((start,length,work,_stage(local,impl,device,part,work)))
        extra = MathWork()
        if axis=="k" and blocks:
            extra = MathWork(counts={"add":(len(blocks)-1)*plan.emitted["m"]*plan.emitted["n"]})
        return replace(plan,blocks=blocks,executed=total((plan.executed,extra)))


class KernelPlanner(Readers):
    def __init__(self, models=None, registry=None):
        super().__init__(models)
        self.default = KernelModel(registry)
        self.gemm = GemmKernel(registry)

    def lower(self, recovery, exchanges):
        s = recovery.sharded
        plans = []
        try:
            for call in recovery.calls:
                entry = recovery.read_sets.entries[call.local]
                spec = entry.implementation
                for value in call.reads.values():
                    index = exchanges.bindings.get(value)
                    if index is not None:
                        rule = exchanges.calls[index].rule
                        if rule.get("row_block"):
                            spec = freeze(dict(spec,row_block=rule["row_block"]))
                local = s.calls[call.local]
                rows_key = (local.layer,local.wave,local.rank)
                observed = s.mesh.config.get("expert_rows",{}).get(rows_key)
                if observed is not None and local.choice.declaration.get("expert") and "rows" in local.domain.dims:
                    require(len(observed)==len(local.domain["rows"]),"expert_rows",local.key)
                    local = replace(local,domain=WorkDomain(dict(local.domain.dims,rows=observed)))
                base = self.gemm if local.op in ("Linear","LinearDX","LinearDW") else self.default
                model = self.models.get((spec["id"],spec["version"]),base)
                plan = model.describe(local,spec,local.device)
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
                plans.append(replace(plan,covered=entry.covered,visible=entry.visible,internal=entry.internal,
                                     effective=effective,executed=total(work)))
            return KernelPlans(plans,recovery.source)
        except Incompatible as exc:
            return replace(exc.failure,work=s.graph.work)
