"""Symbolic placement. No message numbers, service estimates or buffer addresses."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import prod
from typing import Optional
import re

from ..common.contracts import (Failure, Incompatible, Record, ShardId, ValueVersion, digest, freeze,
                                require)
from ..model.graph import DimExpr, WorkDomain
from .mesh import Index, Mesh, split_axis, split_positions, visible_load


CONTROL = frozenset(("Aggregate","Clip","Refresh","Synchronize","Invalidate","Publish",
                     "Skip","OverflowSkip","LossScale","PreviousState","Initialize","Input","Parameter"))
LINEAR = ("Linear","LinearDX","LinearDW","BiasGrad")


@dataclass(frozen=True)
class LayoutOptions(Record):
    rule: tuple
    kind: str
    axes: Mapping
    reduction: str
    declaration: Mapping


@dataclass(frozen=True)
class Block(Record):
    shard: ShardId
    shape: tuple
    physical: tuple
    parameter: object = None

    @property
    def value(self):
        return self.shard.version.value

    @property
    def indices(self):
        return self.shard.indices


@dataclass(frozen=True)
class ParameterLayout(Record):
    name: str
    rank: int
    shape: tuple
    resident: Index
    expansion: tuple
    replicas: tuple
    norm_owner: bool
    contributors: tuple
    axes: tuple


@dataclass(frozen=True)
class Demand(Record):
    kind: str
    inverse: str
    members: tuple
    sources: tuple
    target: tuple
    port: str
    block: Block
    scope: tuple = ()


@dataclass(frozen=True)
class LocalCall(Record):
    node: object
    rank: int
    wave: Optional[int]
    layer: object
    stage: tuple
    device: object
    choice: LayoutOptions
    inputs: Mapping
    outputs: Mapping
    domain: WorkDomain
    sources: Mapping
    demands: Mapping

    @property
    def key(self):
        return self.node.id.index, self.wave, self.rank

    @property
    def op(self):
        return self.node.op

    @property
    def version(self):
        return self.node.version

    @property
    def phase(self):
        return self.node.phase


@dataclass(frozen=True)
class ShardedGraph(Record):
    graph: object
    mesh: Mesh
    calls: Mapping
    parameters: Mapping
    catalog: object
    positions: Mapping
    terminal: tuple
    source: str = "synthetic"
    schema: str = "D04.v1"

    @property
    def demands(self):
        return tuple(d for local in self.calls.values() for d in local.demands.values()) + self.terminal

    def dispatchers(self, node, wave, port="x"):
        """Return row -> (unique physical sender, ranks supplying missing hidden pieces)."""
        rows = defaultdict(dict)
        teams = {}
        for key, call in self.calls.items():
            if key[:2] != (node, wave):
                continue
            width = call.node.inputs[port].spec.shape[-1]
            for source, out in call.sources[port]:
                block = self.calls[source].outputs[out]
                indices, hidden = block.indices
                require(len(hidden.runs) == 1 and hidden.runs[0][2] == 1,
                        "hidden_gap", source, hidden)
                for row in indices:
                    rows[row][source[-1]] = hidden.runs[0][:2]
                    team = self.mesh.groups[source[-1], "TP"]
                    require(teams.setdefault(row, team) == team, "duplicate_gradient", node, row)
        return freeze({row: self.mesh.dispatcher(teams[row][0], holdings, width)
                       for row, holdings in rows.items()})

    def route_slots(self, node, wave, routes, port="x"):
        senders = self.dispatchers(node, wave, port)
        layer = next(c.layer for k,c in self.calls.items() if k[:2] == (node,wave))
        for row, (owner, missing) in senders.items():
            for slot, expert in enumerate(routes.rows[row].experts):
                destinations = self.mesh.expert_destinations(owner, layer, expert)
                yield row, slot, owner, missing, expert, destinations


def _layer(node):
    match = re.search(r"(?:^|\.)(?:layer|projection)\.(\d+)",node.module)
    return int(match.group(1)) if match else node.attrs.get("layer")


def selection(mapping, node, rank=None):
    for k in ((node.id.index,rank),node.id.index,node.module+"."+node.op,node.op,"*"):
        if k in mapping:
            return mapping[k]


def choose(catalog, rules, ref, node, family):
    location = f"{family}[{node.id.index}].{node.op}"
    if ref is None and not rules and node.op in CONTROL:
        return freeze(dict(id="control-"+node.op,version=1,kind="replicated",control=True))
    if ref is None:
        if len(rules)!=1:
            reason = "unbound" if rules else "missing_implementation"
            raise Incompatible(reason,location,required=tuple((r["id"],r["version"]) for r in rules),pending=True)
        return rules[0]
    rule = catalog.choose(rules,ref,location)
    if isinstance(rule,Failure):
        raise Incompatible(rule.reason,location,rule.actual,rule.required,rule.status=="PENDING")
    return rule


def _version(ref, ctx, axes, state):
    spec = getattr(ref,"spec",None)
    dtype = getattr(spec,"dtype",getattr(ref,"dtype","effect"))
    param = getattr(spec,"parameter",None)
    meta = ctx.graph.metadata
    seq, attempt = meta.get("sequence",0),meta.get("attempt",0)
    positions = () if param or ctx.wave is None else (ctx.wave,ctx.samples,meta.get("input_key",""))
    version = ValueVersion(ref.value_id,positions,attempt,meta.get("version",0),
                           ctx.route,ctx.random,dtype,seq)
    shape = tuple(i.valid if isinstance(i,Index) else i for i in axes)
    physical = tuple(i.extent if isinstance(i,Index) else i for i in axes)
    team = ctx.mesh.groups[ctx.rank,"TP"]
    replica = team if state=="replicated" else (ctx.rank,)
    shard = ShardId(version,axes,state,ctx.rank,replica,"sum" if state=="sum" else "complete")
    return Block(shard,shape,physical,param.name if param else None)


def _logical_port(op, name, output):
    if output:
        return {"Linear":"y","LinearDX":"x","LinearDW":"w","BiasGrad":"bias"}.get(op,name)
    return "y" if name=="dy" else name


class LayoutRule:
    kind = "replicated"
    axes = {}
    reduction = "complete"

    def __init__(self, declaration, context=None):
        self.declaration = declaration
        self.context = context

    def options(self, call, mesh):
        rule = self.declaration
        require(all(getattr(call,k,None)==value for k,value in rule.get("match",{}).items()),
                "incompatible",call.op)
        require(self.kind=="replicated" or call.op in LINEAR, "incompatible",call.op,self.kind)
        axes = rule.get("axes") or self.axes
        require(isinstance(axes,Mapping),"axes",call.op,axes)
        return LayoutOptions((rule["id"],rule["version"]),self.kind,axes,self.reduction,rule)

    def partition(self, call, choice, rank):
        ctx = self.context
        require(ctx is not None and ctx.rank==rank,"context",call.op)
        def ports(pack, output):
            blocks = {}
            for key,ref in pack.items():
                if ref is None:
                    continue
                name = str(key)
                spec = getattr(ref,"spec",None)
                shape = getattr(spec,"shape",())
                axes = [i if isinstance(i,DimExpr) else Index.full(i) for i in shape]
                state = "replicated"
                param = getattr(spec,"parameter",None)
                if param and param.name in ctx.weights:
                    axes = ctx.weights[param.name].axes
                    if shape != ctx.weights[param.name].shape:
                        state = "shard"
                elif shape:
                    axes, state = self._partition_axes(call,choice,name,output,axes,shape)
                blocks[name] = _version(ref,ctx,axes,state)
            return blocks
        inputs,outputs = ports(call.inputs,False),ports(call.outputs,True)
        domain = dict(call.domain.dims)
        if call.op in LINEAR:
            x = inputs.get("x") or outputs.get("grad")
            y = inputs.get("dy") or outputs.get("y")
            if call.op != "BiasGrad":
                m, n = y.shape
                k = x.shape[0 if call.attrs.get("transpose_x") else 1]
                dims = {"Linear":(m,k,n),"LinearDX":(m,n,k),"LinearDW":(k,m,n)}
                domain.update(zip("mkn",dims[call.op]))
        elif "m" in domain and domain["m"]==ctx.tokens:
            domain["m"] = ctx.rows.valid
        if "rows" in domain and isinstance(domain["rows"],tuple) and choice.declaration.get("expert"):
            ids = ctx.mesh.expert_ids(rank,ctx.layer)
            domain["rows"] = tuple(domain["rows"][i] for i in ids)
            for dim in ("k","n"):
                if dim == choice.declaration.get("expert_axis"):
                    domain[dim] = ctx.cut(domain[dim],"U",choice.declaration).valid
        return LocalCall(call,rank,ctx.wave,ctx.layer,ctx.stage,ctx.device,choice,inputs,outputs,
                         WorkDomain(domain),{},{})

    def _partition_axes(self, call, choice, name, output, axes, shape):
        ctx, decl = self.context, choice.declaration
        logical = _logical_port(call.op,name,output) if call.op in LINEAR else name
        transposed = logical in ("x","w") and call.attrs.get("transpose_"+logical)
        row_axis = 1 if transposed and logical=="x" else 0
        state = "replicated"
        weight_grad = output and call.op in ("RMSNormDGamma","GroupedDW","EmbeddingGrad","GradSum")
        is_row = (logical not in ("w","bias","gamma","offsets","counts","table") and
                  not weight_grad and call.phase!="update" and name not in decl.get("static",()))
        if is_row:
            selected = ctx.row_indices(call,shape[row_axis])
            if selected is not None:
                sp = decl.get("sp",ctx.mesh.config.get("SP",False) and
                              call.op in ("Input","RMSNorm","RMSNormDX","RMSNormDGamma","Add"))
                if sp and ctx.mesh.dims["T"]>1:
                    team = ctx.mesh.group(ctx.rank,"TP")
                    take = split_axis(selected.valid,len(team.members),team.ordinal,"uneven")
                    indices = tuple(selected)
                    selected = Index.gather(indices[i] for i in take)
                    state = "shard"
                axes[row_axis] = selected
        specification = choice.axes.get(logical)
        if specification is not None:
            axis, group = (specification,"TP") if isinstance(specification,int) else specification
            if transposed:
                axis = 1-axis
            axes[axis] = ctx.cut(shape[axis],group,decl)
            state = "shard"
        if decl.get("expert") and "rows" in call.domain.dims:
            rows = call.domain["rows"]
            if isinstance(rows,tuple) and len(rows)==ctx.mesh.config.get("experts",384):
                ids = ctx.mesh.expert_ids(ctx.rank,ctx.layer)
                if shape[0]==sum(rows):
                    starts = [0]
                    for count in rows:
                        starts.append(starts[-1]+count)
                    axes[0] = Index(tuple((starts[i],starts[i+1],1) for i in ids))
                    state = "shard"
                elif len(shape)==3 and shape[0]==len(rows):
                    axes[0] = Index.gather(ids)
                    state = "shard"
        if output and ctx.mesh.dims["T"]>1 and (
                (self.kind=="row" and call.op=="Linear") or
                (self.kind=="column" and call.op=="LinearDX") or name in decl.get("partial",())):
            state = "sum"
        return axes,state


class ReplicatedRule(LayoutRule):
    pass


class ColumnParallelRule(LayoutRule):
    kind = "column"
    axes = {"w":1,"y":1}


class RowParallelRule(LayoutRule):
    kind = "row"
    axes = {"x":1,"w":0}
    reduction = "sum"


RULES = {r.kind:r for r in (ReplicatedRule,ColumnParallelRule,RowParallelRule)}


class _Context:
    def __init__(self,graph,mesh,update,devices):
        self.mesh, self.graph, self.update, self.devices = mesh,graph,update,devices
        self.tokens = graph.metadata.get("tokens")
        self.route = mesh.config.get("route_key",graph.metadata.get("input_key",""))
        self.random = mesh.config.get("random_key",self.route)
        self.positions = {}
        self.supervised = {}
        self.weights = {}
        if update:
            require(len(update.packs)==mesh.dims["G"] and update.tokens==self.tokens,
                    "batch","workload",len(update.packs),mesh.dims["G"])
            cursor = label = 0
            self.offsets = []
            for pack in update.packs:
                self.offsets.append((cursor,label))
                cursor += len(pack.valid)
                label += sum(w>0 for _,_,w in pack.labels)
            self.labels = label

    def bind(self,rank,wave,layer,stage):
        self.rank,self.wave,self.layer,self.stage = rank,wave,layer,stage
        self.device = self.devices[rank]
        if wave is None:
            self.samples,self.rows = (),None
            return
        slot = self.mesh.slot(rank,wave)
        self.samples = slot.samples
        cp = self.mesh.group(rank,"CP",wave)
        key = wave, slot.index, cp.ordinal
        if key not in self.positions:
            if self.update is None:
                require(self.mesh.dims["G"]==1,"workload","positions")
                self.positions[key] = split_positions(self.tokens or 0,len(cp.members),cp.ordinal)
            else:
                tokens, labels = [], []
                for i in slot.samples:
                    pack = self.update.packs[i]
                    base, y = self.offsets[i]
                    cfg = self.mesh.config
                    part = split_positions(pack.capacity,len(cp.members),cp.ordinal,
                                           cfg.get("pattern","continuous"),cfg.get("shift",0))
                    valid = {offset:j for j,offset in enumerate(pack.valid)}
                    label = {pos:y+j for j,pos in enumerate(p for p,_,w in pack.labels if w>0)}
                    for offset in part:
                        if offset in valid:
                            tokens.append(base+valid[offset])
                        if offset in label:
                            labels.append(label[offset])
                self.positions[key] = Index.gather(tokens)
                self.supervised[key] = Index.gather(labels)
        self.rows = self.positions[key]
        self.label_rows = self.supervised.get(key)

    def row_indices(self,call,size):
        if self.wave is None:
            return None
        if self.update and size==self.labels and (
                call.op in ("Loss","LossGrad") or call.attrs.get("name") in ("labels","weights","supervised")
                or size!=self.tokens):
            return self.label_rows
        return self.rows if size==self.tokens else None

    def cut(self,size,group,decl):
        members = self.mesh.group(self.rank,group)
        return split_axis(size,len(members.members),members.ordinal,decl.get("tail","equal"),
                          decl.get("block",1),decl.get("block_tail",False),(group,self.rank))

def _parameter(ctx,param,base,decl):
    mesh, rank = ctx.mesh, ctx.rank
    name = param.name
    axes = [Index.full(i) for i in param.shape]
    expansion, replicas = "F","R"
    tp = mesh.group(rank,"TP")
    split = False
    if param.category=="engram":
        axes[0] = mesh.table_rows(name,rank)
        require(mesh.config["tables"][name]["rows"]==param.shape[0], "rows", name, param.shape[0])
        copies = mesh.group(rank,"Rt."+name)
        shape = tuple(a.valid for a in axes)
        return ParameterLayout(name,rank,shape,Index.full(prod(shape)),(rank,),copies.members,
                               copies.ordinal==0,copies.members,axes)
    if param.category=="routed":
        expansion, replicas = "J","K"
        tp = mesh.group(rank,"U")
        axes[0] = Index.gather(mesh.expert_ids(rank,ctx.layer))
        target = decl.get("expert_axis")
        if target:
            axis = -1 if (target=="n") != bool(base.attrs.get("transpose_w")) else -2
            axes[axis] = ctx.cut(param.shape[axis],"U",decl)
            split = True
    elif base.op=="Linear":
        kind = decl.get("kind","replicated")
        bias = len(axes)==1
        if kind=="column" or kind=="row" and not bias:
            axis = 0 if bias else int((kind=="column") != bool(base.attrs.get("transpose_w")))
            axes[axis] = ctx.cut(param.shape[axis],"TP",decl)
            split = True
    shard, copies = mesh.group(rank,expansion), mesh.group(rank,replicas)
    shape = tuple(a.valid for a in axes)
    residents = mesh.config.get("residents",{}).get(name,{})
    storage = split_axis(prod(shape),len(shard.members),shard.ordinal,residents.get("tail","equal"),
                         residents.get("block",1),residents.get("block_tail",False),name)
    accountable = copies.ordinal==0 and (split or tp.ordinal==0)
    all_tp = decl.get("sp",mesh.config.get("SP",False) and base.op=="RMSNorm")
    contributors = []
    for replica in copies.members:
        for member in mesh.groups[replica,expansion]:
            if split:
                contributors.append(member)
            else:
                team = mesh.groups[member,tp.kind]
                contributors.extend(team if all_tp else team[:1])
    require(len(set(contributors))==len(contributors),"duplicate_gradient",name)
    return ParameterLayout(name,rank,shape,storage,shard.members,copies.members,
                           accountable,contributors,axes)


def _covers(source,target):
    return len(source.indices)==len(target.indices) and all(
        a==b or (isinstance(a,Index) and isinstance(b,Index) and a.covers(b))
        for a,b in zip(source.indices,target.indices))


def _connect(ctx,local,calls,producers,parameters):
    sources,demands = {},{}
    mesh = ctx.mesh
    for name,target in local.inputs.items():
        value = target.value
        origin = ctx.graph.producer(value)
        wave = local.wave if origin.phase in ("forward","backward") or origin.op=="Input" else None
        output = value.port if value.index is None else f"{value.port}[{value.index}]"
        waves = range(mesh.dims["M"]) if wave is None and origin.phase=="backward" else (wave,)
        options = [calls[k] for w in waves for k in producers[origin.id.index,w]]
        require(options,"no_source",local.key,value)
        ranks = {c.rank:c for c in options}
        rank = local.rank
        src = rank if rank in ranks else next((r for r in mesh.groups[rank,"PP"] if r in ranks),None)
        require(src is not None,"no_source",local.key,value)
        group = mesh.groups[src,"TP"]
        source = ranks[src].outputs[output]
        chosen = [ranks[src]]
        kind = None
        inverse = "identity"
        members = group
        if local.op=="Aggregate" and name=="gradient":
            param = parameters[local.node.attrs["name"],rank]
            members = param.contributors
            chosen = [c for c in options if c.rank in members]
            require(len(members)==len(set(members)) and members,"gradient_coverage",local.key)
            require(len(chosen)==len(members)*len(waves),"gradient_coverage",local.key)
            if len(members)>1 or chosen[0].rank!=rank:
                kind,inverse = "GradientSum","distribute"
                members = tuple(dict.fromkeys((*members,*param.expansion,*param.replicas,rank)))
        elif target.parameter and local.phase in ("forward","backward"):
            param = parameters[target.parameter,src]
            members = param.expansion
            if len(members)>1:
                chosen = [ranks[r] for r in members]
                kind,inverse = "Expand","ReduceScatter"
        elif source.shard.reduction=="sum":
            chosen = [ranks[r] for r in group]
            if source.indices==target.indices:
                kind,inverse = "AllReduce","identity"
            else:
                kind,inverse = "ReduceScatter","AllGather"
        elif not _covers(source,target):
            chosen = [ranks[r] for r in group]
            kind,inverse = "AllGather","ReduceScatter"
        if local.op in ("SparseAttention","SparseGrad") and name in ("kv","compressed","index"):
            cp = mesh.group(src,"CP",wave)
            if len(cp.members)>1 or mesh.config.get("kv_mode")=="replicate":
                origins = [mesh.kv_path(r,chosen[0].layer,local.layer)[0] for r in cp.members]
                chosen = [ranks[r] for r in origins]
                members = tuple(dict.fromkeys((*origins,*group)))
                kind,inverse = "Context","sum_to_source"
        if src!=rank:
            if kind is None:
                kind,inverse = "P2P","P2P"
                members = (src,rank)
            elif rank not in members:
                members = (*members,rank)
        refs = tuple((c.key,output) for c in chosen)
        sources[name] = refs
        if kind:
            demands[name] = Demand(kind,inverse,members,refs,local.key,name,target)
    return replace(local,sources=sources,demands=demands)


def _terminal_gradients(graph,mesh,calls):
    demands = []
    for local in calls.values():
        if local.op!="LinearDX" or local.outputs["grad"].shard.reduction!="sum":
            continue
        block = local.outputs["grad"]
        if graph.uses(block.value):
            continue
        group = mesh.groups[local.rank,"TP"]
        sources = tuple(((local.node.id.index,local.wave,rank),"grad") for rank in group)
        forward = calls[local.node.forward.index,local.wave,local.rank]
        key,port = next(((k,p) for k,p in forward.sources["x"] if k[-1]==local.rank),
                        forward.sources["x"][0])
        original = calls[key].outputs[port]
        state = original.shard.layout
        axes = original.indices
        target = replace(block,shape=original.shape,physical=original.physical,
                         shard=replace(block.shard,indices=axes,replicas=original.shard.replicas,
                                       layout=state,reduction="complete"))
        kind,inverse = ("AllReduce","identity") if axes==block.indices else ("ReduceScatter","AllGather")
        demands.append(Demand(kind,inverse,group,sources,local.key,"grad",target))
    return tuple(demands)


class LayoutPlanner:
    def __init__(self,catalog,workload=None,devices=()):
        self.catalog,self.workload,self.devices = catalog,workload,tuple(devices)

    @classmethod
    def from_prepared(cls,prepared):
        return cls(prepared.catalog,prepared.workload,prepared.machine.devices)

    def partition(self,graph,training):
        try:
            return self._partition(graph,freeze(training))
        except Incompatible as exc:
            return replace(exc.failure,work=graph.work)
        except (KeyError,ValueError,TypeError,IndexError) as exc:
            return Failure("REJECTED","schema","layout",work=graph.work,actual=str(exc))

    def _partition(self,graph,training):
        if graph.gaps:
            return replace(graph.gaps[0],work=graph.work)
        meta = graph.metadata
        update = None
        if self.workload:
            update = self.workload.sequences[meta["sequence"]].updates[meta["attempt"]]
            require(meta["input_key"]==digest((update.positions,update.packs)),"version","workload")
        layers = [_layer(node) for node in graph.calls]
        config = dict(training)
        count = 1+max((i for i in layers if i is not None),default=0)
        config.setdefault("layers",count)
        if update:
            config.setdefault("G",len(update.packs))
            config.setdefault("attempt",meta["attempt"])
            config.setdefault("route_key",digest((update.routes,self.workload.sparse)))
            config.setdefault("random_key",digest((self.workload.seed,self.workload.draws)))
            if config.get("waves"):
                if "visible" not in config and "work_terms" in config:
                    config["visible"] = tuple(visible_load(pack,config["work_terms"])
                                              for pack in update.packs)
                visible = config.get("visible",())
                require(len(visible)==len(update.packs) and
                        all(item["length"]==pack.capacity for item,pack in zip(visible,update.packs)),
                        "length","visible")
        for node in graph.calls:
            if node.op=="SparseAttention":
                config.setdefault("kv_heads",node.inputs["kv"].spec.shape[1]//node.attrs["d"])
                config.setdefault("heads",node.attrs["heads"])
        mesh = Mesh.build(config)
        require(len(mesh.stages)>=count,"stage","layers")
        devices = self.devices or tuple(range(mesh.dims["N"]))
        require(len(devices)==mesh.dims["N"],"mesh_size","devices",len(devices),mesh.dims["N"])
        ctx = _Context(graph,mesh,update,devices)
        choices = {}
        mapping = training.get("layouts",{})
        for node in graph.calls:
            ref = selection(mapping,node)
            options = self.catalog.layouts(node.key)
            if ref is None and node.forward is not None and node.op in LINEAR:
                kind = choices[node.forward.index].kind
                options = [o for o in options if o.get("kind","replicated")==kind]
            decl = choose(self.catalog,options,ref,node,"layout")
            kind = decl.get("kind","replicated")
            if kind not in RULES:
                raise Incompatible("missing_implementation",node.op,kind,pending=True)
            choice = RULES[kind](decl).options(node,mesh)
            if node.forward is not None and node.op in LINEAR:
                require(choices[node.forward.index].kind==kind,"inverse",node.id.index,kind)
            choices[node.id.index] = choice

        # Resolve layerless sources, parameter state and updates from their actual users.
        param_layers = {}
        users = {}
        for node in graph.calls:
            if node.op=="Parameter":
                ref = node.outputs["value"]
                if not ref.spec.parameter.frozen and graph.metadata.get("states"):
                    require(ref.value_id in graph.gradients,"gradient_coverage",node.id.index)
                uses = [graph.calls[u.node.index] for u in graph.uses(ref.value_id)
                        if graph.calls[u.node.index].phase=="forward"]
                users[node.attrs["name"]] = uses or [node]
                param_layers[node.attrs["name"]] = layers[uses[0].id.index] if uses else layers[node.id.index]
        for i,node in enumerate(graph.calls):
            if node.forward is not None:
                layers[i] = layers[node.forward.index]
            elif node.op=="Input":
                uses = graph.uses(node.outputs["value"].value_id)
                if uses:
                    layers[i] = layers[uses[0].node.index]
            elif node.op=="Parameter" or node.phase in ("initialize","update","source"):
                state = next((getattr(v,"state",None) for _,v in node.outputs.items()),None)
                layers[i] = param_layers.get(node.attrs.get("name",state),layers[i])
            if layers[i] is None and node.module in ("loss","head"):
                layers[i] = count-1

        parameters = {}
        per_rank = defaultdict(dict)
        for name,uses in users.items():
            layer = param_layers[name]
            stage = mesh.stages[layer or 0]
            for rank in mesh.physical:
                if mesh.coordinates[rank][0]!=stage[0]:
                    continue
                ctx.bind(rank,None,layer,stage)
                for user in uses:
                    pl = _parameter(ctx,graph.parameters[name],user,choices[user.id.index].declaration)
                    require(parameters.setdefault((name,rank),pl)==pl,"parameter_layout",name)
                    per_rank[rank][name] = pl

        calls = {}
        producers = defaultdict(list)
        for node in graph.calls:
            i = node.id.index
            layer = layers[i]
            stage = mesh.stages[layer or 0]
            repeat = node.phase in ("forward","backward") or node.op=="Input"
            waves = range(mesh.dims["M"]) if repeat else (None,)
            for wave in waves:
                for rank in mesh.physical:
                    p = mesh.coordinates[rank][0]
                    if stage[0]!=p and not (layer is None and node.phase=="update"):
                        continue
                    ctx.bind(rank,wave,layer,(p,stage[1]))
                    ctx.weights = per_rank[rank]
                    option = choices[i]
                    rule = RULES[option.kind](option.declaration,ctx)
                    local = rule.partition(node,option,rank)
                    local = _connect(ctx,local,calls,producers,parameters)
                    calls[local.key] = local
                    producers[i,wave].append(local.key)
        terminal = _terminal_gradients(graph,mesh,calls)
        return ShardedGraph(graph,mesh,calls,parameters,self.catalog,ctx.positions,terminal,
                            meta.get("source","synthetic"))
