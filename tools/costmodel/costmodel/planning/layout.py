"""Symbolic placement. No message numbers, service estimates or buffer addresses."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from itertools import accumulate, batched, count, pairwise
from functools import cached_property
from math import prod
from operator import attrgetter
from types import SimpleNamespace
from typing import Optional

from ..common.contracts import (Failure, Incompatible, FrozenRecord, ShardId, ValueVersion, ValueId, NodeId,
                                digest, freeze, require, _record_key)
from ..common.encoding import BITS, byte_size, contiguous_strides
from ..model.graph import DimExpr, WorkDomain
from ..model.model import _bind, row_reductions
from ..model.operators.linear import projection_dims
from ..task.catalog import matches
from ..task.prepare import require_bindings
from .columns import admit, native
from .mesh import Index, Mesh, split_axis, split_positions
from .prefetch import DensePrefetch, ExpertPrefetch
from .vision import image_price, launch_order
from .vocabulary import member_costs, member_exchange


class LayoutOptions(FrozenRecord):
    rule: tuple
    kind: str
    axes: Mapping
    reduction: str
    declaration: Mapping

    def sequence_parallel(self, mesh, node):
        return self.declaration.get("sp", mesh.config.get("SP") and node.traits.get("sp"))

    def cut(self, node, port):
        axis, group = self.axes.get(port, (None, None))
        if axis is not None and port in ("x", "w") and node.attrs.get("transpose_" + port):
            axis = 1 - axis
        return axis, group


class Block(FrozenRecord):
    shard: ShardId
    shape: tuple
    physical: tuple
    parameter: object = None

    value = property(attrgetter("shard.version.value"))
    indices = property(attrgetter("shard.indices"))


class ParameterLayout(FrozenRecord):
    name: str
    rank: int
    shape: tuple
    resident: Index
    expansion: tuple
    replicas: tuple
    norm_owner: bool
    contributors: tuple
    axes: tuple


def parameter_storage(graph, value, layout, storage_format=None):
    """A resident replica keeps the source allocation. Repacked shards own local storage."""
    tensor = graph.metadata.get("tensors", {}).get(value)
    if not tensor or "storage_bytes" not in tensor:
        return None
    spec = graph.values[value].spec
    if not spec.parameter:
        return None
    shape, dtype = spec.shape, spec.dtype
    if layout and (layout.shape != shape or layout.resident != Index.full(prod(shape))):
        return None
    size = byte_size(shape, dtype)
    if storage_format and (storage_format.get("bits", BITS[dtype]) != BITS[dtype]
                           or byte_size(shape, dtype, storage_format) != size):
        return None
    if (tensor["storage_bytes"] != size or tensor["offset"] or tensor["stride"] != contiguous_strides(shape)
            or any(spec.parameter.name in group for group in graph.metadata.get("shared_storage", ()))):
        return tensor
    return None


class Demand(FrozenRecord):
    kind: str
    inverse: str
    members: tuple
    sources: tuple
    target: tuple
    port: str
    block: Block
    scope: tuple = ()


def tensor_dimensions(node, inputs, outputs, attribute):
    """Use the same ordered tensor operands and primary result as FX capture."""
    shape = attrgetter(attribute)
    sizes = [prod(shape(inputs[str(k)])) for k, ref in node.inputs.items()
             if hasattr(ref, "spec") and not (node.traits.get("rng_stream") and k.name == "rng")]
    dims = dict(size=prod(shape(outputs["out0"])), input=sizes[0] if sizes else 0,
                source=sizes[-1] if sizes else 0)
    if ports := node.traits.get("expert_ports"):
        port = ports[0]
        block = inputs[port] if port in inputs else outputs[port]
        dims["width"] = prod(shape(block)[1:])
    return dims


class LocalCall(FrozenRecord):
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

    def operands(self, output=False):
        """Recover the schema order lost when block maps are frozen."""
        ports,blocks = (self.node.outputs,self.outputs) if output else (self.node.inputs,self.inputs)
        return ((str(k), blocks[str(k)]) for k, v in ports.items() if hasattr(v, "spec")
                and not (self.node.traits.get("rng_stream") and k.name == "rng"))

    def kernels(self, catalog):
        declared = self.choice.declaration.get("kernel")
        return (declared,) if declared else catalog.kernels(self, self.device)

    @property
    def key(self):
        return self.choice.declaration.get("instance",self.node.id.index),self.wave,self.rank
    op = property(attrgetter("node.op"))
    version = property(attrgetter("node.version"))
    phase = property(lambda self:self.choice.declaration.get("phase",self.node.phase))


class ShardedGraph(FrozenRecord):
    graph: object
    mesh: Mesh
    calls: Mapping
    parameters: Mapping
    catalog: object
    positions: Mapping
    terminal: tuple
    source: str = "synthetic"
    schema: str = "D04.v1"

    @cached_property
    def fingerprint(self):
        shared = tuple(map(_record_key, (Block, ShardId, LayoutOptions, ValueVersion)))
        calls = tuple(native.training_digest(page, shared) for page in batched(self.calls.items(), 256))
        return native.training_digest(replace(self, graph=self.graph.fingerprint, calls=calls))

    @property
    def demands(self):
        return tuple(d for local in self.calls.values() for d in local.demands.values()) + self.terminal

    def dispatchers(self, node, wave, port="x"):
        """Return row -> (unique physical sender, ranks supplying missing hidden pieces)."""
        rows = defaultdict(dict)
        teams = {}
        for rank in self.mesh.physical:
            call = self.calls.get((node, wave, rank))
            if call is None:
                continue
            width = call.node.inputs[port].spec.shape[-1]
            for source, out in call.sources[port]:
                block = self.calls[source].outputs[out]
                indices, hidden = block.indices
                require(len(hidden.runs) == 1 and hidden.runs[0][2] == 1,
                        "hidden_gap", source, hidden)
                team = self.mesh.groups[source[-1], "TP"]
                for row in indices:
                    rows[row][source[-1]] = hidden.runs[0][:2]
                    require(teams.setdefault(row, team) == team, "duplicate_gradient", node, row)
        return freeze({row: self.mesh.dispatcher(teams[row][0], holdings, width)
                       for row, holdings in rows.items()})

    def route_slots(self, node, wave, routes, port="x"):
        senders = self.dispatchers(node, wave, port)
        layer = self.graph.calls[node].layer
        for row, (owner, missing) in senders.items():
            for slot, expert in routes.rows[row].active():
                destinations = self.mesh.expert_destinations(owner, layer, expert)
                yield row, slot, owner, missing, expert, destinations


def selection(mapping, node, rank=None):
    for k in ((node.id.index,rank),node.id.index,node.module+"."+node.op,node.op,"*"):
        if k in mapping:
            return mapping[k]


def choose(catalog, rules, ref, node, family):
    location = f"{family}[{node.id.index}].{node.op}"
    if ref is None and not rules and node.traits.get("control"):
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


# A layout declares the default logical cuts and output reduction.
_LAYOUTS = {
    "replicated": ({}, "complete"),
    "column": ({"w": 1, "y": 1, "bias": 0}, "complete"),
    "row": ({"x": 1, "w": 0}, "sum"),
}


def _kind(rule, projection):
    kind = rule.get("kind", "replicated")
    axes = rule.get("axes")
    if projection and kind == "replicated" and isinstance(axes, Mapping):
        weight = axes.get("w")
        if isinstance(weight, tuple) and weight:
            weight = weight[0]
        if type(weight) is int:
            return ("row", "column")[weight % 2]
    return kind


def _options(call, rule):
    projection = "projection" in call.traits
    kind = _kind(rule, projection)
    require(kind in _LAYOUTS, "missing_implementation",call.op,kind,pending=True)
    require(kind == "replicated" or projection, "incompatible", call.op, kind)
    require(type(rule.get("sp", False)) is bool, "schema", (call.op, "sp"))
    defaults, reduction = _LAYOUTS[kind]
    declared = rule.get("axes") or {}
    require(isinstance(declared, Mapping), "axes", call.op, declared)
    axes = {}
    ranks = {"x": 2, "w": 2, "y": 2, "bias": 1}
    if declared and not projection:
        ranks = {str(key): len(ref.spec.shape) for pack in (call.inputs, call.outputs)
                 for key, ref in pack.items() if hasattr(ref, "spec")}
    for port, spec in {**defaults, **declared}.items():
        ndim = ranks.get(port, 0)
        if type(spec) is int:
            spec = spec, "TP"
        require(isinstance(spec, tuple) and len(spec) == 2, "axes", call.op, spec)
        axis, group = spec
        require(type(axis) is int and -ndim <= axis < ndim and isinstance(group, str),
                "axes", (call.op, port), spec)
        axes[port] = axis % ndim, group
    return LayoutOptions((rule["id"], rule["version"]), kind, axes, reduction, rule)


def _aligned_inputs(node, inputs, result, rule):
    """Map output coordinates back to pointwise and concatenation operands."""
    shape = node.outputs["out0"].spec.shape
    operands = [(str(k), v.spec.shape) for k, v in node.inputs.items()]
    cat = rule == "concat"
    axis = None
    if cat and len(operands) > 1:
        # Derive the axis from the full tensor contract before partitioning.
        axes = [i for i, length in enumerate(shape)
                if all(len(s) == len(shape) and s[:i] + s[i+1:] == shape[:i] + shape[i+1:]
                       for _, s in operands) and sum(s[i] for _, s in operands) == length]
        require(len(axes) == 1, "row_layout", node.id, "ambiguous concatenation axis", pending=True)
        axis, = axes
    offset = 0
    for name, operand in operands:
        block = inputs[name]
        indices = []
        for i, size in enumerate(operand):
            j = len(shape) - len(operand) + i
            require(j >= 0, "row_layout", node.id, name, pending=True)
            selected = result.indices[j]
            if j == axis:
                if selected != Index.full(shape[j]):
                    selected = Index.gather(p - offset for p in selected if offset <= p < offset + size)
                else:
                    selected = Index.full(size)
                offset += size
            elif not cat and size == 1 and size != shape[j]:
                selected = Index.full(1)
            else:
                require(size == shape[j], "row_layout", node.id, name, pending=True)
            indices.append(selected)
        if tuple(indices) != block.indices:
            # Only a proven subregion can use the source's physical pitches.
            require(covers(block.indices, indices) and all(a == b or not b.pad
                    for a, b in zip(block.indices, indices, strict=True)),
                    "row_layout", node.id, name, pending=True)
            inputs[name] = replace(block, shard=replace(block.shard, indices=tuple(indices)),
                                   shape=tuple(i.valid for i in indices),
                                   physical=tuple(i.extent for i in indices))


def _state_copies(graph, state_path, sums, invocation):
    """Find the pure subgraph needed at both invocation and update scope."""
    # Trace update consumers backwards, stopping at the committed write.
    # Reading the new buffer from the loss must never execute its writer twice.
    roots = {value for mutation in graph.metadata.get("mutations", {}).values()
             for value in mutation.get("history", (mutation["write"],))}
    update = {graph.metadata.get("objective")}
    for node in reversed(graph.calls):
        if node.id not in state_path or any(v.value_id in update for _, v in node.outputs.items()):
            update.update(v.value_id for key, v in node.inputs.items()
                          if v and v.value_id not in roots and invocation.get((node.id, key.name)) != "copy")

    # Propagate divergence only through actual data dependencies. Inputs
    # independent of the sum (including read-only views) keep their owners.
    divergent = set(sums)
    copies = {}
    for node in graph.calls:
        # An explicitly slot-bound reader already has the same input as
        # the transition, even if its result also feeds a differentiable loss.
        if node.id not in state_path or not any(
                ref and ref.value_id in divergent and invocation.get((node.id, key.name)) not in ("copy", "sum")
                for key, ref in node.inputs.items()):
            continue
        outputs = {v.value_id for _, v in node.outputs.items()}
        if not outputs.intersection(update) or outputs.intersection(roots):
            continue
        require(node.phase == "forward" and node.replay.allowed and not node.has_effects
                and not outputs.intersection(sums) and not node.traits.get("route_port"),
                "state_scope", node.id, "cannot separate invocation and update", pending=True)
        copies[node.id.index] = len(graph.calls) + node.id.index
        divergent.update(outputs)
    return copies


def _slot_copy(local, instance):
    """Keep the logical node for work and kernel selection, version its physical result."""
    attrs = dict(local.node.attrs, scope="invocation")
    decl = dict(local.choice.declaration, instance=instance)
    outputs = {}
    for port, block in local.outputs.items():
        version = block.shard.version
        current = replace(version, positions=(*version.positions, "invocation"))
        outputs[port] = replace(block, shard=replace(block.shard, version=current))
    node = replace(local.node, attrs=attrs, traits=dict(local.node.traits, state_copy=True))
    return replace(local, node=node, outputs=outputs, choice=replace(local.choice, declaration=decl))


class _Context:
    def __init__(self,graph,mesh,update,devices):
        self.mesh, self.graph, self.update, self.devices = mesh,graph,update,devices
        self.tokens = graph.metadata.get("tokens")
        self.row_axes = graph.metadata.get("row_axes", {})
        self.routed_calls = set()
        self.expert_gradients = {}
        for value, (_, name) in self.row_axes.items():
            if name.startswith("accepted."):
                self.routed_calls.add(value.node)
                self.routed_calls.update(use.node for use in graph.uses(value))
        self.row_dims = graph.metadata.get("row_dims", {})
        self.row_work = graph.metadata.get("row_work", {})
        self.reductions, self.once, self.tp_sums = {}, set(), set()
        self.state_sums = set()
        self.state_path = set()
        self.state_copies = {}
        self.partitioned = any(mesh.dims[k] > 1 for k in ("D", "C", "M"))
        self.invocation = graph.metadata.get("invocation_ports", {}) if self.partitioned else {}
        self.invoked_params = {graph.calls[node.index].attrs["name"]
                               for node, port in self.invocation if port == "gradient"}
        if self.invocation and mesh.config.get("waves"):
            # A mutable value follows its physical rank across waves. A
            # regrouped slot need not hold equivalent histories on all lanes.
            width = mesh.dims["C"]
            require(all(tuple(slot.members) == tuple(range(slot.index * width, (slot.index + 1) * width))
                        for slot in mesh.slots), "state_scope", "waves", "moving CP owners", pending=True)
        if (self.row_axes or self.invocation) and (self.partitioned or mesh.dims["T"] > 1):
            self.reductions, gaps, once = row_reductions(graph)
            # Mutable buffers belong to one replica invocation. Trace their
            # data inputs, not the RNG stream or the next optimizer update.
            ancestors = {slot["write"] for slot in graph.metadata.get("state_slots", {}).values()
                         if "write" in slot and slot["name"] in graph.metadata["buffers"]}
            ancestors.update(graph.calls[node.index].inputs[port].value_id
                             for (node, port), scope in self.invocation.items() if scope == "copy")
            if ancestors:
                for node in reversed(graph.calls):
                    if any(v.value_id in ancestors for _, v in node.outputs.items()):
                        self.state_path.add(node.id)
                        ancestors.update(v.value_id for _, v in node.inputs.items() if v)
                self.state_sums = self.reductions.keys() & ancestors
                if self.state_sums and (mesh.dims["M"] > 1 or mesh.dims["D"] > 1):
                    self.state_copies = _state_copies(graph, self.state_path, self.state_sums, self.invocation)
            if self.partitioned:
                self.once = once
                self.state_sums.update(graph.calls[node.index].inputs[port].value_id
                                       for (node, port), scope in self.invocation.items() if scope == "sum")
            if gaps:
                node, reason = next(iter(gaps.items()))
                raise Incompatible("row_layout", node, reason, pending=True)
        self.route = mesh.config.get("route_key",graph.metadata.get("input_key",""))
        self.random = mesh.config.get("random_key",self.route)
        self.positions = {}
        self.supervised = {}
        self.weights = {}
        self.routing = {}
        self.slot_indices = {}
        if update:
            require(len(update.packs)==mesh.dims["G"] and update.tokens==self.tokens,
                    "batch","workload",len(update.packs),mesh.dims["G"])
            tokens, labels = count(),count()
            self.offsets = [(dict(zip(pack.valid,tokens)),dict(zip((p for p,_,w in pack.labels if w>0),labels)))
                            for pack in update.packs]

    def bind(self,rank,wave,layer,stage):
        self.rank,self.wave,self.layer,self.stage = rank,wave,layer,stage
        self.device = self.devices[rank]
        if wave is None:
            self.samples = ()
            return
        slot = self.mesh.slot(rank,wave)
        self.samples = slot.samples
        cp = self.mesh.group(rank,"CP",wave)
        key = wave, slot.index, cp.ordinal
        if key not in self.positions:
            cfg = self.mesh.config
            split = len(cp.members), cp.ordinal, cfg.get("pattern","continuous"), cfg.get("shift",0)
            if self.update is None:
                require(self.mesh.dims["G"]==1,"workload","positions")
                self.positions[key] = split_positions(self.tokens or 0, *split)
                labels = self.graph.metadata.get("supervised", 0)
                if labels:
                    require(len(cp.members)==1 or labels==self.tokens,"workload","labels")
                self.supervised[key] = self.positions[key] if labels == self.tokens else Index.full(labels)
            else:
                tokens, labels = [], []
                for i in slot.samples:
                    pack = self.update.packs[i]
                    valid, label = self.offsets[i]
                    part = split_positions(pack.capacity, *split)
                    tokens.extend(valid[p] for p in part if p in valid)
                    labels.extend(label[p] for p in part if p in label)
                self.positions[key] = Index.gather(tokens)
                self.supervised[key] = Index.gather(labels)
        self.row_sets = {"tokens": self.positions[key], "supervised": self.supervised[key]}
        if route := self.routing.get((layer, wave, rank)):
            self.row_sets[f"accepted.{layer}"] = route.accepted
        self.extents = {name:index.valid for name,index in self.row_sets.items()}

    def cut(self,size,group,decl):
        require((self.rank, group) in self.mesh.groups, "axes", self.rank, group)
        members = self.mesh.group(self.rank, group, self.wave)
        return split_axis(size,len(members.members),members.ordinal,decl.get("tail","equal"),
                          decl.get("block",1),decl.get("block_tail",False),(group,self.rank))

    def _owned_add(self, call):
        # A static term contributes once per update. An invocation term
        # added to a row sum contributes once per slot, on its first CP rank.
        # Within a pure slot expression each CP lane forms its own identical
        # result, so the static addend belongs to the first slot on every lane.
        if self.wave is None or not (self.once or self.invocation):
            return call
        d, c = self.mesh.coordinates[self.rank][1:3]
        static = None
        for key, _ in call.inputs.items():
            port = call.id, key.name
            scope = self.invocation.get(port)
            if ((port in self.once and (self.wave or d or c))
                    or (scope == "slot" and c) or (scope == "update" and (self.wave or d))):
                static = key
                break
        if static is None:
            return call
        inputs = call.inputs
        require(call.op == "aten.add.Tensor" and len(inputs.entries) == 2,
                "row_layout", call.id, "replicated contribution", pending=True)
        if static == inputs.entries[0][0]:
            require(call.attrs.get("alpha", 1) == 1, "row_layout", call.id,
                    "scaled partial plus replicated destination", pending=True)
            (left, x), (right, y) = inputs.entries
            inputs = replace(inputs, entries=((left, y), (right, x)))
        return replace(call, inputs=inputs, attrs=dict(call.attrs, alpha=0))

    def _partial(self, call, choice, inputs, value):
        role = self.reductions[value]
        # The mesh already proves disjoint sample slots and CP positions.
        # Only an actual TP cut of a contracted axis adds its lanes as
        # contributors. Replicated TP copies must never multiply the value.
        for port, block in inputs.items():
            row = self.row_axes.get(block.value)
            if not row or row[1] != role:
                continue
            axis = row[0]
            if self.mesh.dims["T"] > 1 and (call.op == "aten.sum.default" or call.traits.get("reduce_axis")):
                decl = choice.declaration
                cut, group = choice.cut(call, port)
                if cut is not None:
                    require(group in ("TP", "SP"), "row_layout", call.id, group, pending=True)
                if choice.sequence_parallel(self.mesh, call) and port not in decl.get("static", ()):
                    require(cut in (None, axis), "row_layout", call.id, "diagonal cut", pending=True)
                    cut = axis
                if cut == axis or cut is not None and call.op == "aten.sum.default":
                    self.tp_sums.add(value)
                    if cut == axis:
                        require(port not in decl.get("static", ()), "row_layout", call.id, port, pending=True)
                        continue
            require(block.indices[axis] == self.row_sets[role], "row_layout", call.id,
                    "incomplete reduction input", pending=True)
        return self.partial(value, self.rank, self.wave)

    def partial(self, value, rank, wave):
        if value in self.tp_sums:
            return True
        if value in self.state_sums:
            return len(self.mesh.slot(rank, wave).members) > 1
        return self.partitioned

    def partition(self, call, choice):
        call = self._owned_add(call)
        rank,domain,decl = self.rank,dict(call.domain.dims),choice.declaration
        if call.traits.get("split_columns"):
            width, tail = divmod(call.attrs["b"], call.attrs["columns"])
            domain["width"] = width + (self.mesh.coordinates[rank][-1] < tail)
        route = self.routing.get((self.layer, self.wave, self.rank))
        role = call.traits.get("route_port")
        experts = None
        expert_slots = None
        if isinstance(domain.get("rows"), tuple) and (
                decl.get("expert") or call.traits.get("expert_ports") or call.id in self.routed_calls):
            # Individual dW calls own one matrix, but routing partitions the full forward histogram.
            expert = domain.get("expert_index")
            rows = domain["rows"] if expert is None else self.graph.calls[call.forward.index].domain["rows"]
            require(len(rows)==self.mesh.expert_count(self.layer),"expert_rows",self.layer,len(rows))
            experts = self.mesh.expert_ids(rank,self.layer)
            local = self.mesh.config.get("expert_rows", {}).get((self.layer, self.wave, rank))
            domain["rows"] = local if local is not None else tuple(rows[i] for i in experts)
            require(len(domain["rows"]) == len(experts), "expert_rows", call.id)
            if expert is not None:
                index = experts.index(expert) if expert in experts else None
                size = domain["rows"][index] if index is not None else 0
                domain.update(rows=(size,), m=size)
                if route:
                    expert_slots = Index.gather(route.groups[index] if size else ())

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
                if self.expert_gradients and not param:
                    param = self.expert_gradients.get(ref.value_id)
                slot_ids = self.slot_indices.get((ref.value_id, self.wave, rank))
                if slot_ids is not None:
                    axes[0] = slot_ids
                    state = "shard"
                elif param and (layout := self.weights.get((param.name,rank))):
                    axes = layout.axes
                    state = "replicated" if shape==layout.shape else "shard"
                elif shape:
                    axes, state = self._partition_axes(call,choice,name,output,axes,ref,experts)
                    if expert_slots is not None and not output and name in ("dy", "x"):
                        axes[0], state = expert_slots, "shard"
                if output and ref.value_id in self.reductions and self._partial(call, choice, inputs, ref.value_id):
                    state = "sum"
                blocks[name] = _version(ref,self,axes,state)
            return blocks
        inputs = ports(call.inputs, False)
        outputs = ports(call.outputs, True)
        if call.traits.get("reduce_axis"):
            axes = inputs["x"].indices
            axis = call.attrs.get("axis", -1)
            require(-len(axes) <= axis < len(axes), "axis", call.id, axis)
            axis %= len(axes)
            kept = (*axes[:axis], *axes[axis+1:])
            unit = (*axes[:axis], Index.full(1), *axes[axis+1:])
            require(outputs["y"].indices in (kept, unit), "row_layout", call.id,
                    outputs["y"].indices, kept, pending=True)
        weighted = role in ("weighted_output", "gate_gradient", "expert_gradient")
        at_source = route and (role == "token_gradient" or weighted and route.weighting == "source")
        if self.wave is not None and (call.id in self.row_dims or call.id in self.row_work):
            local_rows = {}
            for port, block in (*inputs.items(), *outputs.items()):
                row = self.row_axes.get(block.value)
                if row and port not in decl.get("static", ()):
                    axis, name = row
                    size = block.shape[axis]
                    require(local_rows.setdefault(name, size) == size,
                            "row_layout", call.id, size, local_rows[name], pending=True)
            extents = {**self.extents, **local_rows}
            if at_source:
                extents[f"accepted.{self.layer}"] = sum(route.source_rows)
            if dims := self.row_dims.get(call.id):
                domain.update(_bind(dims, extents))
            if work := self.row_work.get(call.id):
                # Unregistered VJPs carry the operation's own symbolic work.
                # Localize its row terms without changing the logical graph.
                terms = _bind(work, extents)
                counts = {**call.work.counts, **terms.pop("counts")}
                call = replace(call, work=replace(call.work, counts=counts, **terms))
        if call.traits.get("captured") and "size" in domain:
            if rule := self.graph.metadata.get("port_layouts", {}).get(call.id):
                _aligned_inputs(call, inputs, outputs["out0"], rule)
            domain.update(tensor_dimensions(call, inputs, outputs, "shape"))
            # A returned slot is combined at its weighting owner. The tensor
            # shard at the other end of the exchange can have a different size.
            if at_source:
                domain["rows"] = route.source_rows
        elif choice.axes and domain.keys() == {"size"}:
            result = next(iter(outputs.values()))
            require(all(b.indices == result.indices for b in inputs.values()),
                    "row_layout", call.id, "unaligned elementwise inputs", pending=True)
            size = prod(result.shape)
            if call.forward and size != domain["size"] and "work_key" not in call.traits:
                require(all(n == domain["size"] for n in call.work.counts.values()),
                        "row_layout", call.id, "elementwise gradient", pending=True)
                call = replace(call, work=replace(call.work, counts=dict.fromkeys(call.work.counts, size)))
            domain["size"] = size
        elif choice.axes and call.traits.get("context") and "kv" in domain:
            # Replicated KV inputs can contain more heads than this query slice uses.
            query = (outputs.get("y") or inputs["dy"]).indices[1]
            width = domain["d"]
            require(len(query.runs) == 1, "row_layout", call.id, query, pending=True)
            start, stop, stride = query.runs[0]
            require(stride == 1 and start < stop and start % width == stop % width == 0,
                    "row_layout", call.id, "incomplete attention heads", pending=True)
            group = width * (domain["heads"] // domain["kv"])
            first, end = start // group, (stop + group - 1) // group
            kv = Index(((first * width, end * width, 1),))
            for name, block in (*inputs.items(), *outputs.items()):
                if name in ("q", "y", "k", "v"):
                    needed = kv if name in ("k", "v") else query
                    require(block.indices[1].covers(needed), "row_layout", call.id, name, needed, pending=True)
            domain.update(heads=(stop - start) // width, kv=end - first)
        elif choice.axes and "h" in domain and "x" in inputs and ("r" in inputs or "r" in outputs):
            require(inputs["x"].shape[1] == domain["h"], "row_layout", call.id,
                    "normalization needs a feature reduction", pending=True)
        if "projection" in call.traits and call.traits.get("matrix"):
            x = inputs.get("x") or outputs.get("grad")
            y = inputs.get("dy") or outputs.get("y")
            m, n = y.shape
            rows, k = x.shape[::-1] if call.attrs.get("transpose_x") else x.shape
            weight = inputs.get("w") or outputs["grad"]
            expected = (n,k) if call.attrs.get("transpose_w") else (k,n)
            require(rows == m and weight.shape == expected, "shape", call.id,
                    (rows, weight.shape), (m, expected))
            domain.update(projection_dims(m, k, n, call.traits["projection"]))
        dim = decl.get("expert_axis")
        if experts is not None and dim in ("k","n"):
            domain[dim] = self.cut(domain[dim],"U",decl).valid
        return LocalCall(call,rank,self.wave,self.layer,self.stage,self.device,choice,inputs,outputs,
                         WorkDomain(domain),{},{})

    def _partition_axes(self, call, choice, name, output, axes, ref, experts):
        shape = ref.spec.shape
        decl = choice.declaration
        logical = name
        if "projection" in call.traits:
            logical = call.traits["projection"] if output else {"dy": "y"}.get(name, name)
        axis, group = choice.cut(call, logical)
        split = decl
        state = "replicated"
        row = self.row_axes.get(ref.value_id)
        if (row and self.wave is not None and name not in decl.get("static",())
                and name not in call.traits.get("expert_ports",())):
            row_axis, source = row
            # The first pass establishes senders. Only the second pass knows the accepted slots.
            selected = axes[row_axis] if source.startswith("accepted.") and not self.routing else self.row_sets[source]
            if choice.sequence_parallel(self.mesh, call) and self.mesh.dims["T"] > 1:
                require(axis in (None, row_axis), "row_layout", call.id, "diagonal cut", pending=True)
                if axis is None:
                    axis, group, split = row_axis, "TP", {"tail": "uneven"}
            axes[row_axis] = selected
        if axis is not None:
            parent = axes[axis]
            if isinstance(parent, Index) and parent != Index.full(shape[axis]):
                # Compose direct tensor cuts with the data/context partition.
                cut = self.cut(parent.valid,group,split)
                indices = tuple(parent)
                axes[axis] = replace(Index.gather(indices[i] for i in cut), pad=cut.pad)
            else:
                axes[axis] = self.cut(shape[axis],group,split)
            state = "shard"
        if experts is not None and name in call.traits.get("expert_ports",(name,)):
            rows = call.domain["rows"]
            if len(shape)==3 and shape[0]==len(rows):
                axes[0],state = Index.gather(experts),"shard"
            elif call.id not in self.routed_calls and shape[0]==sum(rows):
                route = self.routing.get((self.layer, self.wave, self.rank))
                if route:
                    axes[0] = route.accepted
                else:
                    starts = tuple(accumulate(rows,initial=0))
                    axes[0] = Index(tuple((starts[i],starts[i+1],1) for i in experts))
                state = "shard"
        if output and self.mesh.dims["T"]>1 and (
                choice.kind == call.traits.get("partial") or name in decl.get("partial",())):
            state = "sum"
        return axes,state


def _parameter(ctx,ref,base,choices,expert_index):
    mesh, rank = ctx.mesh, ctx.rank
    param = ref.spec.parameter
    choice = choices[base.id.index]
    decl = choice.declaration
    name = param.name
    axes = [Index.full(i) for i in param.shape]
    expansion, replicas = "F","R"
    tp = mesh.group(rank,"TP")
    axis = None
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
        experts = mesh.expert_ids(rank,ctx.layer)
        if len(axes) == 2:
            require(expert_index is not None, "expert_index", name)
            if expert_index not in experts:
                axes[0] = Index.full(0)
        else:
            axes[0] = Index.gather(experts)
        target = decl.get("expert_axis")
        if target:
            axis = -1 if (target=="n") != bool(base.attrs.get("transpose_w")) else -2
    elif base.traits.get("projection") == "y":
        port = "bias" if len(axes)==1 else "w"
        axis, group = choice.cut(base, port)
        require(group in (None, "TP", "SP"), "axes", name, group)
    if axis is not None:
        axes[axis] = ctx.cut(axes[axis].valid,tp.kind,decl)
    shard, copies = mesh.group(rank,expansion), mesh.group(rank,replicas)
    shape = tuple(a.valid for a in axes)
    residents = mesh.config.get("residents",{}).get(name,{})
    storage = split_axis(prod(shape),len(shard.members),shard.ordinal,residents.get("tail","equal"),
                         residents.get("block",1),residents.get("block_tail",False),name)
    accountable = copies.ordinal==0 and (axis is not None or tp.ordinal==0)
    if name in ctx.invoked_params and mesh.dims["C"] > 1:
        # Invocation gradients are already complete within the CP slot.
        # Corresponding lanes of different slots still need gradient sync.
        require(all(len(mesh.groups[r, expansion]) == 1 for r in copies.members) and expansion == "F",
                "state_scope", name, "sharded invocation gradient", pending=True)
        copies = mesh.group(rank, "DP")
    members = [r for replica in copies.members for r in mesh.groups[replica,expansion]]
    contributors = members
    if axis is None and len(tp.members) > 1:
        # Replicated weights need every TP lane only when dW reads disjoint rows.
        gradient = ctx.graph.gradients.get(ref.value_id)
        producer = ctx.graph.producer(gradient.value_id) if gradient else base
        if producer.traits.get("projection") in ("w", "bias"):
            choice = choices[producer.id.index]
            all_tp = choice.sequence_parallel(mesh, producer) or choice.axes.get("y") in ((0, "TP"), (0, "SP"))
        else:
            all_tp = choice.sequence_parallel(mesh, base)
        teams = (mesh.groups[member,tp.kind] for member in members)
        contributors = [r for team in teams for r in (team if all_tp else team[:1])]
    require(len(set(contributors))==len(contributors),"duplicate_gradient",name)
    return ParameterLayout(name,rank,shape,storage,shard.members,copies.members,
                           accountable,contributors,axes)


def covers(source, target):
    return len(source)==len(target) and all(
        a==b or (isinstance(a,Index) and isinstance(b,Index) and a.covers(b))
        for a,b in zip(source,target))


def _complete(source,target):
    return ("AllReduce","identity") if source.indices==target.indices else ("ReduceScatter","AllGather")


def _states(ctx, calls):
    """Read each predecessor's immutable result after its single commit."""
    for read, slot in ctx.graph.metadata.get("state_slots", {}).items():
        if "write" not in slot:
            continue
        write, done, width = slot["write"], slot["done"], slot["width"]
        for key, source in calls.items():
            if key[0] != read.node.index:
                continue
            _, wave, rank = key
            require(wave is not None, "state_wave", key, pending=True)
            commit = done.node.index, wave, rank
            require(commit in calls, "state_placement", slot["name"], key, pending=True)
            start = wave * width
            node = calls[commit].node
            attrs = dict(node.attrs, versions=(start, start + width), period=ctx.mesh.dims["M"] * width)
            calls[commit] = replace(calls[commit], node=replace(node, attrs=attrs))
            if not wave:
                continue
            refs = {"previous": write, "ready": done}
            inputs, sources = {}, {}
            for port, value in refs.items():
                previous = value.node.index, wave - 1, rank
                require(previous in calls, "state_placement", slot["name"], previous, pending=True)
                inputs[port] = calls[previous].outputs[value.port]
                sources[port] = ((previous, value.port),)
            node = replace(source.node, op="StateRead", attrs=dict(source.node.attrs, version=start),
                           traits=dict(source.node.traits, alias=True))
            calls[key] = replace(source, node=node, inputs=inputs, sources=sources)


def _connect(ctx,local,producers,parameters):
    inputs,sources,demands = dict(local.inputs),{},{}
    mesh = ctx.mesh
    for name,target in local.inputs.items():
        value = target.value
        origin = ctx.graph.producer(value)
        wave = local.wave if origin.phase in ("forward","backward") or origin.traits.get("per_wave") else None
        output = value.port if value.index is None else f"{value.port}[{value.index}]"
        waves = range(mesh.dims["M"]) if wave is None and origin.phase=="backward" and not mesh.config.get("row_block") else (wave,)
        # A saved coefficient may feed a state update, a per-slot loss,
        # and a global term. Select its version by consumer port.
        scope = ctx.invocation.get((local.node.id, name))
        slot = scope == "copy" or local.node.traits.get("state_commit") or (
            local.node.id in ctx.state_path and local.key[0] not in ctx.state_copies)
        state_use = (slot and value in ctx.state_sums) or scope == "sum"
        reduce_rows = value in ctx.reductions and (ctx.partial(value, local.rank, wave)
                                                  or not state_use and ctx.partitioned)
        if reduce_rows and not state_use:
            waves = range(mesh.dims["M"])
        index = ctx.state_copies.get(origin.id.index, origin.id.index) if slot else origin.id.index
        # A node is placed on the same ranks in every wave. Only reductions
        # and gradients consume the entire wave history.
        ranks = producers[index,waves[-1]]
        rank = local.rank
        src = rank if rank in ranks else next((r for r in mesh.groups[rank,"PP"] if r in ranks),None)
        require(src is not None,"no_source",local.key,value)
        group = mesh.groups[src,"TP"]
        source = ranks[src].outputs[output]
        if index != origin.id.index:
            inputs[name] = target = replace(target, shard=replace(target.shard, version=source.shard.version))
        chosen = [ranks[src]]
        kind = None
        inverse = "identity"
        members = group
        if reduce_rows:
            stage, _, _, tp = mesh.coordinates[rank]
            lanes = range(mesh.dims["T"]) if value in ctx.tp_sums else (tp,)
            replicas = (mesh.slot(rank, wave).members if state_use
                        else range(mesh.dims["D"] * mesh.dims["C"]))
            members = tuple(mesh.rank(stage, j, lane) for j in replicas for lane in lanes)
            chosen = [c for w in waves for r,c in producers[index,w].items() if r in members]
            require(len(chosen) == len(members) * len(waves) and all(
                c.outputs[output].indices == target.indices for c in chosen),
                "row_layout", value, "incomplete row reduction group", pending=True)
            kind = "RowSum"
            # Only a complete update sum is shared across waves.
            version = target.shard.version
            if not state_use:
                version = replace(version, positions=())
            inputs[name] = target = replace(target, shard=replace(target.shard, version=version))
        elif local.node.traits.get("aggregate") and name=="gradient":
            param = parameters[local.node.attrs["name"],rank]
            if (local.node.id, name) in ctx.once:
                selected = producers[index,0].get(rank) if 0 in waves else None
                require(selected and selected.outputs[output].indices == param.axes
                        and len(param.expansion) == 1, "row_layout", value,
                        "replicated gradient owner", pending=True)
                sources[name] = ((selected.key, output),)
                continue
            members = param.contributors
            chosen = [c for w in waves for r,c in producers[index,w].items() if r in members]
            require(len(members)==len(set(members)) and members,"gradient_coverage",local.key)
            require(len(chosen)==len(members)*len(waves),"gradient_coverage",local.key)
            for contributor in chosen:
                actual = contributor.outputs[output].indices
                expected = parameters[param.name, contributor.rank].axes
                require(actual == expected, "gradient_coverage", contributor.key, actual, expected)
            if len(members)>1 or chosen[0].rank!=rank:
                kind,inverse = "GradientSum","distribute"
                members = tuple(dict.fromkeys((*members,*param.expansion,*param.replicas,rank)))
        elif target.parameter and local.phase in ("forward","backward"):
            param = parameters[target.parameter,src]
            members = param.expansion
            if len(members)>1:
                chosen = [ranks[r] for r in members]
                kind,inverse = "Expand","ReduceScatter"
        elif source.shard.reduction=="sum" or not covers(source.indices,target.indices):
            chosen = [ranks[r] for r in group]
            kind,inverse = _complete(source,target) if source.shard.reduction=="sum" else ("AllGather","ReduceScatter")
        if name in local.node.traits.get("context", ()):
            cp = mesh.group(src,"CP",wave)
            mode = mesh.config.get("kv_mode")
            shared = mode == "replicate" or mode is None and "kv_source" in mesh.config
            if len(cp.members)>1 or shared:
                origins = tuple(mesh.kv_path(r,chosen[0].layer,local.layer)[0] for r in cp.members)
                chosen = [ranks[r] for r in origins]
                members = origins
                if shared:
                    members = tuple(lane for r in origins for lane in mesh.groups[r, "TP"])
                kind,inverse = "Context","sum_to_source"
        if src!=rank and not kind:
            kind,inverse,members = "P2P","P2P",(src,rank)
        elif src!=rank and rank not in members:
            members = (*members,rank)
        refs = tuple((c.key,output) for c in chosen)
        sources[name] = refs
        if kind:
            demands[name] = Demand(kind,inverse,members,refs,local.key,name,target)
    return replace(local,inputs=inputs,sources=sources,demands=demands)


def _terminal_gradients(graph,mesh,calls):
    demands = []
    for local in calls.values():
        block = local.outputs.get("grad")
        if (not block or local.node.traits.get("projection")!="x" or
                block.shard.reduction!="sum" or graph.uses(block.value)):
            continue
        group = mesh.groups[local.rank,"TP"]
        sources = tuple(((local.node.id.index,local.wave,rank),"grad") for rank in group)
        forward = calls[local.node.forward.index,local.wave,local.rank]
        key,port = next(((k,p) for k,p in forward.sources["x"] if k[-1]==local.rank),
                        forward.sources["x"][0])
        original = calls[key].outputs[port]
        shard = replace(original.shard,version=block.shard.version,rank=block.shard.rank,reduction="complete")
        target = replace(block,shard=shard,shape=original.shape,physical=original.physical)
        kind,inverse = _complete(block,target)
        demands.append(Demand(kind,inverse,group,sources,local.key,"grad",target))
    return tuple(demands)


class _LeafStorage:
    """One physical wave. Endpoints are (local call, primitive index) until emission."""
    def __init__(self, calls, caches):
        self.calls = calls
        self.caches = caches
        self.values = {}
        self.material = {}
        self.auxiliary = {}
        self.aggregates = defaultdict(set)
        self.available = {}
        self.ingress = {}
        self.staged = {}
        self.external_reads = defaultdict(set)
        self.aliases = {}
        self.writers = {}
        self.weights = []
        self.spills = {}
        self.users = defaultdict(set)

    def add(self, start, kind, size, readers):
        if size:
            key, index = start
            self.calls[key].buffers.append((kind, size, index, readers))

    def read(self, source, reader):
        for owner in self.aliases.get(source, (source,)):
            if owner in self.values:
                self.values[owner].add(reader)

    def compute(self, output, price, offset, selected, inputs, group, replay):
        call = self.calls[output]
        def leaf(index):
            return output, offset + selected[index]

        if scales := price.get("scale_layout"):
            consumer = leaf(price["compute_index"])
            source = inputs[price["encoded_input"]]
            self.auxiliary[source, "fp8_packet"].add(consumer)
            self.add((output, offset-3), "workspace", scales[0]["temporary_bytes"], (consumer,))
            self.add((output, offset-2), "workspace", scales[1]["temporary_bytes"], ((output, offset-1),))
        if pack := price.get("pack_weights"):
            readers = self.auxiliary[output, "packed_weights"] = {leaf(price["reads"]["w"])}
            self.add((output, offset-1), "workspace", pack["temporary_bytes"], readers)
            self.users[group, "dense"].add((output, offset-1))
        if source := price.get("packed_from"):
            self.auxiliary[inputs[source], "packed_weights"].add(leaf(price["reads"]["w"]))
        cached = {}
        for kind, size, first, last in price.get("spans", ()):
            if first not in selected:
                continue
            readers = {leaf(last)}
            if kind == "cache":
                cached[first] = readers
            self.add(leaf(first), kind, size, readers)
        if price.get("alias"):
            self.aliases[output] = {owner for src in inputs.values()
                                    for owner in self.aliases.get(src, (src,))}
            return
        if "write_index" not in price:
            return
        # Activation caches live for one wave. Reused weight casts retain
        # their producer across waves, keyed by version, layout and encoding.
        # A sibling port can reuse a cast produced earlier in this same launch.
        for port in sorted(price.get("slots", ()), key=price.get("reads", {}).get):
            slot = price["slots"][port]
            reader = price["reads"][port]
            identity = output[-1], None if slot[0] else output[1], slot
            if reader not in selected or price["audit"]["inputs"][port]["reused"]:
                require(identity in self.caches, "missing_cache_producer", (output, port))
                owner, readers = self.caches[identity]
                if owner != output:
                    call.uses.add(owner)
                if readers is not None:
                    readers.add(leaf(price["compute_index"]))
            else:
                end = min((i for i in price["reads"].values() if i > reader), default=price["compute_index"])
                self.caches[identity] = output, cached.get(end-1)
        start = leaf(price["write_index"])
        self.writers[output] = leaf(price["gradient_index"]) if "gradient_index" in price else start
        kind = "replay" if replay else "activation" if call.phase == "forward" else "adjoint"
        if size := price.get("material_bytes"):
            self.values[output] = set()
            self.material[output] = start, price.get("material_kind", kind), size
            if "material_transfer" not in price:
                self.add(*self.material[output], self.values[output])
        for value, size in price.get("auxiliary", {}).items():
            readers = self.auxiliary[output, value] = set()
            self.add(leaf(price["compute_index"]), kind, size, readers)
        def adapt(start, chain, readers):
            for i, op in enumerate(chain, start):
                last = readers if i+1 == start+len(chain) else ((output,i+1),)
                self.add((output,i), "workspace", op["temporary_bytes"], last)
            return {(output,start)} if chain else readers

        start = offset - sum(map(len, price.get("adapters", {}).values()))
        if "row_read" in price:
            chain = price.get("row_adapter", ())
            readers = adapt(start-len(chain), chain, {leaf(price["row_read"])})
            owner = output[-1], call.node.id, replay and price.get("fresh_rows", False)
            self.aggregates[owner].update(readers)
        for value, indices in price.get("input_reads", {}).items():
            if value.node not in inputs:
                # A shared source Input is staged once on its transmitting
                # rank. Other ranks read the received packet of that value.
                identity = value, output[-1]
                readers = self.external_reads[identity]
                for index in indices:
                    if index in selected:
                        readers.add(leaf(index))
                if size := price.get("staged_inputs", {}).get(value):
                    material = leaf(indices[0]), "input", size
                    self.staged[identity] = material
                    self.add(*material, readers)
                continue
            source = inputs[value.node]
            readers = {leaf(index) for index in indices if index in selected}
            if chain := price.get("adapters", {}).get(value):
                readers = adapt(start, chain, readers)
                start += len(chain)
            if price.get("ingress") == value:
                self.ingress[output] = source, readers
            elif anchor := price.get("aggregate_from", {}).get(value):
                self.aggregates[output[-1], anchor].update(readers)
            elif (source, value) in self.auxiliary:
                self.auxiliary[source, value].update(readers)
            else:
                for reader in readers:
                    self.read(source, reader)
        for name, indices in price.get("weight_reads", {}).items():
            self.users[group, name].update(leaf(i) for i in indices if i in selected)

    def gradient(self, output, source, kind, size, reader):
        if source != output:
            self.calls[output].uses.add(source)
        self.add(self.writers[source], kind, size, (reader,))

    def transfers(self, output, fetched, moves, price, group, written, member, inputs, replay, reduction=None):
        # A transfer can be split across a prefetch, a receive conversion and
        # a compute chain. Each emitted operation still has a unique position.
        position = {id(op): (key, i) for key in (fetched, output, reduction) if key is not None
                    for i, op in enumerate(self.calls[key].kernel["chain"])}
        weights = {spec["index"]: spec for spec in price.get("weights", ())}
        for i, (index, size) in price.get("post_reduce", {}).items():
            op = price["ops"][i]
            if id(op) in position:
                move = moves[index]
                source = move["after"][-1] if move["after"] else move
                self.add(position[id(source)], "gradient_input", size, (position[id(op)],))
        def first(i):
            move = moves[i]
            return position[id(move["before"][0] if move.get("before") else move)]

        def intermediates(chain):
            for op, successor in pairwise(chain):
                kind = "host" if op.get("host") else "workspace"
                self.add(position[id(op)], kind, op["temporary_bytes"], (position[id(successor)],))

        if "row_gradient" in price:
            index, producer, size = price["row_gradient"]
            self.gradient(output, written[producer, member], "row_gradient", size, first(index))
        route = price.get("route")
        for index, move in enumerate(moves):
            rank = output[-1]
            node = self.calls[output].node.id
            if move.get("prefix_bytes") and replay:
                self.aggregates[rank, ("prefix", node)].add((output, -1))
            if id(move) not in position:
                continue
            transfer = position[id(move)]
            if size := move.get("exchange_scratch"):
                if move["timing"] == "before":
                    self.add(transfer, "workspace", size, ((output, -1),))
                else:
                    self.add(transfer, "workspace", size, (transfer,))
            if move.get("route_buffer"):
                # Route IDs survive through the local mapping operation.
                self.add(transfer, "workspace", move["bytes"], ((output, -1),))
            encode = move.get("before", ())
            decode = move.get("after", ())
            ready = position[id(decode[-1])] if decode else transfer
            traces = price.get("packets", {}).get(index, {})
            if size := move.get("prefix_bytes"):
                owner = rank, ("prefix", node)
                self.available[owner] = output
                self.add(ready, "cache", size, self.aggregates[owner])
                continue
            if pair := move.get("paired_source"):
                source, consumer = pair
                owner = rank, ("packet", node)
                self.available[owner] = output
                readers = self.aggregates[owner]
                readers.add(ready)
                self.add(transfer, "cache", move["bytes"], readers)
                self.add(first(index), "encode", move["bytes"]//move["group_size"], (transfer,))
                producer = written[source, member]
                self.calls[output].uses.add(producer)
                self.read(producer, first(index))
                self.read(inputs[price["collect"][1].node], position[id(encode[1])])
                for receiver, start, size in (
                    (consumer, position[id(decode[0])], move["decoded_bytes"]),
                    (node, ready, traces["receive"]["result"]["bytes"]),
                ):
                    token = rank, (receiver, False)
                    self.available[token] = output
                    self.add(start, "gathered", size, self.aggregates[token])
                continue
            if source := move.get("packet_from"):
                self.aggregates[rank, ("packet", source)].add(transfer)
                owner = rank, (node, True)
                self.available[owner] = output
                self.add(ready, "gathered", traces["receive"]["result"]["bytes"], self.aggregates[owner])
                continue
            if index in price.get("handoffs", {}):
                size = traces["receive"]["result"]["bytes"]
                if "row_tags" in price and price["row_tags"][0] == index:
                    size += price["row_tags"][1]
                self.add(ready, "workspace", size, (first(price["handoffs"][index]),))
            if lookup := price.get("row_packets", {}).get(index):
                owner = output[-1], lookup, replay
                self.available[owner] = output
                self.add(ready, "rows", traces["receive"]["result"]["bytes"], self.aggregates[owner])
            if route and route[1] == index and output in self.ingress:
                source, readers = self.ingress[output]
                self.read(source, first(route[0]))
                self.add(ready, "decoded", traces["receive"]["result"]["bytes"], readers)
            if "collect" in price and index == price["collect"][0]:
                _, value, _ = price["collect"]
                require(value.node in inputs, "missing_collect_source", value, pending=True)
                self.read(inputs[value.node], first(index))
                owner = output[-1], (self.calls[output].node.id, bool(replay))
                self.available[owner] = output
                self.add(ready, "gathered", traces["receive"]["result"]["bytes"], self.aggregates[owner])
            if index == price.get("material_transfer"):
                local, kind, size = self.material[output]
                self.add(local, "workspace", price["send_bytes"], (first(route[0] if route else index),))
                self.material[output] = ready, kind, size
                self.add(*self.material[output], self.values[output])
            # Fused conversion intermediates are register-local. The encoded
            # packet itself must exist until the link and receive codec drain.
            if encode:
                intermediates(encode)
                kind = "host" if encode[-1].get("host") else "encode"
                size = move.get("send_buffer_bytes") or traces["send"]["result"]["bytes"]
                self.add(position[id(encode[-1])], kind, size, (transfer,))
            if decode and not weights.get(index, {}).get("cached"):
                kind = "prefetch" if transfer[0] == fetched else "wire"
                readers = [position[id(decode[0])]]
                if source := move.get("source_packets"):
                    self.read(inputs[source.node], first(index))
                    readers = self.auxiliary[output, "fp8_packet"] = set(readers)
                if weights.get(index, {}).get("spill"):
                    save = self.spills[output[-1], self.calls[output].layer, index]
                    readers.append((save, 0))
                self.add(transfer, "host" if decode[0].get("host") else kind,
                         move.get("receive_buffer_bytes") or traces["receive"]["source_bytes"], readers)
            intermediates(decode)
            if index in weights:
                weight = weights[index]
                kind = "prefetch" if ready[0] == fetched else "expanded"
                charged = weight.get("retained") or weight.get("cached") and not decode
                size = 0 if charged else weight["size"]
                self.weights.append(((group, weight["group"]), output, ready, kind, size))
            for producer, size in price.get("buckets", {}).get(index, ()):
                reader = first(index)
                self.gradient(reader[0], written[producer, member], "gradient_bucket", size, reader)
        if None in weights:
            weight = weights[None]
            if gather := price.get("gather"):
                for i, op in enumerate(gather[:-1]):
                    self.add(position[id(op)], "workspace", op["temporary_bytes"],
                             (position[id(gather[i+1])],))
                self.weights.append(((group, weight["group"]), output, position[id(gather[-1])],
                                     "expanded", weight["size"]))

    def parts(self, sources, rank):
        owners = {owner for src in sources for owner in self.aliases.get(src, (src,))}
        parts = []
        for owner in sorted(owners):
            readers = {leaf for leaf in self.values.get(owner, ()) if leaf[0][-1] == rank}
            if readers:
                parts.append((owner, readers))
        return parts

    def pipeline(self, src, dst, parts, packet):
        # Transport distinct slices in one message. Views on the receiving
        # rank share its packet, never the remote sender's allocation.
        inputs, consumers = [], set()
        encode, decode = packet.get("before", ()), packet.get("after", ())
        for i, (owner, readers) in enumerate(parts):
            self.values[owner].difference_update(readers)
            if encode:
                self.values[owner].add((src, i * len(encode)))
            else:
                inputs.append(self.material[owner])
            if decode:
                offset = i * len(decode)
                consumers.add((dst, offset))
                size = packet["audit"]["inputs"]["receive"]["result"]["bytes"]
                self.add((dst, offset + len(decode)-1), "decoded", size, readers)
            else:
                consumers.update(readers)
            for key, chain in ((src, encode), (dst, decode)):
                for n, op in enumerate(chain[:-1], i * len(chain)):
                    self.add((key,n), "workspace", op["temporary_bytes"], ((key,n+1),))
        self.calls[dst].packets[src] = tuple(inputs), tuple(sorted(consumers)), len(encode)-1

    def finish(self):
        def depend(ready, users):
            for reader, _ in users:
                if reader != ready:
                    self.calls[reader].uses.add(ready)

        for identity, users in self.aggregates.items():
            require(identity in self.available, "missing_collect", identity, pending=True)
            depend(self.available[identity], users)
        for identity, ((ready, _), _, _) in self.staged.items():
            depend(ready, self.external_reads[identity])
        for group, ready, start, kind, size in self.weights:
            self.add(start, kind, size, self.users[group])
            depend(ready, self.users[group])



def _input_copies(variant, positions, wave, copies, mesh, template, add, storage):
    """Blocking batch intake. Keep the copied tensor through all direct readers."""
    ready = defaultdict(list)
    readers = {}
    for source, (name, volumes) in variant.get("host_inputs", {}).items():
        uses = {}
        for node, price in variant["precision"].items():
            if source in price.get("input_reads", {}) and positions[node]["phase"] == "forward":
                uses.setdefault(positions[node]["pp"], node)
        require(uses, "host_input_consumer", name)
        for stage, owner in uses.items():
            for member in range(copies):
                rank = mesh.rank(stage, member, 0)
                sizes = volumes[wave][member::copies] if template else (volumes[wave][member],)
                amount = max(sizes)
                if not amount:
                    continue
                op = dict(name="input."+name, domain="host", collective="p2p", bytes=amount,
                          direction="H2D", group_size=2, stride=1)
                if template:
                    op.update(replica_work=tuple((0, size, 0) for size in sizes), replica_workspace=sizes)
                copy = add(owner, rank, ready[rank], (op,))
                ready[rank] = [copy]
                consumers = readers[rank, source] = set()
                storage.add((copy, 0), "workspace", amount, consumers)
    return ready, readers


def _replica_costs(lanes, compute_index):
    """Share the launch graph, retaining exact work and scratch on each replica."""
    first = lanes[0]
    ops = list(first["ops"])
    mask = compute_index - 1
    scratch = tuple(lane["spans"][-1][1] for lane in lanes)
    for index in range(mask, len(ops)):
        records = (lane["ops"][index] for lane in lanes)
        sizes = tuple((op["flops"], op["bytes"], op.get("vector_flops", 0)) for op in records)
        ops[index] = dict(ops[index], replica_work=sizes)
        if "l2_bytes" in ops[index]:
            ops[index]["replica_l2"] = tuple(lane["ops"][index]["l2_bytes"] for lane in lanes)
        if "loop_grids" in ops[index]:
            # Equal score volumes need not have equal row lengths, tail
            # CTAs or dependencies. An empty grid is also a valid override.
            grids = tuple(lane["ops"][index]["loop_grids"] for lane in lanes)
            if any(grid != grids[0] for grid in grids[1:]):
                ops[index]["replica_loop_grids"] = grids
    spans = list(first["spans"])
    kind, _, start, end = spans[-1]
    spans[-1] = kind, max(scratch), start, end
    ops[mask]["replica_workspace"] = scratch
    return dict(ops=ops, spans=spans)


def _route_gradient_chain(transfers, dims):
    """Materialize selected probability gradients on a separate communication stream."""
    ids, scatter = transfers
    entries, active = dims["entries"], dims["active"]
    # Read all IDs, one local gradient per active assignment (balanced
    # placement), then write every slot including zeros for nonowners.
    pack = dict(name="expert.route_pack", shape=(entries,), dtype="fp32",
                bytes=2*entries + 4*active + 4*entries, flops=0)
    # Scatter selected FP32 probabilities into a zero-initialized dense result.
    expand = dict(name="expert.route_expand", shape=(dims["dense"],), dtype="fp32",
                  bytes=4*dims["dense"] + (2+4+4)*active, flops=0)
    buffers = [(0, ids["bytes"], 1), (1, scatter["bytes"], 2), (2, 4*dims["slots"], 3),
               (3, 4*dims["dense"], 3)]
    return (ids, pack, scatter, expand), buffers


def _regions(ctx, positions):
    """Normalize grouped input to logical leaves, retaining data and storage dependencies."""
    graph, mesh = ctx.graph, ctx.mesh
    meta, training = graph.metadata, mesh.config["training"]
    copies = mesh.dims["D"] * mesh.dims["C"]
    template = training.get("expand_replicas") and len(mesh.physical) < training["world_size"]
    shapes = [meta, *(g.metadata for g in meta.get("variants", ()))]
    sources, inputs, needed = {}, {}, set()
    caches = {}
    groups = {phase: [] for phase in ("setup", "forward", "backward", "sync", "barrier", "optimizer")}
    for node in graph.calls:
        if node.id in positions:
            spec = positions[node.id]
            groups[spec["phase"]].append(node.id)
            if spec.get("replay") and (node.replay.suppress or node.traits.get("writes") or "rng" in node.replay.restore):
                needed.add(node.id)
        else:
            require(node.traits.get("control") or node.phase == "source" or node.id in meta.get("inactive", ()),
                    "missing_placement", node.id)
        refs = {p for _, v in node.inputs.items() if hasattr(v, "value_id") for p in sources[v.value_id.node]}
        if node.traits.get("wait_forward") and node.forward:
            refs.add(node.forward)
        if packed := meta["precision"].get(node.id, {}).get("packed_from"):
            refs.add(packed)
        if correction := meta["precision"].get(node.id, {}).get("correction_from"):
            refs.add(correction)
        inputs[node.id] = refs
        if fused := meta["precision"].get(node.id, {}).get("fused_into"):
            inputs[fused].update(refs)
        sources[node.id] = {node.id} if node.id in positions else refs
    # Assemble dense owner updates before independent expert packets, even
    # if the model registers an expert parameter first.
    if any(meta["precision"].get(k, {}).get("packet_after") for k in groups["optimizer"]):
        groups["optimizer"].sort(key=lambda k: meta["precision"].get(k, {}).get("audit", {}).get("name") != "dense.muon")
    # A tiled expert return waits for its shared operand. Place the physical
    # call after that projection even if the logical sum lists it second.
    if meta.get("return_mailboxes"):
        after = defaultdict(list)
        ordinary = []
        for key in groups["forward"]:
            if shared := meta["precision"][key].get("shared_input"):
                after[shared].append(key)
                inputs[key].add(shared)
            else:
                ordinary.append(key)
        groups["forward"] = [item for key in ordinary for item in (key, *after.get(key, ()))]
    # A checkpoint rebuild only reaches tensors consumed in its own region's backward.
    for key in reversed(groups["forward"] + groups["backward"]):
        spec = positions[key]
        if spec["phase"] == "backward" or key in needed:
            if (spec["phase"] == "forward" and
                    all(shape["precision"].get(key, {}).get("host_checkpoint") for shape in shapes)):
                continue
            for p in inputs[key]:
                if positions[p].get("replay") and positions[p]["layer"] == spec["layer"]:
                    needed.add(meta["precision"][p].get("fused_into", p))
    calls, terminal, gradients = {}, defaultdict(list), defaultdict(list)
    setup, previous, reduced = defaultdict(list), {}, defaultdict(list)
    halo_completion = {}
    parallel_results = {}
    reduction_tail = {}

    def exchange_halos():
        from .patterns import window_exchange
        batch = training["micro_batch_size"]
        cp = variant["cp"]
        rows = variant["tokens"] // batch
        ends = tuple(accumulate(variant["documents"], initial=0))
        require(rows and rows*cp == ends[-1] and not copies % cp, "collective_mismatch", "cp", ends[-1])
        owners = [i//rows for i in range(ends[-1])]
        pairs = window_exchange(zip(ends, ends[1:]), owners, variant["halo"]+1, 1).inverse
        for (node,purpose,move), endpoints in halos.items():
            before = move["timing"] == "before"
            require(move["group_size"] == 2 and move["cp_size"] == cp and len(endpoints) == copies,
                    "collective_mismatch", node)
            require(pairs and variant["halo"]>0, "halo", node, move)
            row_bytes, tail = divmod(move["bytes"], variant["halo"])
            require(not tail, "halo", node, move)
            anchors = {}
            for start in range(0,copies,cp):
                for (left,right), positions in pairs.items():
                    source = endpoints[start+(left if before else right)]
                    target = endpoints[start+(right if before else left)]
                    # A forward packet reads the local operands. In reverse, the
                    # adjoint must be computed before it travels back to the owner.
                    if before:
                        if source not in anchors:
                            anchors[source] = add(node,source[-1],calls[source].uses,purpose=purpose)
                            calls[source].uses.add(anchors[source])
                        source = anchors[source]
                    else:
                        if target not in halo_completion:
                            halo_completion[target] = add(node,target[-1],(target,),purpose=purpose)
                        target = halo_completion[target]
                    packet = dict(move, bytes=row_bytes*len(positions))
                    calls[target].transfers.append((source,packet))

    def participants(rank, move):
        size, stride = move["group_size"], move["stride"]
        protocol = move["collective"]
        if protocol == "p2p" and move["domain"] == "cp":
            # Compact CP uses the busiest endpoint of a symmetric replica.
            size = move["cp_size"]
        else:
            require(protocol in ("all_reduce", "reduce_scatter", "all_gather", "all_to_all"),
                    "missing_implementation", move["name"], protocol, pending=True)
        width = meta["replicas"]
        if move["domain"] == "global":
            require(size == training["world_size"] and stride == 1, "collective_mismatch", move["name"])
            return tuple(range(size)) if template else mesh.physical
        require(type(size) is int and type(stride) is int and min(size,stride)>0 and not width % (size*stride),
                "collective_mismatch", move["name"], (size,stride), width)
        if template:
            first = rank - rank // stride % size * stride
            return tuple(first + i*stride for i in range(size))
        if copies == 1:
            return (rank,)
        pp, dp, cp, _ = mesh.coordinates[rank]
        member = dp * mesh.dims["C"] + cp
        first = member - member // stride % size * stride
        return tuple(mesh.rank(pp, first + i*stride, 0) for i in range(size))

    def add(node, rank, values, ops=(), purpose="original", **traits):
        key = len(graph.calls)+len(calls),wave,rank
        logical = graph.calls[node.index] if node else graph.calls[-1]
        region = dict(layer=0,phase="update",vpp=0) if traits.get("publish") else positions[node]
        stage = mesh.coordinates[rank][0],region["vpp"]
        rule = dict(id=logical.op,version=logical.version,chain=ops,traits=traits,purpose=purpose,shape=shape)
        teams = {i:participants(rank, op) for i,op in enumerate(ops)
                 if "collective" in op and op["domain"] != "host"}
        if teams:
            rule["participants"] = teams
        # A fused result is a versioned completion token. Its buffers own the tensor storage.
        version = ValueVersion(ValueId(NodeId(key[0]),"done"),(wave,),0,0,ctx.route,ctx.random,"effect")
        token = Block(ShardId(version,(),"replicated",rank,(rank,),"complete"),(),())
        calls[key] = SimpleNamespace(node=logical,outputs={"done":token},layer=region["layer"],
                                     stage=stage,phase=region["phase"],
                                     uses=set(values),kernel=rule,covered=[],buffers=[],transfers=[],packets={})
        terminal[rank].append(key)
        return key

    for wave, shape in enumerate(meta["waves"]):
        variant = shapes[shape]
        halos = defaultdict(dict)
        written, restored = {}, {}
        serial = variant.get("ordered_sublayers")
        packet_slots = variant.get("expert_prefetch_slots", 0)
        packet_owners = defaultdict(list)
        packet_saves = {}
        checkpoint_saves = {}
        route_buffers = {}
        gate_gradients = {}
        route_results = {}
        features = {}
        pending_selections = []
        checkpoint_queues = defaultdict(list)
        last_compute = {}
        backward_gate = {}
        readers, remote, norms, complete = defaultdict(list), [], {}, {}
        crossings = defaultdict(set)
        storage = _LeafStorage(calls, caches)
        intake, input_readers = _input_copies(variant, positions, wave, copies, mesh, template, add, storage)
        dense = DensePrefetch(add, storage) if variant.get("fsdp_copy_buffers") else None
        packets = None
        if variant.get("expert_packet_layout"):
            packets = ExpertPrefetch(variant, add, storage)
            for stage in packets.banks:
                for member in range(copies):
                    rank = mesh.rank(stage, member, 0)
                    intake[rank] = [packets.prepare(stage, rank, intake[rank])]
        # Per-update setup, repeated waves and final reductions have distinct multiplicities.
        for phase in groups:
            if (phase == "setup" and wave) or (phase in ("sync", "barrier", "optimizer") and wave+1 < len(meta["waves"])):
                continue
            images = variant.get("vision_batches") if phase == "forward" else None
            for key, sizes in launch_order(groups[phase], images):
                spec = positions[key]
                layer = spec["layer"]
                common = variant["precision"].get(key, {})
                if sizes:
                    common = image_price(common, graph.calls[key.index], variant, sizes)
                if phase == "barrier":
                    moves = variant["transfers"].get(key, ())
                    norms = {r:add(key,r,reduced[r],(common["ops"][mesh.coordinates[r][0]],)) for r in mesh.physical}
                    if moves:
                        norms = {r:add(key,r,norms.values(),moves) for r in norms}
                    continue
                for member in range(copies):
                    rank = mesh.rank(spec["pp"],member,0)
                    ident = key, member
                    costs = common
                    if fused := costs.get("fused_into"):
                        source = fused, member
                        written[ident] = written[source]
                        calls[written[source]].covered.append(key)
                        restored[ident] = restored.get(source, written[source])
                        if spec.get("before_unshard"):
                            backward_gate[rank] = written[source]
                        continue
                    for replay in range(1 + (key in needed)):
                        price = costs.get("recompute", costs) if replay else costs
                        if lanes := price.get("context_prices"):
                            cp = variant["cp"]
                            require(len(lanes) in (cp, meta["replicas"]), "context_shards", key)
                            slot = member % len(lanes)
                            price = dict(price, **lanes[slot])
                            if template and len(lanes) > copies:
                                members = tuple(lanes) * (meta["replicas"] // len(lanes))
                                price.update(_replica_costs(members[member::copies], price["compute_index"]))
                        moves = variant["transfers"].get(key, ())
                        if price.get("member_prices"):
                            price = member_costs(price, member, copies, template)
                        if key in variant.get("row_exchanges", ()):
                            moves = tuple(member_exchange(op, member, copies, template) for op in moves)
                        if "replace_transfer" in price:
                            index = price["collect"][0]
                            moves = list(moves)
                            moves[index] = dict(moves[index], **price["replace_transfer"])
                        parents = set(setup[rank, layer])
                        if phase == "forward" and rank in intake:
                            parents.update(intake[rank])
                        if sizes:
                            buffers = images["bytes"][member::copies] if template else (images["bytes"][member],)
                            if rank not in features:
                                clear = dict(name="vision.zero", dtype="bf16", bytes=max(buffers), flops=0)
                                if template:
                                    clear.update(replica_work=tuple((0, n, 0) for n in buffers),
                                                 replica_workspace=buffers)
                                features[rank] = add(key, rank, parents, (clear,))
                            parents.add(features[rank])
                            if key == images["markers"] and moves:
                                move, = moves
                                moves = (dict(move, bytes=max(buffers)),)
                                if template:
                                    moves[0]["replica_work"] = tuple((0, n, 0) for n in buffers)
                        sources = {}
                        restore = price.get("checkpoint_restore")
                        if restore:
                            parents.add(checkpoint_saves[ident])
                            moves = ()
                        for p in (() if restore else inputs[key]):
                            slot = p, member
                            if slot not in written:
                                continue
                            left = positions[p]["layer"]
                            recover = left == layer and (replay or phase == "backward")
                            source = restored.get(slot, written[slot]) if recover else written[slot]
                            parents.add(source)
                            sources[p] = source
                            if (not replay and phase in ("forward", "backward") and source[-1] != rank
                                    and calls[source].phase == phase and abs(left-layer) == 1):
                                crossings[phase, member, left, layer].add((source, ident))
                        if replay:
                            parents.add(written[ident])
                        if phase == "sync":
                            if not training.get("overlap_grad_reduce") and rank not in complete:
                                complete[rank] = (add(key, rank, reduced[rank]),)
                            parents.update(complete.get(rank, gradients[rank, layer]))
                        if phase == "optimizer":
                            parents.update(norms.values())
                            if prior := price.get("packet_after"):
                                parents.add(written[prior, member])
                            if price.get("packet_window"):
                                from .expert_update import pipeline_update
                                require(not moves, "unexpected_expert_packet_transfer", key)
                                def emit(after, chain, **traits):
                                    return add(key, rank, after, chain, **traits)
                                output = pipeline_update(price, parents, emit, storage.add)
                                written[ident] = output
                                calls[output].covered.append(key)
                                readers[rank, layer, phase].append(output)
                                continue
                        selected = {}
                        ops, reductions = [], {}
                        for i, op in enumerate(price.get("ops", ())):
                            if not wave and op.get("after_first_wave") or wave and op.get("once_per_step"):
                                continue
                            if post := price.get("post_reduce", {}).get(i):
                                reductions[post[0]] = op
                                continue
                            selected[i] = len(ops)
                            ops.append(op)
                        if reductions or any(op.get("after_first_wave") for op in ops):
                            parents.add(previous[ident])
                        issued = set()
                        if not replay and costs.get("weights") and training.get(phase + "_prefetch"):
                            entry = rank, layer, phase
                            gate = intake.get(rank, ()) if phase == "forward" else (
                                (backward_gate[rank],) if rank in backward_gate else ())
                            for weight in costs["weights"]:
                                index = weight["index"]
                                if packets and weight["group"] == "expert":
                                    packets.issue(key, entry, None if index is None else moves[index], weight)
                                elif dense and weight.get("module"):
                                    dense.issue(key, entry, gate, parents, moves[index], weight)
                                else:
                                    continue
                                issued.add(index)
                            if issued:
                                costs = dict(costs, weights=[w for w in costs["weights"] if w["index"] not in issued])
                                if None in issued:
                                    costs.pop("gather", None)
                                price = dict(price, weights=costs["weights"], gather=costs.get("gather", ()))
                        # A backward entry may consume its own checkpoint replay.
                        # Weight materialization must precede that replay, independently
                        # of the gradient kernel that originally carried the fetch.
                        separate = phase == "backward" and costs.get("weights") and (
                            serial or any(calls[p].kernel["purpose"] == "replay" for p in parents))
                        fetch, before, after, neighbors = [], [], [], []
                        parallel = []
                        reduction = None
                        weights = {w["index"] for w in costs.get("weights", ())} if separate else set()
                        unpack = []
                        for i, move in enumerate(moves):
                            if i in issued or move.get("replay_only") and not replay:
                                continue
                            if move["domain"] == "pp" or replay and (
                                    not move.get("replay", True) or
                                    (move["domain"] in ("dp", "edp", "host") and not move.get("repeat_lookup"))):
                                continue
                            if move.get("fused_permute"):
                                # One cooperative grid owns both local reads
                                # and peer traffic. Preserve its tensor uses.
                                ops[selected[price["compute_index"]]] = move
                                continue
                            if copies > 1 and move["domain"] == "cp" and move["collective"] == "p2p":
                                neighbors.append(move)
                                continue
                            if move.get("timing") == "parallel":
                                parallel.append(move)
                                continue
                            if i == price.get("async_reduction"):
                                # Take dependencies from the bucket's actual dW writers in
                                # transfers(), not from the end of the containing layer.
                                chain = [*move["before"], move, *move["after"]]
                                if i in reductions:
                                    chain.append(reductions[i])
                                prior = (reduction_tail[rank],) if rank in reduction_tail else ()
                                reduction = add(key, rank, prior, chain, gradient_stream=True)
                                reduction_tail[rank] = reduction
                                gradients[rank, layer].append(reduction)
                                reduced[rank].append(reduction)
                                continue
                            dest = before if move.get("timing") == "before" else after
                            if move.get("prefetch") and training.get(phase + "_prefetch"):
                                dest = fetch
                            if i in weights:
                                target = fetch if dest is fetch else unpack
                                target.extend((*move.get("before", ()), move))
                                unpack.extend(move.get("after", ()))
                                continue
                            dest.extend((*move.get("before", ()), move))
                            (before if dest is fetch else dest).extend(move.get("after", ()))
                            if i in reductions:
                                dest.append(reductions[i])
                        fetched = None
                        lease = packet_slots and any(w["group"] == "expert" for w in price.get("weights", ()))
                        owners = packet_owners[rank]
                        if fetch:
                            # Submit into a rolling packet buffer only after the
                            # previous decode using that slot has released it.
                            available = (owners[-packet_slots],) if lease and len(owners) >= packet_slots else ()
                            dependencies = list(available)
                            if phase == "forward" and rank in intake:
                                dependencies.extend(intake[rank])
                            if phase == "backward" and rank in backward_gate:
                                dependencies.append(backward_gate[rank])
                            if any(op.get("restore") for op in fetch):
                                dependencies.append(packet_saves[rank, layer])
                            parents.add(fetched := add(key, rank, dependencies, fetch))
                        # The packet stream has its own save/restore chain.
                        # Only inline restores consume the legacy save token.
                        elif not replay and any(i not in issued and move.get("restore")
                                                for i, move in enumerate(moves)):
                            parents.add(packet_saves[rank, layer])
                        before.extend(price.get("row_adapter", ()))
                        for steps in price.get("adapters", {}).values():
                            before.extend(steps)
                        gather = price.get("gather", ())
                        group = rank, layer, "backward" if replay else phase
                        if spec.get("before_unshard"):
                            group = rank, layer, "forward"
                        if separate:
                            prior = [p for p in parents if calls[p].kernel["purpose"] != "replay"]
                            owner = add(key, rank, prior, [*unpack, *gather])
                            parents.add(owner)
                            storage.transfers(owner, fetched, moves, costs, group, written, member, sources, replay)
                            gather = ()
                        if scales := price.get("scale_layout"):
                            gather = (*gather, *scales)
                        if pack := price.get("pack_weights"):
                            gather = (*gather, pack)
                        chain = [*before, *gather, *ops, *after]
                        # Independent calls on the same framework stream (for
                        # example a projection and a collapse) respect program
                        # order. Fetches and reductions retain their own queues.
                        stream = rank, layer, "replay" if replay else phase
                        if (serial or sizes) and phase in ("forward", "backward"):
                            if prior := last_compute.get(stream):
                                parents.add(prior)
                            elif phase == "backward" and (rebuilt := last_compute.get((rank, layer, "replay"))):
                                parents.add(rebuilt)
                        # The logical router can depend directly on the gate
                        # gradient even when hidden-state consumers are unordered.
                        parents.update(route_results[src] for src in sources.values() if src in route_results)
                        output = add(key, rank, parents, chain, "replay" if replay else "original")
                        if graph.calls[key.index].op == "GateGrad":
                            gate_gradients[rank, layer] = key
                        if parallel:
                            side, buffers = _route_gradient_chain(parallel, price["route_gradient"])
                            side_parents = parents.copy()
                            gate_key = gate_gradients.get((rank, layer))
                            if gate_key is not None:
                                gate = written[gate_key, member]
                                side_parents.add(gate)
                            branch = add(key, rank, side_parents, side)
                            if gate_key is not None:
                                route_results[gate] = branch
                                storage.read(gate, (branch, 1))
                            for start, size, end in buffers:
                                storage.add((branch, start), "workspace", size, ((branch, end),))
                            parallel_results[output] = branch
                        last_compute[stream] = output
                        if spec.get("before_unshard"):
                            # Even an asynchronous prefetch needs the module hook
                            # to have fired. No backward gather may pass this gate.
                            backward_gate[rank] = output
                        if restore:
                            checkpoint_queues[rank].append((checkpoint_saves[ident], output))
                        if lease:
                            owners.append(owner if separate else output)
                        for weight in price.get("weights", ()):
                            if size := weight.get("spill"):
                                transfer = dict(name="expert.weights.save", domain="host", collective="p2p",
                                                bytes=size, direction="D2H", group_size=2, stride=1)
                                saved = add(key, rank, (fetched or output,), (transfer,))
                                packet_saves[rank, layer] = saved
                                storage.spills[rank, layer, weight["index"]] = saved
                                if lease:
                                    # Both decode and DMA must drain before
                                    # the same rolling slot can be overwritten.
                                    owners[-1] = add(key, rank, (owners[-1], saved))
                        for move in neighbors:
                            halos[key,calls[output].kernel["purpose"],move][member] = output
                        offset = len(before) + len(gather)
                        storage.compute(output, price, offset, selected, sources, group, replay)
                        if sizes:
                            if key == images["markers"]:
                                storage.add((features[rank], 0), "workspace", max(buffers), ((output, -1),))
                            elif key == images["align"][-1]:
                                storage.read(output, (output, len(chain)-1))
                        if not replay and "pipeline" in variant and (route := price.get("saved_route")):
                            size, last = route
                            route_users = set()
                            storage.add((output, 0), "route", size, route_users)
                            route_buffers[last, member] = route_users
                        if not replay and ident in route_buffers:
                            route_buffers.pop(ident).add((output, -1))
                        if input_readers:
                            for source, reads in price.get("input_reads", {}).items():
                                if (rank, source) in input_readers:
                                    input_readers[rank, source].update(
                                        (output, offset + selected[i]) for i in reads if i in selected)
                        if "selection_from" in price:
                            pending_selections.append(((price["selection_from"], member), output,
                                                       offset, price["material_bytes"]))
                        if key in needed and (size := price.get("host_checkpoint")):
                            save = dict(name=spec["role"]+".save", domain="host", collective="p2p", eager=True,
                                        bytes=size, direction="D2H", group_size=2, stride=1)
                            checkpoint_saves[ident] = add(key, rank, (output,), (save,))
                            storage.read(output, (checkpoint_saves[ident], 0))
                        if not replay:
                            written[ident] = output
                            for index, (producer, size) in price.get("accumulates", {}).items():
                                if index in selected:
                                    reader = output, offset + selected[index]
                                    storage.gradient(output, written[producer, member], "gradient_input", size, reader)
                        if moves or price.get("gather"):
                            transfer_cost = price if "replace_transfer" in price else costs
                            if separate:
                                transfer_cost = dict(transfer_cost, weights=(), gather=())
                            storage.transfers(output, None if separate else fetched, moves, transfer_cost,
                                              group, written, member, sources, replay, reduction)
                        if replay:
                            restored[ident] = output
                            continue
                        calls[output].covered.append(key)
                        readers[rank, layer, phase].append(output)
                        if phase == "setup":
                            setup[rank,layer].append(output)
                        if phase in ("sync","backward"):
                            gradients[rank,layer].append(output)
                            reduced[rank].append(output)
                            previous[ident] = output
                        payloads = costs.get("payloads", {})
                        remote.extend((output, m, member, payloads.get(i, ()))
                                      for i,m in enumerate(moves) if m["domain"] == "pp")
        # Scores are visited before the selector that checkpoints them.
        # Resolve the forward-to-replay edge after both calls have IDs.
        for identity, output, offset, size in pending_selections:
            source = written[identity]
            calls[output].uses.add(source)
            storage.add(storage.writers[source], "activation", size, ((output, offset),))
        # A dedicated offload stream drains all forward saves in order,
        # then services the restore requests in reverse layer order.
        for queue in checkpoint_queues.values():
            saves, loads = zip(*queue)
            sequence = (*saves, *reversed(loads))
            for earlier, later in zip(sequence, sequence[1:]):
                calls[later].uses.add(earlier)
        if checkpoints := variant.get("stream_checkpoints"):
            from .stream_checkpoint import recover_streams
            recover_streams(graph, groups, positions, checkpoints, copies, storage,
                            written, readers, gradients, add)
        require(not route_buffers, "unreleased_embedding_routes", wave)
        if packets:
            packets.finish()
        storage.finish()
        for (rank,layer,phase),items in readers.items():
            if phase != "forward":
                continue
            scratch = calls[items[0]].buffers
            if "pipeline" not in variant:
                uses = tuple((key,-1) for key in readers.get((rank,layer,"backward"),()))
                scratch.append(("activation",variant["storage"][layer]["activation_bytes"],0,uses))
            if not wave:
                for bank in ("return_mailboxes", "ep_staging"):
                    capacity = max((size for v in shapes for first, size in v.get(bank, {}).values()
                                    if layer == first), default=0)
                    if capacity:
                        scratch.append(("workspace", capacity, 0, None))
                for category in ("parameter","gradient","optimizer","retained_weight","host"):
                    size = max(v["storage"][layer].get(category+"_bytes",0) for v in shapes)
                    if size:
                        scratch.append((category,size,0,None))
        for src, packet, member, values in remote:
            target = mesh.rank(packet["target_pp_rank"],member,0), packet["target_layer"], calls[src].phase
            if not training["overlap_p2p_comm"]:
                packet = dict(packet, slots=1)
            require(values, "missing_payload", (src, target), pending=True)
            dst = add(calls[readers[target][0]].node.id, target[0], ())
            staged = storage.staged.get((values[0], src[-1]))
            if staged:
                src = staged[0][0]
                consumers = storage.external_reads[values[0], target[0]]
                calls[dst].packets[src] = (staged,), tuple(sorted(consumers)), -1
            else:
                for value in values:
                    require((value.node, member) in written and
                            graph.calls[value.node.index].outputs.entries[0][1].value_id == value,
                            "missing_payload", value, pending=True)
                parts = storage.parts((written[value.node,member] for value in values), target[0])
                owners = [owner for owner,_ in parts]
                require(owners and all(owner[-1] == src[-1] for owner in owners),
                        "missing_payload_source", values, pending=True)
                src = owners[0] if len(owners) == 1 else add(calls[src].node.id,src[-1],owners)
                consumers = set().union(*(uses for _, uses in parts))
                packet = dict(packet, bytes=sum(storage.material[owner][2] for owner in owners))
                storage.pipeline(src, dst, parts, packet)
            for reader, index in consumers:
                calls[reader].uses.add(dst)
            calls[dst].transfers.append((src,packet))
        for (phase, member, left, right), edges in crossings.items():
            packet = variant["pipeline"][phase]
            deps = sorted({src for src, _ in edges})
            targets = sorted({written[ident] for _, ident in edges})
            src, dst = deps[0], targets[0]
            parts = storage.parts(deps, dst[-1])
            slices = max(1, len(parts))
            if packet["before"] or len(deps)>1:
                src = add(calls[src].node.id,src[-1],deps,packet["before"] * slices)
            p, v = calls[src].stage
            if packet["after"] or len(targets)>1:
                dst = add(calls[dst].node.id,dst[-1],(),packet["after"] * slices)
                for t in targets:
                    calls[t].uses.add(dst)
            storage.pipeline(src, dst, parts, packet)
            wire = dict(name="pipeline", domain="pp", collective="p2p", group_size=2,
                        ordinal=max(s[0] for s,_ in edges), bytes=packet["wire_bytes"] * slices, stride=meta["replicas"])
            distance = training["pp"] * (training["vpp"] - v) - p - 1
            boundary = wave if phase == "forward" else len(meta["waves"]) - wave - 1
            if not training["overlap_p2p_comm"] or (boundary < distance and not training["overlap_p2p_comm_warmup_flush"]):
                wire["slots"] = 1
            calls[dst].transfers.append((src, wire))
        if halos:
            exchange_halos()
    if parallel_results:
        # A consumer of the hidden gradient must also see the selected
        # probabilities. Leave both producers free to contend for resources.
        for item in calls.values():
            item.uses.update(parallel_results[src] for src in tuple(item.uses) if src in parallel_results)
    if halo_completion:
        from .exchange import ordered
        for key, item in calls.items():
            item.uses.update(halo_completion[p] for p in tuple(item.uses)
                             if p in halo_completion and halo_completion[p] != key)
            item.transfers = [(halo_completion.get(src,src) if packet["domain"]=="pp" else src,packet)
                              for src,packet in item.transfers]
        # Replay packets can be produced in the reverse of the original layer
        # order. Number a channel by producer readiness, not template index.
        deps = {k:(*item.uses,*(src for src,_ in item.transfers)) for k,item in calls.items()}
        order = {k:i for i,k in enumerate(ordered(deps,lambda k:k[0]))}
        for item in calls.values():
            for src, packet in item.transfers:
                if packet["domain"] == "cp":
                    packet["ordinal"] = order[src]
    publication = next((n.id for n in graph.calls if n.traits.get("publish")), None)
    for rank, deps in terminal.items():
        add(publication, rank, deps, publish=True)
    for key, item in calls.items():
        ordinal,wave,rank = key
        node = item.node
        rule = dict(kernel=item.kernel,instance=ordinal,phase=item.phase,covered=item.covered,
                    buffers=[(kind,size,start,None if uses is None else tuple(sorted(uses)))
                             for kind,size,start,uses in item.buffers],transfers=item.transfers)
        if item.packets:
            rule["packets"] = item.packets
        choice = LayoutOptions(node.key,"replicated",{},"",rule)
        inputs, sources = {}, {}
        for src in sorted(item.uses):
            require(src in calls, "no_source", key, src)
            port = str(src[0])
            inputs[port] = calls[src].outputs["done"]
            sources[port] = ((src,"done"),)
        calls[key] = LocalCall(node,rank,wave,item.layer,item.stage,ctx.devices[rank],choice,
                               inputs,item.outputs,node.domain,sources,{})
    return calls


def _projection_owner(graph, node):
    """Trace F, DX and DW to the actual forward weight, even for a shared layer."""
    origin = graph.calls[node.forward.index] if node.forward is not None else node
    weight = origin.inputs.get("w")
    require(weight and weight.spec.parameter, "route", node.id, required="projection weight")
    if node.forward is not None:
        operand = "w" if node.traits.get("direction") == "dx" else "x"
        require(node.inputs[operand].value_id == origin.inputs[operand].value_id,
                "route", node.id, operand, "matching forward operand")
    return weight.spec.parameter.name


def row_layouts(graph, vector):
    from ..model.operators.tensor import AtenOp

    layouts = {}
    services = {p["owner"]: p["role"] for layer in graph.metadata.get("partitions", ())
                for p in layer["projections"]}
    defaults = {"broadcast":"seed_block","sum":"loss_row_block_sum"}
    for node in graph.calls:
        action = AtenOp.row_layout.get(node.op.removeprefix("aten."))
        service = defaults.get(action, node.op)
        if node.traits.get("partition"):
            action = "map"
            if services:
                service = services.get(_projection_owner(graph, node), node.op)
        elif node.phase=="source":
            action = "input"
        require(action and node.attrs.get("alpha", 1) == 1, "missing_implementation", node.key, pending=True)
        layouts[node.id.index] = dict(id=node.op, version=node.version, vector=vector, action=action, service=service)
    return layouts


class LayoutPlanner:
    def __init__(self, catalog, workload=None, devices=()):
        self.catalog, self.workload, self.devices = catalog, workload, tuple(devices)

    def partition(self, graph, training, supplied=None):
        require_bindings(graph)
        supplied = supplied or {}
        training = freeze(training)
        if graph.gaps:
            return replace(graph.gaps[0],work=graph.work)
        meta = graph.metadata
        update = None
        if self.workload and "placement" not in meta:
            update = self.workload.sequences[meta["sequence"]].updates[meta["attempt"]]
            require(meta["input_key"]==digest((update.positions,update.packs)),"version","workload")
        nodes = graph.calls
        layers = [node.layer for node in graph.calls]
        config = dict(training)
        for key in ("sequence", "attempt"):
            if key in meta and key in config:
                require(type(config[key]) is int and config[key] == meta[key], "attempt", key, config[key], meta[key])
        count = 1+max((i for i in layers if i is not None),default=0)
        config.setdefault("layers",max(count,config.get("P",1)*config.get("virtual",1)))
        if update:
            config.setdefault("G",len(update.packs))
            config.setdefault("attempt",meta["attempt"])
            config.setdefault("route_key",digest((update.routes,self.workload.sparse)))
            config.setdefault("random_key",digest((self.workload.seed,self.workload.draws)))
        attention = set()
        for node in nodes:
            if node.traits.get("context") and node.forward is None:
                keys = node.inputs[node.traits["context"][0]]
                pair = node.attrs["heads"], keys.spec.shape[1] // node.attrs["d"]
                if not attention:
                    for name, size in zip(("heads", "kv_heads"), pair):
                        require(config.setdefault(name, size) == size, "heads", name, config[name], size)
                attention.add(pair)
        mesh = Mesh.build(config,graph.routers,update.packs if update else ())
        for heads, kv_heads in attention - {(config.get("heads"), config.get("kv_heads"))}:
            mesh.validate_heads(heads, kv_heads)
        gaps = meta.get("row_gaps")
        if gaps and (any(mesh.dims[k] > 1 for k in ("D","C","M")) or config.get("SP")):
            node, reason = next(iter(gaps.items()))
            raise Incompatible("row_layout", node, reason, pending=True)
        require(len(mesh.stages)>=count,"stage","layers")
        devices = self.devices or tuple(range(mesh.dims["N"]))
        require(len(devices)==mesh.dims["N"],"mesh_size","devices",len(devices),mesh.dims["N"])
        ctx = _Context(graph,mesh,update,devices)
        source = meta.get("source","synthetic")
        if supplied:
            # Region IDs start after the logical graph. Their only result is
            # a completion token, so there are no state-slot or dX outputs.
            return ShardedGraph(graph,mesh,_regions(ctx,supplied),{},self.catalog,ctx.positions,(),source)
        calls, parameters = self._propagate(ctx,layers)
        producers = defaultdict(dict)
        routed = update and any(n.traits.get("route_port") == "expert_input" for n in nodes)
        if routed:
            # Resolve the input senders before partitioning accepted rows. Each
            # replica sees only its own wave, including when it owns all experts.
            inputs = dict(calls)
            for key, local in calls.items():
                if local.node.traits.get("route_port") == "expert_input":
                    inputs[key] = _connect(ctx,local,producers,parameters)
                producers[key[:2]][local.rank] = local
            provisional = ShardedGraph(graph,mesh,inputs,parameters,self.catalog,ctx.positions,())
            mesh = ctx.mesh = self._route(provisional, ctx)
            producers.clear()
        if ctx.state_copies:
            expanded = {}
            for key, local in calls.items():
                expanded[key] = local
                if key[0] in ctx.state_copies:
                    slot = _slot_copy(local, ctx.state_copies[key[0]])
                    expanded[slot.key] = slot
            calls = expanded
        for key, local in calls.items():
            if routed and (local.node.id in ctx.routed_calls or "rows" in local.node.domain.dims
                           or local.node.traits.get("per_wave")):
                ctx.bind(local.rank, local.wave, local.layer, local.stage)
                local = ctx.partition(local.node, local.choice)
            calls[key] = _connect(ctx,local,producers,parameters)
            producers[key[:2]][local.rank] = calls[key]
        _states(ctx, calls)
        terminal = _terminal_gradients(graph,mesh,calls)
        return ShardedGraph(graph,mesh,calls,parameters,self.catalog,ctx.positions,terminal,source)

    def layouts(self, nodes, mapping, vector=None):
        """Resolve inverses once their forward layout is known, in logical order."""
        choices, pending = {}, []
        for node in nodes:
            ref = selection(mapping,node)
            inverse = node.forward is not None and "projection" in node.traits
            if inverse and node.forward.index not in choices:
                continue
            options = tuple(o for o in self.catalog.layouts(node.key) if matches(o, {}, node))
            if inverse and ref is None:
                kind = choices[node.forward.index].kind
                options = tuple(o for o in options if _kind(o, True) == kind)
            if not vector and ref is None and len(options)>1:
                pending.append((node,options))
                continue
            decl = dict(ref,kernel=ref) if vector else choose(self.catalog,options,ref,node,"layout")
            choice = _options(node,decl)
            if inverse:
                require(choices[node.forward.index].kind==choice.kind,"inverse",node.id.index,choice.kind)
            choices[node.id.index] = choice
        return choices,pending

    def _propagate(self,ctx,layers):
        mesh,graph = ctx.mesh,ctx.graph
        training, nodes = mesh.config,graph.calls
        count = len(mesh.stages)
        vector = training.get("row_block") if "training" in training else None
        ranks = (0,) if vector else mesh.physical
        pp = mesh.dims["P"]
        by_stage = (ranks,)*pp if vector else tuple(batched(ranks,len(ranks)//pp))
        choices, pending = self.layouts(nodes, training.get("layouts",{}), vector)
        require(not pending, "unbound","layouts",required=tuple(pending),pending=True)
        if vector:
            # Unannotated views inherit their nearest consuming layer. Reductions
            # and scalar seeds propagate from the preceding stage boundary.
            for i, layer in enumerate(layers):
                if layer is None:
                    layers[i] = layers[i-1] if i else 0
            for node in reversed(nodes):
                for _,v in node.inputs.items():
                    if v:
                        origin = graph.producer(v.value_id)
                        if origin.layer is None and node.phase == origin.phase:
                            layers[origin.id.index] = layers[node.id.index]
        elif count > 1:
            # Bind pipeline consumers before their weights, labels and loss seeds.
            current = 0
            for i, node in enumerate(nodes):
                if node.phase == "forward":
                    if layers[i] is None:
                        layers[i] = count-1 if node.module in ("loss", "head") else current
                    current = layers[i]
                elif node.forward is not None:
                    layers[i] = layers[node.forward.index]
        param_layers = {}
        for node in nodes:
            if not node.traits.get("parameter"):
                continue
            ref = node.outputs["value"]
            if not ref.spec.parameter.frozen and graph.metadata.get("states"):
                require(ref.value_id in graph.gradients,"gradient_coverage",node.id.index)
            name = node.attrs["name"]
            param = graph.parameters[name]
            if param.category == "routed" and len(param.shape) == 2 and ref.value_id in graph.gradients:
                ctx.expert_gradients[graph.gradients[ref.value_id].value_id] = param
            users = [(u.node.index, u.port.index) for u in graph.uses(ref.value_id)
                     if graph.calls[u.node.index].phase=="forward"] or [(node.id.index, None)]
            layer = param_layers[name] = layers[users[0][0]]
            stage = mesh.stages[layer or 0]
            for rank in by_stage[stage[0]]:
                ctx.bind(rank,None,layer,stage)
                for user, index in users:
                    pl = _parameter(ctx, ref, graph.calls[user], choices, index)
                    require(ctx.weights.setdefault((name,rank),pl)==pl,"parameter_layout",name)
        objective = getattr(graph.metadata.get("objective"),"node",None)
        calls = {}
        for node in nodes:
            i = node.id.index
            if node.forward is not None:
                layers[i] = layers[node.forward.index]
            elif node.traits.get("per_wave"):
                uses = graph.uses(node.outputs["value"].value_id)
                if uses:
                    layers[i] = layers[uses[0].node.index]
            elif node.traits.get("parameter") or node.phase in ("initialize","update","source"):
                state = next((getattr(v,"state",None) for _,v in node.outputs.items()),None)
                layers[i] = param_layers.get(node.attrs.get("name",state),layers[i])
            if layers[i] is None and node.module in ("loss","head"):
                layers[i] = count-1
            layer = layers[i]
            stage = mesh.stages[layer or 0]
            repeat = node.phase in ("forward","backward") or node.traits.get("per_wave")
            waves = range(mesh.dims["M"]) if repeat and not vector else (None,)
            participants = ranks if layer is None and node.phase=="update" else by_stage[stage[0]]
            for wave in waves:
                for rank in participants:
                    if not vector and len(calls) % 1024 == 0:
                        admit("graph.partition", 2048 * 1024, ordinary=True)
                    p = mesh.coordinates[rank][0]
                    assigned = stage if vector else (p,stage[1])
                    ctx.bind(rank,wave,None if vector and node.id==objective else layer,assigned)
                    local = ctx.partition(node, choices[i])
                    calls[local.key] = local
        return calls, ctx.weights

    @staticmethod
    def _route(sharded, ctx):
        from .patterns import bind_dispatch

        mesh = sharded.mesh
        individual = any("expert_index" in n.domain.dims for n in sharded.graph.calls)
        routes = {}
        supplied = mesh.config.get("expert_rows", {})
        rows = {}
        for node in sharded.graph.calls:
            if node.traits.get("route_port") != "expert_input":
                continue
            layer = node.layer
            table = ctx.update.routes[layer]
            offsets = [count(start) for start in accumulate(table.histogram, initial=0)]
            ordinal = {(row, slot): next(offsets[expert]) for row, entry in enumerate(table.rows)
                       for slot, expert in entry.active()}
            ids = node.inputs.get("ids")
            index_slots = ids and ids.spec.shape == (len(ordinal),)
            spec = node.inputs["x"].spec
            width = byte_size(spec.shape[1:], spec.dtype)
            team = tuple(r for r in mesh.physical if mesh.coordinates[r][0] == mesh.stages[layer][0])
            for wave in range(mesh.dims["M"]):
                active, selected = [], defaultdict(list)
                sent = {r: [0] * len(table.histogram) for r in team}
                slots = defaultdict(list)
                for row, slot, source, missing, expert, destinations in sharded.route_slots(
                        node.id.index, wave, table):
                    require(not missing and len(destinations)==1, "dispatch_layout", node.id)
                    accepted = ordinal.pop((row, slot), None)
                    require(accepted is not None, "duplicate_gradient", node.id, (row, slot))
                    dest, = destinations
                    selected[dest, expert].append(accepted)
                    sent[source][expert] += 1
                    slots[source].append(accepted)
                    active.append((row, slot, source, expert, dest))
                for rank in team:
                    key = layer, wave, rank
                    groups = [selected[rank,e] for e in mesh.expert_ids(rank,layer)]
                    accepted = Index.gather(i for group in groups for i in group)
                    ctx.routing[key] = SimpleNamespace(accepted=accepted, source_rows=tuple(sent[rank]))
                    if individual:
                        ctx.routing[key].groups = groups
                    if index_slots:
                        index = ids.value_id, wave, rank
                        local = Index.gather(slots[rank])
                        require(ctx.slot_indices.setdefault(index, local) == local, "dispatch_layout", index)
                    actual = tuple(map(len, groups))
                    require(rows.setdefault(key, actual) == actual, "expert_rows", key, rows[key], actual)
                prefix = mesh.config.get("attempt", 0), wave, layer
                route = team, active, width
                require(routes.setdefault(prefix, route) == route, "dispatch_layout", prefix)
            require(not ordinal, "dispatch_layout", node.id, len(ordinal), 0)
        for key, value in supplied.items():
            require(key in rows and rows[key] == value, "expert_rows", key, value, rows.get(key))
        patterns, weighting = bind_dispatch(mesh.config.get("patterns", ()), routes, mesh.dims["E"] > 1)
        for (layer, wave, _), route in ctx.routing.items():
            route.weighting = weighting.get((mesh.config.get("attempt", 0), wave, layer), "source")
        config = dict(mesh.config, patterns=patterns, expert_rows=rows)
        return replace(mesh, config=config)
