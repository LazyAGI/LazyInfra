"""Optional offline PyTorch boundary. The artifact contains only immutable costmodel records."""
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import replace
from inspect import getclosurevars, getsource, isclass, isfunction
from math import prod
from operator import getitem
from threading import RLock
from unittest.mock import patch

import torch
from torch._dynamo.source import LocalSource
from torch._functorch import aot_autograd
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
from torch.utils.flop_counter import FlopCounterMode

from ..common.contracts import InputError, digest, validate
from .builder import GraphBuilder
from .graph import Contribution, Extent, MathWork, ParameterRef, PortKey, ReplayRule, TensorSpec, WorkDomain
from .model import ModelBundle, _bind, adjoint_readers, input_rows, validate_storage

_capture_lock = RLock()  # Torch's tracing hooks and the real-execution guards are process-wide.


def _source(factory, module):
    """Include user submodules, base classes, and helpers referenced through globals or closures."""
    pending = [factory, *(type(child) for child in module.modules())]
    sources = {}
    while pending:
        obj = pending.pop()
        if not (isfunction(obj) or isclass(obj)) or obj in sources or obj.__module__ == "builtins":
            continue
        if obj.__module__.startswith("torch."):
            continue
        sources[obj] = getsource(obj)
        if isclass(obj):
            pending.extend((*obj.__bases__, *vars(obj).values()))
        else:
            scope = getclosurevars(obj)
            pending.extend((*scope.globals.values(), *scope.nonlocals.values()))
    return digest(sorted(sources.values()))


def _check_work(node, work, bindings):
    aten = torch.ops.aten
    target = node.target.overloadpacket
    custom = {aten.sum: lambda shape, **_: max(0, prod(shape) - 1),
              aten.add: lambda *args, out_shape, alpha=1, **_: prod(out_shape) * (1 if alpha == 1 else 2),
              aten.index_add: lambda _, axis, index, source, alpha=1, **_kwargs: prod(source) * (1 if alpha == 1 else 2)}
    for key in (aten.mul, aten.relu, aten.threshold_backward):
        custom[key] = lambda *args, out_shape, **_: prod(out_shape)
    if target not in custom and target != aten.mm:
        return

    def sample(ref):
        tensor = ref.meta["val"]
        return torch.empty(tuple(i if type(i) is int else bindings[str(i)] for i in tensor.shape),
                           dtype=tensor.dtype)

    args, kwargs = torch.fx.node.map_arg((node.args, node.kwargs), sample)
    with FlopCounterMode(display=False, custom_mapping=custom) as counter:
        node.target(*args, **kwargs)
    expected = work.flops if target == aten.mm else sum(v for k, v in work.counts.items() if k != "scatter")
    observed = counter.get_flop_counts()["Global"].get(target)
    validate(observed == _bind(expected, bindings), "work", node.name, observed, expected)
    if kwargs.get("alpha", 1) != 1:
        validate(observed == _bind(work.flops, bindings) == 2 * _bind(work.counts.get("mul", 0), bindings),
                 "work", node.name, observed, work)


def _blocked(*args, **kwargs):
    raise InputError("real_execution", "capture")


class _BufferTrace(torch.overrides.TorchFunctionMode):
    """Keep intermediate writes that AOT functionalizes to pure expressions."""

    def __init__(self, module):
        self.module, self.original = module, module.forward
        self.writes = {}
        self.index = 0

    def forward(self, *args, **kwargs):
        # AOT may invoke the module several times with different fake inputs.
        self.buffers = {name: (b, b._version) for name, b in self.module.named_buffers()}
        with self:
            return self.original(*args, **kwargs)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.index += 1
        before = {name: b._version for name, (b, _) in self.buffers.items()}
        with torch.fx.traceback.annotate({"buffer_call": self.index}):
            result = func(*args, **(kwargs or {}))
        for name, (buffer, initial) in self.buffers.items():
            version = buffer._version
            if version != before[name]:
                validate(result is buffer and version == before[name] + 1 and self.index not in self.writes,
                         "mutation", f"buffers.{name}", required="single mapped write")
                self.writes[self.index] = (name, version - initial)
        return result


def _export(module, args):
    """Preserve the original autograd sequence across Torch 2.10's flattened_joint retrace."""
    export = aot_autograd._aot_export_function

    def tagged(*inputs, **kwargs):
        joint, *rest = export(*inputs, **kwargs)
        for node in joint.graph.nodes:
            if node.op != "call_function":
                continue
            node.meta["custom"] = dict(node.meta.get("custom", {}), joint_seq=node.meta.get("seq_nr"))
        joint.forward = torch.fx.Interpreter(joint).run
        return joint, *rest

    trace = _BufferTrace(module)
    capture = patch.object(module, "forward", trace.forward) if next(module.buffers(), None) is not None else nullcontext()
    with capture, patch.object(aot_autograd, "_aot_export_function", tagged), torch.fx.traceback.preserve_node_meta():
        joint, signature = aot_autograd.aot_export_module(module, args, trace_joint=True, output_loss_index=0)
    for node in joint.graph.nodes:
        call = node.meta.get("custom", {}).get("buffer_call")
        if call in trace.writes:
            node.meta["buffer_write"] = trace.writes[call]

    # W.T, W.transpose(...) and W.t() can select the same two-dimensional view.
    aten = torch.ops.aten
    for node in joint.graph.nodes:
        if node.target not in (aten.permute.default, aten.transpose.int) or node.meta["val"].ndim != 2:
            continue
        axes = node.args[1] if node.target == aten.permute.default else node.args[1:]
        first, second = (i % 2 for i in axes)
        if first != second and (node.target == aten.transpose.int or first == 1):
            node.target, node.args = aten.t.default, (node.args[0],)
    return joint, signature


def _weight(node):
    transpose = False
    while node.target == torch.ops.aten.t.default:
        node = node.args[0]
        transpose = not transpose
    return node, transpose


def _gradient(node, transpose=False):
    """Expose contributions in owner coordinates, including T(add(T(a), T(b)))."""
    aten = torch.ops.aten
    if node.target == aten.t.default:
        source = node.args[0]
        if transpose or source.target in (aten.t.default, aten.add.Tensor):
            return _gradient(source, not transpose)
    if node.target == aten.add.Tensor:
        args = tuple(_gradient(part, transpose) for part in node.args)
        if args == node.args:
            return node
        result = node.graph.call_function(node.target, args, node.kwargs)
    elif transpose:
        result = node.graph.call_function(aten.t.default, (node,))
    else:
        return node
    args = tuple(part.meta["val"] for part in result.args)
    result.meta["val"] = result.target(*args, **result.kwargs)
    return result


def _terms(node):
    if node.target == torch.ops.aten.add.Tensor:
        for part in node.args:
            yield from _terms(part)
    else:
        yield node


def _derivative(node, origin, terms):
    """AOT may compute a transposed product and transpose the result for a strided input."""
    t = torch.ops.aten.t.default
    x, w = origin.args
    weight, transpose = _weight(w)
    a, b = node.args
    view = next(iter(node.users)) if len(node.users) == 1 else None
    if view is not None and view.target != t:
        view = None
    matches = []
    if b.target == t:
        if b.args[0] is w:
            matches.append((node, "LinearDX", a, weight))
        if a is w and view is not None:
            matches.append((view, "LinearDX", b.args[0], weight))
    if a.target == t:
        for result in (node, view):
            if result not in terms:
                continue
            left, right = a.args[0], b
            if transpose != (result is view):
                left, right = right, left
            if left is x:
                matches.append((result, "LinearDW", right, x))
    validate(len(matches) == 1, "missing_semantics", f"capture.{origin.name}.{node.name}",
             str(node.args), "one derivative matching the forward ports")
    return matches[0]


def _products(graph, inputs, grads, forward):
    """Match joint derivatives by autograd identity, then prove their exact input ports."""
    products = {}
    matrices = graph.find_nodes(op="call_function", target=torch.ops.aten.mm.default)
    origins = defaultdict(list)
    derivatives = {}
    for node in matrices:
        sequence = node.meta.get("custom", {}).get("joint_seq")
        validate(sequence is not None, "missing_semantics", f"capture.{node.name}.joint_seq")
        if node in forward:
            origins[sequence].append(node)
            x, w = node.args
            weight, _ = _weight(w)
            if weight.name in inputs:
                products[node] = ("Linear", node, inputs[weight.name], x, weight)
        else:
            derivatives[node] = sequence
    upstream = defaultdict(dict)
    for node, sequence in derivatives.items():
        matches = origins[sequence]
        validate(len(matches) == 1, "ambiguous_gradient", f"capture.{node.name}.joint_seq",
                 [n.name for n in matches], "one forward origin")
        origin, = matches
        if origin not in products:
            continue
        owner = products[origin][2]
        result, op, dy, source = _derivative(node, origin, grads.get(owner, ()))
        gradients = upstream[origin]
        validate(op not in gradients and (not gradients or dy in gradients.values()),
                 "ambiguous_gradient", f"capture.{origin.name}.{node.name}", dy.name, "one shared upstream gradient")
        gradients[op] = dy
        products[result] = (op, origin, owner, dy, source)
    return products


def _project(builder, product, refs, calls, layers):
    op, origin, name, left, right = product
    x, w = origin.args
    parameter, transpose = _weight(w)
    weight = refs[parameter]
    m, k = refs[x].spec.shape
    n = weight.spec.shape[int(not transpose)]
    attrs = dict(transpose_w=transpose)
    if name in layers:
        attrs["layer"] = layers[name]
    definition = builder.registry.resolve("Linear")
    if op == "Linear":
        inputs = dict(x=refs[x], w=weight, bias=None)
        traits = definition.traits
        dim, port, axes = (m, k, n), "y", ("row", "column")
        shape = (m, n)
    else:
        dx = op == "LinearDX"
        inputs = {"dy": refs[left], "w" if dx else "x": refs[right]}
        dim = (m, n, k) if dx else (k, m, n)
        shape = (m, k) if dx else weight.spec.shape
        port, axes = "grad", ()
        traits = dict(matrix=True, projection="x" if dx else "w", work_key=("Linear", 1),
                      direction="dx" if dx else "dw", partial="column" if dx else None,
                      partition=(dict(axis="m", inputs=("dy",)) if dx else
                                 dict(axis="k", inputs=("dy", "x"), reduce=True)))
    domain = WorkDomain(dict(zip("mkn", dim)))
    out = TensorSpec(shape, weight.spec.dtype, op == "Linear", axes)
    value = builder.append(op, inputs, attrs, {port: out}, domain, definition.work(domain, attrs),
                           forward=calls.get(origin), traits=traits, module=name.rpartition(".")[0] or "root")[port]
    if op != "Linear":
        builder.metadata.setdefault("precision_gradients", {})[value.value_id.node] = traits["direction"]
        if dx and not refs[x].spec.parameter:
            builder.contributions[refs[x].value_id].append(Contribution(calls[origin], PortKey("x"), value))
    return value


def _adjoint_sources(builder, calls, forward):
    """Keep a saved operand's actual primal reader, never its enumeration order."""
    origins = defaultdict(set)
    derivatives = []
    active = adjoint_readers(builder.calls, builder.metadata["objective"])
    for node, node_id in calls.items():
        sequence = node.meta.get("custom", {}).get("joint_seq")
        call = builder.calls[node_id.index]
        if call.op != "aten.mul.Tensor":
            continue
        if node in forward and node_id in active and sequence is not None:
            origins[sequence].add(node_id)
        elif call.phase == "backward":
            derivatives.append((call, sequence))
    for adjoint, sequence in derivatives:
        for port, operand in adjoint.inputs.items():
            if not operand:
                continue
            # AOT may reuse the sequence for a subsequent detach, write
            # or pure computation. Only a matching saved port can identify
            # a live primal. Do not infer identity from call order.
            readers = {use.node for use in builder.readers[operand.value_id]
                       if builder.calls[use.node.index].phase == "forward"
                       and builder.calls[use.node.index].op == adjoint.op}
            if len(readers) < 2:
                continue
            matches = origins[sequence] & readers
            key = adjoint.outputs.entries[0][1].value_id, port.name
            if len(matches) == 1:
                primal, = matches
                yield key, builder.calls[primal.index].outputs.entries[0][1].value_id
            elif len(readers & active) > 1:
                yield key, None


def _import(module, args, joint, sig, registry, symbols, ranges, guards):
    nodes = {n.name: n for n in joint.graph.nodes}
    backward = sig.backward_signature
    output, = joint.graph.find_nodes(op="output")
    with joint.graph.inserting_before(output):
        gradients = {owner: _gradient(nodes[n]) for n, owner in backward.gradients_to_parameters.items()}
    nodes = {n.name: n for n in joint.graph.nodes}
    # AOT prepends mutated buffers to the returned tuple. Only user_outputs excludes that prefix.
    loss = nodes[sig.user_outputs[0]]

    def ancestors(*roots, products=None):
        needed = set(roots)
        for node in reversed(tuple(nodes.values())):
            if node in needed:
                needed.update(products[node][3:] if products and node in products else node.all_input_nodes)
        return needed

    outputs = [loss, *(nodes[key] for key in sig.buffers_to_mutate)]
    forward = ancestors(*outputs)
    grads = {owner: tuple(_terms(node)) for owner, node in gradients.items()}
    products = _products(joint.graph, sig.inputs_to_parameters, grads, forward)
    needed = ancestors(*outputs, *gradients.values(), *(nodes[k] for k in backward.gradients_to_user_inputs),
                       products=products)
    partitions = getattr(module, "partitions", ())
    routing = getattr(module, "routing", {})
    annotations = dict(routing.get("ports", {}))
    layers = {p["owner"]: layer["layer"] for layer in partitions for p in layer["projections"]}
    b = GraphBuilder(registry)
    refs, calls, storage, tensors = {}, {}, {}, {}
    parameters = dict(module.named_parameters())
    sources = dict(zip(sig.user_inputs, args))
    owners = defaultdict(list)
    parameter_slots = {}
    buffers, mutations = {}, {}
    history = defaultdict(list)
    rng = None

    def dim(v):
        if type(v) is int:
            return v
        value = symbols.get(str(v), Extent(str(v)))
        bounds = ranges[str(v)]
        guards[value.name] = (int(bounds.lower), int(bounds.upper))
        return value

    def dims(shape):
        return tuple(map(dim, shape))

    def spec(t, differentiable=False):
        validate(isinstance(t, FakeTensor) and t.device.type == "cpu", "non_fake", "capture")
        dtype = {torch.float32: "FP32", torch.bfloat16: "BF16", torch.float16: "FP16"}.get(t.dtype)
        return TensorSpec(dims(t.shape), dtype or str(t.dtype).split(".")[-1], differentiable)

    for node in nodes.values():
        if node.op == "output" or node not in needed and node.op != "placeholder":
            continue
        if node.target == getitem:
            refs[node] = refs[node.args[0]][node.args[1]]
            continue
        val = node.meta.get("val")
        if isinstance(val, torch.SymInt):
            continue
        values = val if isinstance(val, tuple | list) else (val,)
        b.phase = "forward" if node in forward else "backward"
        if node.op == "placeholder":
            name = sig.inputs_to_parameters.get(node.name)
            if name:
                info = spec(val)
                owner = ParameterRef(name, info.shape, info.dtype, not parameters[name].requires_grad)
                refs[node] = b.parameter(owner)
            else:
                user = sources.get(node.name)
                name = sig.inputs_to_buffers.get(node.name, node.name)
                refs[node] = b.source(name, spec(val, user is not None and user.requires_grad))
                if node.name in sig.inputs_to_buffers:
                    buffers[name] = refs[node].value_id
        elif node in products:
            refs[node] = _project(b, products[node], refs, calls, layers)
        else:
            target = str(node.target)
            ordered = []
            torch.fx.node.map_arg((node.args, node.kwargs), ordered.append)
            inputs = {f"arg{i}": refs[n] for i, n in enumerate(ordered) if n in refs}
            outputs = {f"out{i}": spec(v, node in forward and v.is_floating_point()) for i, v in enumerate(values)}
            size = prod(outputs["out0"].shape)
            sizes = [prod(ref.spec.shape) for ref in inputs.values()]
            writes, restore = [], []
            if torch.Tag.nondeterministic_seeded in node.target.tags:
                if rng is None:
                    validate("rng" not in buffers, "mutation", "rng")
                    rng = b.source("rng", TensorSpec((), "int64", False))
                inputs["rng"] = rng
                outputs["rng"] = replace(rng.spec, version=rng.spec.version + 1)
                writes.append("rng")
                restore.append("rng")
            if node.name in sig.buffers_to_mutate:
                name = sig.buffers_to_mutate[node.name]
                validate(len(values) == 1, "mutation", name)
                state = b.refs[buffers[name]]
                key = next((k for k, ref in inputs.items() if ref is state), None)
                if key is not None:
                    # Rename a real source in place. A later functional write
                    # can instead consume an intermediate, never a phantom operand.
                    port = name if name not in inputs else key
                    inputs = {port if k == key else k: ref for k, ref in inputs.items()}
                    restore.append(port)
                outputs["out0"] = replace(outputs["out0"], version=1)
                writes.append(name)
            alias = all(v.untyped_storage() in storage for v in values)
            traits = dict(captured=True, alias=alias, atomic=len(outputs) > 1)
            if "rng" in outputs:
                traits["rng_stream"] = True
            dims_work = dict(size=size, input=sizes[0] if sizes else 0, source=sizes[-1] if sizes else 0)
            attrs = dict(target=target, arguments=str((node.args, node.kwargs)))
            if node.kwargs.get("alpha", 1) != 1:
                attrs["alpha"] = node.kwargs["alpha"]
            if node.name in annotations:
                layer, role, ports = annotations.pop(node.name)
                inputs = dict(zip(ports, inputs.values(), strict=True))
                attrs["layer"] = layer
                traits.update(route_port=role, router=role == "expert_input")
                dims_work["e"], dims_work["k"] = routing["layers"][layer]
            for layer in routing.get("layers", {}):
                specs = {k: ref.spec for k, ref in inputs.items()} | outputs
                ports = tuple(k for k, t in specs.items() if len(t.shape) > 1
                              and t.shape[0] == Extent(f"accepted.{layer}"))
                if ports:
                    attrs["layer"] = layer
                    traits["expert_ports"] = ports
                    dims_work.update(rows=Extent(f"route.{layer}"), width=prod(specs[ports[0]].shape[1:]))
            if alias:
                base = next(iter(inputs.values()))
                views = {port: dict(offset=dim(v.storage_offset()) - tensors[base.value_id]["offset"],
                                    strides=dims(v.stride())) for port, v in zip(outputs, values, strict=True)}
                attrs.update(views["out0"] if len(views) == 1 else dict(views=views))
            domain = WorkDomain(dims_work)
            definition = registry.definitions.get((target, 1))
            if not definition:
                traits["missing_work"] = True
            work = definition.work(domain, attrs) if definition else MathWork(expression="PENDING")
            replay = ReplayRule(True, restore, writes)
            packet = b.append(target, inputs, attrs, outputs, domain, work, replay, traits=traits)
            rng = packet.get("rng", rng)
            for name in writes:
                stream = name == "rng" and "rng" in outputs
                result = packet["rng" if stream else "out0"]
                initial = inputs["rng"].value_id if stream else buffers[name]
                initial = mutations.get(name, {}).get("read", initial)
                mutations[name] = dict(read=initial, write=result.value_id, versions=(0, result.spec.version))
            result = tuple(packet[f"out{i}"] for i in range(len(values)))
            refs[node] = result if isinstance(val, tuple | list) else result[0]
        if node in forward and "buffer_write" in node.meta:
            name, version = node.meta["buffer_write"]
            writes = history[name]
            prior = writes[-1] if writes else buffers[name]
            validate(version == len(writes) + 1 and not isinstance(refs[node], tuple)
                     and any(v and v.value_id == prior for _, v in b.calls[-1].inputs.items()),
                     "mutation", f"buffers.{name}", required="unambiguous functional write")
            writes.append(refs[node].value_id)
        if node.op == "call_function" and not b.calls[-1].traits.get("missing_work"):
            bindings = {key: bounds[0] for key, bounds in guards.items()}
            bindings.update((key, bindings[v.name]) for key, v in symbols.items() if v.name in bindings)
            raw = node.args[0] if node in products and node.target == torch.ops.aten.t.default else node
            _check_work(raw, b.calls[-1].work, bindings)
        calls[node] = b.calls[-1].id
        outputs = refs[node] if isinstance(refs[node], tuple) else (refs[node],)
        for output, tensor in zip(outputs, values, strict=True):
            shape = dims(tensor.shape)
            validate(output.spec.shape == shape, "shape", f"capture.{node.name}", output.spec.shape, shape)
            slot = storage.setdefault(tensor.untyped_storage(), output.value_id)
            if output.value_id != slot and not output.spec.parameter:
                b.aliases[output.value_id] = next((v.value_id for _, v in b.calls[-1].inputs.items()
                                                   if v and tensors[v.value_id]["storage"] == slot), slot)
            tensors[output.value_id] = dict(storage=slot, stride=dims(tensor.stride()),
                                            offset=dim(tensor.storage_offset()), shape=shape)
            if node.name in sig.inputs_to_buffers:
                base = module.get_buffer(sig.inputs_to_buffers[node.name])
                tensors[output.value_id]["storage_bytes"] = base.untyped_storage().nbytes()
            if output.spec.parameter:
                name = output.spec.parameter.name
                source = parameters[name]
                validate((tuple(source.shape), source.stride(), source.storage_offset()) ==
                         (shape, tensor.stride(), tensor.storage_offset()), "storage", "parameters." + name)
                backing = source.untyped_storage()
                validate(parameter_slots.setdefault(backing, slot) == slot, "storage_alias", "parameters." + name)
                tensors[output.value_id]["storage_bytes"] = backing.nbytes()
                owners[slot].append(name)
    validate(b.weights.keys() == parameters.keys() and len(parameter_slots) == len(owners),
             "storage_alias", "parameters")
    validate(not annotations, "routing", "capture", tuple(annotations))
    for grad, node in gradients.items():
        weight = b.weights[grad]
        value = refs[node]
        b.gradients[weight.value_id] = value
        for term in grads[grad]:
            producer = refs[term]
            validate(producer.spec.shape == weight.spec.shape, "shape", f"capture.{grad}.{term.name}",
                     producer.spec.shape, weight.spec.shape)
            product = products.get(term)
            if product and product[0] in ("LinearDW", "LinearDX"):
                port = "w" if product[0] == "LinearDW" else "x"
                part = Contribution(calls[product[1]], PortKey(port), producer)
            else:
                part = Contribution(producer.value_id.node, PortKey("grad"), producer)
            b.contributions[weight.value_id].append(part)
    for name, arg in backward.gradients_to_user_inputs.items():
        b.gradients[refs[nodes[arg]].value_id] = refs[nodes[name]]
    for name, weight in b.weights.items():
        validate(weight.spec.parameter.frozen or weight.value_id in b.gradients, "missing_gradient", name)
    saved = {ref.value_id for call in b.calls if call.phase == "backward"
             for _, ref in call.inputs.items() if ref and b.calls[ref.value_id.node.index].phase == "forward"}
    validate(mutations.keys() >= set(sig.buffers_to_mutate.values()), "mutation", "capture", sig.buffers_to_mutate)
    for name in sig.buffers_to_mutate.values():
        writes = history[name]
        validate(writes and writes[-1] == mutations[name]["write"],
                 "mutation", f"buffers.{name}", required="mapped final write")
        mutations[name]["history"] = tuple(writes)
    b.metadata.update(objective=refs[loss].value_id, tensors=tensors, buffers=buffers, mutations=mutations,
                      saved=tuple(sorted(saved, key=lambda v: (v.node.index, v.port))),
                      shared_storage=tuple(v for v in owners.values() if len(v) > 1))
    if mutations and (sources := dict(_adjoint_sources(b, calls, forward))):
        b.metadata["adjoint_sources"] = sources
    if partitions:
        ids = defaultdict(dict)
        for node, (op, _, owner, _, _) in products.items():
            ids[owner][{"Linear":"forward", "LinearDX":"dx", "LinearDW":"dw"}[op]] = calls[node].index
        groups = []
        for layer in partitions:
            route = layer["route"]
            if route:
                route = dict(route, **{key: refs[nodes[sig.user_inputs[route[key]]]].value_id
                                       for key in ("index", "inverse")})
            projections = [dict(p, **ids[p["owner"]]) for p in layer["projections"]]
            groups.append(dict(layer, projections=projections, route=route))
        b.metadata["partitions"] = groups
    return b.freeze()


def capture(factory, tensors, loss, registry):
    validate(torch.__version__.split("+")[0] == "2.10.0", "version", "capture.torch", torch.__version__, "2.10.0")
    env, symbols, dynamic, guards = ShapeEnv(), {}, {}, {}

    def extent(size):
        if type(size) is int:
            return size
        if size.name not in dynamic:
            lo, hi = module.shape_ranges[size.name]
            validate(2 <= lo <= hi, "shape_guard", size.name, (lo, hi), "2 <= minimum <= maximum")
            source = LocalSource(size.name)
            symbol = env.create_symbol(lo, source, dynamic_dim=DimDynamic.DYNAMIC)
            value = env.create_symintnode(symbol, hint=lo, source=source)
            torch._constrain_as_size(value, min=lo, max=hi)
            dynamic[size.name] = value
            symbols[str(value)] = size
        return dynamic[size.name]

    def argument(t):
        dtype = {"FP16": "float16", "BF16": "bfloat16", "FP32": "float32"}.get(t.dtype, t.dtype)
        return torch.empty(tuple(map(extent, t.shape)), device="cpu", dtype=getattr(torch, dtype),
                           requires_grad=t.differentiable)
    try:
        with _capture_lock, FakeTensorMode(allow_fallback_kernels=False, shape_env=env), torch.enable_grad(), \
                patch.object(torch, "load", _blocked), patch.object(torch.distributed, "init_process_group", _blocked):
            module = factory().train()
            owners = {p.untyped_storage(): name for name, p in module.named_parameters()}
            for name, source in module.named_buffers():
                validate(source.untyped_storage() not in owners, "storage_alias", f"buffers.{name}",
                         owners.get(source.untyped_storage()))
            args = tuple(map(argument, tensors))
            joint, sig = _export(module, args)
            validate(not (sig.parameters_to_mutate or sig.user_inputs_to_mutate), "mutation", "capture")
            validate(len(sig.user_outputs) == 1, "outputs", "capture", sig.user_outputs, "one scalar loss")
            ranges = {str(key): bounds for key, bounds in env.var_to_range.items()}
            graph = _import(module, args, joint, sig, registry, symbols, ranges, guards)
            validate_storage(graph)
            validate(not graph.values[graph.metadata["objective"]].spec.shape, "scalar_loss", "capture")
            if env.guards:
                raise InputError("unproven_guard", "capture", str(env.guards[0]))
        name = getattr(module, "model_name", type(module).__name__)
        version = getattr(module, "model_version", "v1")
        source = _source(factory, module)
        for i, _, role, size in input_rows(tensors):
            if type(size) is int:
                limits = guards.setdefault(role, (size, size))
                validate(limits == (size, size), "shape_guard", f"inputs[{i}].{role}", size, limits)
        structure = dict(model=dict(kind=name), loss=loss, inputs=tensors, symbols=guards)
        if graph.routers:
            validate(graph.routers == module.routing["layers"], "routing", "capture")
            structure["routing"] = module.routing
        coverage = dict(mode="training", source_version=source, capture=torch.__version__,
                        inputs=sig.user_inputs, owners=sig.inputs_to_parameters)
        return ModelBundle.seal(name, version, graph, structure, coverage, registry)
    except (RuntimeError, KeyError, OSError, AssertionError, OverflowError) as error:
        location = getattr(factory, "__name__", type(factory).__name__)
        raise InputError("missing_semantics", f"capture.{location}", str(error)) from error
