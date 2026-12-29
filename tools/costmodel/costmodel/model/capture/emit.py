"""Shared D02 emission for live AOTAutograd and portable captured operations."""
from math import prod

from ...common.contracts import validate
from ..graph import Contribution, Extent, MathWork, PortKey, ReplayRule, TensorSpec, WorkDomain
from ..operators.linear import linear_gradient, projection_dims


def saved_tensors(builder):
    saved = {ref.value_id for call in builder.calls if call.phase == "backward"
             for _, ref in call.inputs.items() if ref and builder.calls[ref.value_id.node.index].phase == "forward"}
    return tuple(sorted(saved, key=lambda v: (v.node.index, v.port)))


def project(builder, op, x, weight, name, transpose, layer, origin=None, dy=None):
    m, k = x.spec.shape
    n = weight.spec.shape[int(not transpose)]
    attrs = dict(transpose_w=transpose)
    if layer is not None:
        attrs["layer"] = layer
    definition = builder.registry.resolve("Linear")
    if op == "Linear":
        inputs = dict(x=x, w=weight, bias=None)
        traits = definition.traits
        domain = WorkDomain(projection_dims(m, k, n, "y"))
        port, axes = "y", ("row", "column")
        shape = (m, n)
    else:
        dx = op == "LinearDX"
        inputs = dict(dy=dy, w=weight) if dx else dict(dy=dy, x=x)
        domain, traits = linear_gradient(m, k, n, dx, ("Linear", definition.version))
        shape = (m, k) if dx else weight.spec.shape
        port, axes = "grad", ()
    out = TensorSpec(shape, weight.spec.dtype, op == "Linear", axes)
    value = builder.append(op, inputs, attrs, {port: out}, domain, definition.work(domain, attrs),
                           forward=origin, traits=traits, module=name.rpartition(".")[0] or "root")[port]
    if op != "Linear":
        builder.metadata.setdefault("precision_gradients", {})[value.value_id.node] = traits["direction"]
        if dx and not x.spec.parameter:
            builder.contributions[x.value_id].append(Contribution(origin, PortKey("x"), value))
    return value


def accepted_layers(routing):
    return {Extent(f"accepted.{layer}"): layer for layer in routing.get("layers") or ()}


def aten(b, inputs, outputs, attrs, alias, routing, accepted, annotation, restore=(), writes=()):
    target = attrs["target"]
    size = prod(outputs["out0"].shape)
    traits = dict(captured=True, alias=alias, atomic=len(outputs) > 1)
    if "rng" in outputs:
        traits["rng_stream"] = True
    operands = tuple(ref for key, ref in inputs.items() if key != "rng" or "rng" not in outputs)
    first = prod(operands[0].spec.shape) if operands else 0
    last = prod(operands[-1].spec.shape) if len(operands) > 1 else first
    dims_work = dict(size=size, input=first, source=last)
    if annotation:
        layer, role, ports = annotation
        inputs = dict(zip(ports, inputs.values(), strict=True))
        attrs["layer"] = layer
        traits.update(route_port=role, router=role == "expert_input")
        dims_work["e"], dims_work["k"] = routing["layers"][layer]
    if accepted:
        specs = {k: ref.spec for k, ref in inputs.items()} | outputs
        ports = tuple(k for k, t in specs.items() if len(t.shape) > 1 and t.shape[0] in accepted)
        if ports:
            rows, *width = specs[ports[0]].shape
            layer = accepted[rows]
            validate(attrs.setdefault("layer", layer) == layer and all(specs[k].shape[0] == rows for k in ports),
                     "routing", target)
            traits["expert_ports"] = ports
            dims_work.update(rows=Extent(f"route.{layer}"), width=prod(width))
    if target == "aten.bmm.default":
        dims_work["k"] = inputs["arg0"].spec.shape[-1]
    domain = WorkDomain(dims_work)
    definition = b.registry.definitions.get((target, 1))
    if not definition:
        traits["missing_work"] = True
    work = definition.work(domain, attrs) if definition else MathWork(expression="PENDING")
    replay = ReplayRule(True, restore, writes)
    return b.append(target, inputs, attrs, outputs, domain, work, replay, traits=traits)
