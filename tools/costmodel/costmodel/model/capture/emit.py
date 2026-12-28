"""Shared D02 emission for live AOTAutograd and portable captured operations."""
from math import prod

from ..graph import Contribution, Extent, MathWork, PortKey, ReplayRule, TensorSpec, WorkDomain


def project(builder, op, x, weight, name, transpose, layer, origin=None, dy=None, other=None):
    m, k = x.spec.shape
    n = weight.spec.shape[int(not transpose)]
    attrs = dict(transpose_w=transpose)
    if layer is not None:
        attrs["layer"] = layer
    definition = builder.registry.resolve("Linear")
    if op == "Linear":
        inputs = dict(x=x, w=weight, bias=None)
        traits = definition.traits
        dim, port, axes = (m, k, n), "y", ("row", "column")
        shape = (m, n)
    else:
        dx = op == "LinearDX"
        inputs = {"dy": dy, "w" if dx else "x": other}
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
                           forward=origin, traits=traits, module=name.rpartition(".")[0] or "root")[port]
    if op != "Linear":
        builder.metadata.setdefault("precision_gradients", {})[value.value_id.node] = traits["direction"]
        if dx and not x.spec.parameter:
            builder.contributions[x.value_id].append(Contribution(origin, PortKey("x"), value))
    return value


def aten(b, inputs, outputs, attrs, alias, routing, annotation, sizes, restore=(), writes=()):
    target = attrs["target"]
    size = prod(outputs["out0"].shape)
    traits = dict(captured=True, alias=alias, atomic=len(outputs) > 1)
    if "rng" in outputs:
        traits["rng_stream"] = True
    dims_work = dict(size=size, input=sizes[0] if sizes else 0, source=sizes[-1] if sizes else 0)
    if annotation:
        layer, role, ports = annotation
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
    if target == "aten.bmm.default":
        dims_work["k"] = inputs["arg0"].spec.shape[-1]
    domain = WorkDomain(dims_work)
    definition = b.registry.definitions.get((target, 1))
    if not definition:
        traits["missing_work"] = True
    work = definition.work(domain, attrs) if definition else MathWork(expression="PENDING")
    replay = ReplayRule(True, restore, writes)
    return b.append(target, inputs, attrs, outputs, domain, work, replay, traits=traits)
