"""Lower one logical invocation and accumulate its adjoint in consumer order."""
from dataclasses import replace
from math import prod

from ...common.contracts import InputError, freeze, validate
from ..graph import Contribution, Extent, InputPack, MathWork, OutputPack, PortKey, TensorPlaceholder
from ..precision import PrecisionCompiler


def _typed(value, tag):
    if isinstance(value, Extent):
        return tag in ("tuple", "count")
    if tag == "number":
        return type(value) in (int, float)
    if tag == "count":
        return type(value) is int and value >= 0
    return type(value).__name__ == tag


def apply(b, module, op, inputs, attrs, role=None, precision=None):
    if role is not None:
        validate(isinstance(role, str) and role and "*" not in role, "precision_role", module, role)
    definition = b.registry.resolve(op, module)
    schema = getattr(definition, "signature", None)
    if schema is None:
        raise InputError("missing_semantics", f"{module}.{op}")
    extra = inputs.keys() - {p.name for p in schema.inputs}
    validate(not extra, "extra_port", op, tuple(extra))
    entries = []
    for port in schema.inputs:
        value = inputs.get(port.name)
        values = value if port.many else (value,)
        validate(isinstance(values, (tuple, list)) and values, "missing_port", f"{op}.{port.name}")
        for i, ref in enumerate(values):
            key = PortKey(port.name, i if port.many else None)
            validate(isinstance(ref, TensorPlaceholder) or (ref is None and port.optional),
                     "missing_port" if ref is None else "port_type", f"{op}.{key}")
            entries.append((key, ref))
    attrs = freeze(attrs)
    for key, value in attrs.items():
        validate(_typed(value, schema.attrs.get(key)), "attribute", f"{op}.{key}", value)
    pack = InputPack(entries)
    outputs, domain, aliases = definition.infer(pack.specs(), attrs)
    validate(tuple(outputs) == tuple(p.name for p in schema.outputs), "output_ports", op)
    for port in schema.outputs:
        validate(port.differentiable or not outputs[port.name].differentiable, "output_type", f"{op}.{port.name}")
    work = None if b.structural else definition.template_work(domain, attrs)
    result = b.append(op, pack, attrs, outputs, domain, work,
                      version=definition.version, traits=definition.traits, module=module)
    node = b.calls[-1]
    if not b.structural and hasattr(definition, "replay_rule"):
        b.calls[-1] = replace(node, replay=definition.replay_rule(node))
    if precision is not None:
        PrecisionCompiler({"default": precision})
        b.metadata.setdefault("precision_instances", {})[node.id] = freeze(precision)
    if role:
        b.metadata.setdefault("precision_roles", {})[node.id] = f"{module}.{role}"
    for new, base in aliases.items():
        b.aliases[result[new].value_id] = pack[base].value_id
    # Variant-specific saved tensors stay on the graph for the adjoint, outside the block interface.
    return {p.name: result[p.name] for p in schema.outputs if not p.optional}


class GradContext:
    def __init__(self, builder, call):
        self.builder = builder
        self.call = call
        self.attrs = call.attrs

    def spec(self, key):
        return self.primal(key).spec

    def primal(self, key):
        return self.call.inputs[key]

    def result(self, key):
        return self.call.outputs[key]

    def grad(self, key, op, inputs, work, attrs=None, domain=None, **traits):
        spec = self.spec(key)
        grad = self.builder.append(op, inputs, attrs or {}, {"grad": spec.gradient()},
                                   domain or self.call.domain, work, forward=self.call.id,
                                   traits=traits, module=self.call.module)["grad"]
        phase = traits.get("direction", "dw" if spec.parameter else "dx")
        self.builder.metadata.setdefault("precision_gradients", {})[grad.value_id.node] = phase
        return grad


def backward(b, loss):
    b.phase = "backward"
    b.metadata["objective"] = loss.value_id
    b.gradients[loss.value_id] = b.source("upstream", loss.spec.gradient())
    for node in reversed(b.calls):
        upstream = []
        for key, ref in node.outputs.items():
            vid = ref.value_id
            parts = b.contributions.get(vid)
            if parts:
                grad = parts[0].gradient
                if len(parts) > 1:
                    terms = [(PortKey("terms", i), c.gradient) for i, c in enumerate(parts)]
                    work = MathWork(counts={"add": prod(ref.spec.shape) * (len(parts) - 1)})
                    grad = b.append("GradSum", terms, {}, {"grad": ref.spec.gradient()}, work=work,
                                    traits=dict(reduction=True, static_output=True), module=node.module)["grad"]
                b.gradients[vid] = grad
            if vid in b.gradients:
                upstream.append((key, b.gradients[vid]))
        if not upstream or node.phase == "source":
            continue
        op = b.registry.resolve(node.key, node.module)
        differentiable = {p.name for p in op.signature.inputs if p.differentiable}
        requested = tuple(k for k, v in node.inputs.items() if k.name in differentiable and v and v.spec.differentiable)
        if requested:
            b.calls[node.id.index] = replace(node, requested=requested)
            validate(hasattr(op, "vjp"), "missing_vjp", node.module, node.op)
            grads = op.vjp(GradContext(b, node), OutputPack(upstream), requested)
            validate(set(grads) == set(requested), "gradient_port", node.module)
            for key in requested:
                source, grad = node.inputs[key], grads[key]
                b._check(grad, "gradient")
                validate(grad.spec == source.spec.gradient(), "gradient_spec", f"{node.module}.{key}")
                b.contributions[source.value_id].append(Contribution(node.id, key, grad))
    for name, weight in b.weights.items():
        validate(weight.spec.parameter.frozen or weight.value_id in b.gradients, "missing_gradient", name)
