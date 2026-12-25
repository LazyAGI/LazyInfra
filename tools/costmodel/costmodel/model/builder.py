"""Mutable builders for logical operations, parameter reads and gradient propagation."""
from collections import defaultdict
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import replace
from math import isfinite, prod

from ..common.contracts import Failure, InputError, NodeId, ValueId, count, freeze
from .graph import (Contribution, DimExpr, EffectRef, Extent, GradMap, InputPack, MathWork,
                    OpNode, OutputPack, ParameterRef, PortKey, ReplayRule, ScalarRef,
                    TensorPlaceholder, TensorSpec, TrainingGraph, Use, ValueTable, WorkDomain, Zero)
from .operators import default_registry
from .operators.registry import resolve_at
from .precision import PrecisionCompiler


class ParameterStore:
    def __init__(self, builder):
        self.builder = builder
        self.parameters = {}
        self.versions = {}
        self.names = {}
        self.initialize = None
        self.ready = {}

    def declare(self, spec):
        ref = spec if isinstance(spec, ParameterRef) else ParameterRef(**spec)
        owner = ref.shared or ref.name
        canonical = replace(ref, name=owner, shared=None)
        if self.names.setdefault(ref.name, owner) != owner or (
                self.parameters.setdefault(owner, canonical) != canonical):
            raise InputError("parameter_conflict", ref.name, ref, self.parameters.get(owner))
        return self.parameters[owner]

    def read(self, ref, version=0):
        count(version)
        current = self.builder.metadata.get("version", 0)
        if version > current:
            raise InputError("future_version", ref.name, version, current)
        if self.parameters.get(ref.name) != ref:
            raise InputError("undeclared_parameter", ref.name)
        if (ref.name, version) not in self.versions:
            spec = TensorSpec(ref.shape, ref.dtype, not ref.frozen, parameter=ref, version=version)
            inputs = {}
            if self.initialize:
                ready = self.initialize(self.builder, ref, version)
                self.ready[ref.name] = ready
                inputs["state"] = ready
            value = self.builder.append("Parameter", inputs, {"name": ref.name}, {"value": spec},
                                        phase="source", replay=ReplayRule(False),
                                        traits=dict(control=True, parameter=True, alias=True))["value"]
            self.versions[ref.name, version] = value
        return self.versions[ref.name, version]


def _typed(value, tag=None):
    if isinstance(value, Extent):
        return tag in (None, "tuple", "count", "Extent")
    if isinstance(value, tuple):
        return tag in (None, "tuple") and all(_typed(item) for item in value)
    if type(value) not in (str, int, bool, float) or type(value) is float and not isfinite(value):
        return False
    if tag == "number":
        return type(value) in (int, float)
    if tag == "count":
        return type(value) is int and value >= 0
    return tag is None or type(value).__name__ == tag


class GraphBuilder:
    def __init__(self, registry=None):
        self.registry = registry or default_registry()
        self.path = "root"
        self.phase = "forward"
        self.calls = []
        self.refs = {}
        self.readers = defaultdict(list)
        self.aliases = {}
        self.contributions = defaultdict(list)
        self.gradients = {}
        self.metadata = {}
        self.gaps = []
        self.store = ParameterStore(self)
        self._elements = {}

    @contextmanager
    def module(self, path):
        previous = self.path
        self.path = path
        try:
            yield
        finally:
            self.path = previous

    def compose(self, name, module, inputs):
        """Expand a reusable Module at a named call site without adding a parent operation."""
        path = name if self.path == "root" else f"{self.path}.{name}"
        first = len(self.calls)
        with self.module(path):
            outputs = module.build(self, inputs)
        self.composition(path, [n.id.index for n in self.calls[first:] if n.phase == "forward"],
                         {k: v for k, v in inputs.items() if hasattr(v, "value_id")}, outputs)
        return outputs

    def composition(self, path, nodes, inputs, outputs):
        """Record an expanded region. Config ports may refer to [node index, output name]."""
        groups = self.metadata.setdefault("compositions", {})
        if not isinstance(path, str) or not path or path in groups:
            raise InputError("composition_path", path)
        members = set(nodes)
        if not members or any(type(i) is not int or not 0 <= i < len(self.calls)
                              or self.calls[i].phase != "forward" for i in members):
            raise InputError("composition_nodes", path)

        def ports(named):
            values = {}
            for key, ref in named.items():
                if isinstance(ref, (tuple, list)):
                    ref = self.refs[ValueId(NodeId(ref[0]), *ref[1:])]
                values[str(key)] = self._check(ref, f"{path}.{key}")
            return values

        reads, writes = ports(inputs), ports(outputs)
        parameters = {}
        for i in members:
            for _, ref in self.calls[i].inputs.items():
                if ref is None or ref.value_id.node.index in members:
                    continue
                parameter = isinstance(ref, TensorPlaceholder) and ref.spec.parameter
                if parameter:
                    parameters[parameter.name] = ref.value_id
                elif ref.value_id not in reads.values():
                    raise InputError("composition_input", path, ref.value_id)
        if (not writes or any(v.node.index in members for v in reads.values())
                or any(v.node.index not in members and v not in reads.values() for v in writes.values())):
            raise InputError("composition_output", path)
        parameters.update({name: parameters[owner] for name, owner in self.store.names.items()
                           if owner in parameters})
        ordered = tuple(sorted(members))
        groups[path] = dict(nodes=ordered, inputs=reads, outputs=writes, parameters=parameters,
                            effects=tuple(i for i in ordered if self.calls[i].has_effects))

    def source(self, name, spec, op="Input"):
        return self.append(op, (), {"name": name}, {"value": spec},
                           phase="source", replay=ReplayRule(False),
                           traits=dict(control=True, per_wave=True, alias=True, sp=True))["value"]

    def element(self, tensor, index):
        if (not isinstance(tensor, TensorPlaceholder) or tensor.spec.dtype not in
                ("int32", "int64", "uint32", "uint64") or type(index) is not int or
                not 0 <= index < prod(tensor.spec.shape)):
            raise InputError("scalar", "element")
        self._check(tensor, "element")
        key = tensor.value_id, index
        if key not in self._elements:
            scalar = ScalarRef(ValueId(NodeId(len(self.calls)), "value"), tensor.spec.dtype,
                               tensor.value_id, "device", index)
            self.append("Element", {"x": tensor}, {"index": index}, {"value": scalar},
                        traits=dict(alias=True))
            self.aliases[scalar.value_id] = tensor.value_id
            self._elements[key] = scalar
        return self._elements[key]

    def _check(self, ref, location):
        if self.refs.get(ref.value_id) is not ref:
            raise InputError("producer", location, ref.value_id)
        return ref.value_id

    def append(self, op, inputs, attrs, outputs, domain=None, work=None, replay=None,
               phase=None, forward=None, version=1, constraints=(), traits=None):
        """Register a leaf already inferred by a rule, VJP, or state transition."""
        nid = NodeId(len(self.calls))
        if not isinstance(inputs, InputPack):
            items = inputs.items() if isinstance(inputs, Mapping) else inputs
            inputs = InputPack(tuple((PortKey(k) if isinstance(k, str) else k, v) for k, v in items))
        dependencies = {key: self._check(ref, f"{op}.{key}")
                        for key, ref in inputs.items() if ref is not None}
        entries = []
        for key, spec in outputs.items():
            key = PortKey(key) if isinstance(key, str) else key
            vid = ValueId(nid, key.name, key.index)
            if isinstance(spec, TensorSpec):
                for dim in spec.shape:
                    if isinstance(dim, DimExpr):
                        for symbol in dim.symbols:
                            dependencies[PortKey("$shape", len(dependencies))] = self._check(symbol, "shape")
                ref = TensorPlaceholder(vid, spec)
            elif isinstance(spec, (ScalarRef, EffectRef)) and spec.value_id == vid:
                ref = spec
            else:
                raise InputError("output_spec", f"{op}.{key}")
            entries.append((key, ref))
        pack = OutputPack(entries)
        node = OpNode(nid, op, self.path, phase or self.phase, inputs, attrs, pack,
                      domain or WorkDomain({}), work or MathWork(), replay or ReplayRule(),
                      version, forward, constraints=constraints, traits=traits or {})
        self.calls.append(node)
        for key, value in dependencies.items():
            self.readers[value].append(Use(nid, key))
        for _, ref in entries:
            self.refs[ref.value_id] = ref
        return pack

    def _bind(self, op, schema, inputs):
        items = inputs.items() if isinstance(inputs, (Mapping, InputPack)) else inputs
        supplied = {}
        for key, value in items:
            name = key.name if isinstance(key, PortKey) else key
            if isinstance(key, PortKey) and key.index is not None:
                values = supplied.setdefault(name, [])
                if not isinstance(values, list) or len(values) != key.index:
                    raise InputError("duplicate_port", f"{op}.{key}")
                values.append(value)
            elif name in supplied:
                raise InputError("duplicate_port", f"{op}.{name}")
            else:
                supplied[name] = value
        for key in supplied.keys() - {p.name for p in schema.inputs}:
            raise InputError("extra_port", f"{op}.{key}")
        entries = []
        types = {"tensor": TensorPlaceholder, "scalar": ScalarRef, "effect": EffectRef}
        for port in schema.inputs:
            value = supplied.get(port.name)
            if port.many and value is not None and not isinstance(value, (list, tuple)):
                raise InputError("port_type", f"{op}.{port.name}")
            values = value if port.many and value is not None else (value,)
            if not values and not port.optional:
                raise InputError("missing_port", f"{op}.{port.name}")
            for i, ref in enumerate(values):
                key = PortKey(port.name, i if port.many else None)
                if ref is None and not port.optional:
                    raise InputError("missing_port", f"{op}.{key}")
                if ref is not None:
                    if not isinstance(ref, types[port.kind]):
                        raise InputError("port_type", f"{op}.{key}")
                    self._check(ref, f"{op}.{key}")
                entries.append((key, ref))
        return InputPack(entries)

    def apply(self, op_key, inputs, attrs=None, *, precision=None, role=None):
        """Apply an operator, optionally overriding precision by training direction."""
        if role is not None and (not isinstance(role, str) or not role or "*" in role):
            raise InputError("precision_role", self.path, role)
        if precision is not None:
            PrecisionCompiler({"default": precision})
        definition = resolve_at(self.registry, op_key, self.path)
        op = op_key if isinstance(op_key, str) else op_key[0]
        schema = definition.schema()
        pack = self._bind(op, schema, inputs)
        attrs = dict(attrs or {})
        for key, value in attrs.items():
            if key not in schema.attrs or not _typed(value, schema.attrs[key]):
                raise InputError("attribute", f"{op}.{key}", type(value).__name__)
        attrs = freeze(attrs)
        specs = InputPack(tuple((k, v.spec if isinstance(v, TensorPlaceholder) else v)
                                for k, v in pack.items()))
        inference = definition.infer(specs, attrs)
        if set(inference.outputs) != {p.name for p in schema.outputs}:
            raise InputError("output_ports", op, tuple(inference.outputs))
        outputs = {p.name: inference.outputs[p.name] for p in schema.outputs}
        for p in schema.outputs:
            spec = outputs[p.name]
            if p.kind == "tensor" and (not isinstance(spec, TensorSpec) or
                                       (spec.differentiable and not p.differentiable)):
                raise InputError("output_type", f"{op}.{p.name}")
        traits = dict(definition.traits, writes=schema.writes) if schema.writes else definition.traits
        pack_out = self.append(op, pack, attrs, outputs, inference.domain,
                               definition.work(inference.domain, attrs), version=definition.version,
                               constraints=inference.constraints, traits=traits)
        self.calls[-1] = replace(self.calls[-1], replay=definition.replay_rule(self.calls[-1]))
        if precision is not None:
            self.metadata.setdefault("precision_instances", {})[self.calls[-1].id] = freeze(precision)
        if role:
            self.metadata.setdefault("precision_roles", {})[self.calls[-1].id] = f"{self.path}.{role}"
        for new, base in (inference.aliases or {}).items():
            self.aliases[pack_out[new].value_id] = pack[base].value_id
        return pack_out

    def effect(self, op, inputs, state, version, attrs=None, work=None, phase=None, **traits):
        out = EffectRef(state, version, ValueId(NodeId(len(self.calls)), "done"))
        return self.append(op, inputs, attrs or {}, {"done": out}, work=work, phase=phase,
                           replay=ReplayRule(False, (), (state,)), traits=traits)["done"]

    def pending(self, reason, location, required=None):
        self.gaps.append(Failure("PENDING", reason, location, required=required))

    def freeze(self):
        values = ValueTable(self.refs, self.readers, self.aliases)
        return TrainingGraph(self.calls, values, self.store.parameters, self.contributions,
                             self.gradients, self.gaps, self.metadata, {})


class GradContext:
    def __init__(self, builder, call):
        self.builder = builder
        self.call = call
        self.attrs = call.attrs
        self.reads = set()

    def has(self, key):
        return self.call.inputs.get(key) is not None

    def spec(self, key):
        return self.call.inputs[key].spec

    def primal(self, key):
        value = self.call.inputs[key]
        self.reads.add(value.value_id)
        return value

    def result(self, key):
        value = self.call.outputs[key]
        self.reads.add(value.value_id)
        return value

    def emit(self, op_key, inputs, attrs=None):
        return self.builder.apply(op_key, inputs, attrs)

    def grad(self, key, op, inputs, work, attrs=None, domain=None, **traits):
        output = self.spec(key).gradient()
        grad = self.builder.append(op, inputs, attrs or {}, {"grad": output},
                                   domain or self.call.domain, work, forward=self.call.id, traits=traits)["grad"]
        meta = self.builder.metadata
        phase = traits.get("direction", "dw" if self.spec(key).parameter else "dx")
        meta.setdefault("precision_gradients", {})[grad.value_id.node] = phase
        return grad


class GradBuilder:
    def _merge(self, builder, ref):
        vid = ref.value_id
        parts = [c.gradient for c in builder.contributions[vid] if not isinstance(c.gradient, Zero)]
        if len(parts) == 1:
            return parts[0]
        spec = ref.spec.gradient()
        if not parts:
            return builder.append("Zero", (), {}, {"grad": spec})["grad"]
        entries = [(PortKey("terms", i), term) for i, term in enumerate(parts)]
        additions = prod(spec.shape) * (len(parts) - 1)
        return builder.append("GradSum", entries, {}, {"grad": spec},
                              work=MathWork(counts={"add": additions}),
                              traits=dict(reduction=True, static_output=True))["grad"]

    def build(self, builder, loss, seed=None):
        builder._check(loss, "loss")
        if not isinstance(loss, TensorPlaceholder):
            raise InputError("port_type", "loss")
        calls = tuple(builder.calls)
        builder.phase = "backward"
        if seed is None:
            seed = builder.source("upstream", loss.spec.gradient())
        builder._check(seed, "upstream")
        if seed.spec != loss.spec.gradient():
            raise InputError("gradient_spec", "upstream", seed.spec, loss.spec.gradient())
        builder.gradients[loss.value_id] = seed
        for node in reversed(calls):
            with builder.module(node.module):
                upstream = {}
                for key, ref in node.outputs.items():
                    if ref.value_id in builder.contributions:
                        builder.gradients[ref.value_id] = self._merge(builder, ref)
                    if ref.value_id in builder.gradients:
                        upstream[key] = builder.gradients[ref.value_id]
                if not upstream or node.phase == "source":
                    continue
                op = resolve_at(builder.registry, node.key, node.module)
                differentiable = {p.name for p in op.schema().inputs if p.differentiable}
                requested = tuple(key for key, ref in node.inputs.items()
                                  if key.name in differentiable and isinstance(ref, TensorPlaceholder)
                                  and ref.spec.differentiable)
                if not requested:
                    continue
                builder.calls[node.id.index] = replace(node, requested=requested)
                ctx = GradContext(builder, node)
                location = f"{node.module}.{node.op}"
                if not callable(getattr(op, "vjp", None)):
                    builder.pending("missing_vjp", f"{location}.{requested[0]}", node.id)
                    continue
                grads = op.vjp(ctx, OutputPack(tuple(upstream.items())), requested)
                if not isinstance(grads, GradMap) or grads.entries.keys() - set(requested):
                    raise InputError("gradient_port", location)
                for key in requested:
                    if key not in grads.entries:
                        builder.pending("missing_vjp", f"{location}.{key}", node.id)
                        continue
                    grad = grads.entries[key]
                    source = node.inputs[key]
                    if not isinstance(grad, (TensorPlaceholder, Zero)) or grad.spec != source.spec.gradient():
                        raise InputError("gradient_spec", f"{location}.{key}")
                    if isinstance(grad, TensorPlaceholder):
                        builder._check(grad, "gradient")
                    builder.contributions[source.value_id].append(Contribution(node.id, key, grad))
        return freeze(builder.gradients)
