"""Logical graph. References identify immutable values, never physical allocations."""
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import isfinite, prod
from typing import Optional

from .contracts import Failure, InputError, NodeId, Record, ValueId, count, freeze


@dataclass(frozen=True)
class ParameterRef(Record):
    name: str
    shape: tuple
    dtype: str = "BF16"
    frozen: bool = False
    group: str = "default"
    category: str = "ordinary"
    shared: Optional[str] = None

    def __post_init__(self):
        super().__post_init__()
        for size in self.shape:
            count(size)
        if not self.name or not self.dtype or type(self.frozen) is not bool:
            raise InputError("parameter", self.name)


@dataclass(frozen=True)
class ScalarRef(Record):
    value_id: ValueId
    dtype: str
    source: ValueId
    memory: str
    index: int


@dataclass(frozen=True)
class EffectRef(Record):
    state: str
    version: int
    value_id: ValueId


@dataclass(frozen=True)
class DimExpr(Record):
    symbols: tuple
    lower: int = 0
    upper: Optional[int] = None
    factor: int = 1

    def __post_init__(self):
        super().__post_init__()
        if not self.symbols or not all(isinstance(v, ScalarRef) for v in self.symbols):
            raise InputError("scalar", "shape")
        if self.upper is not None and self.lower > self.upper:
            raise InputError("range", "shape")

    def evaluate(self, bindings):
        value = self.factor * sum(count(bindings[ref]) for ref in self.symbols)
        if value < self.lower or (self.upper is not None and value > self.upper):
            raise InputError("range", "shape", value, (self.lower, self.upper))
        return value


@dataclass(frozen=True)
class TensorSpec(Record):
    shape: tuple
    dtype: str = "BF16"
    differentiable: bool = True
    axes: tuple = ()
    parameter: Optional[ParameterRef] = None
    version: int = 0

    def __post_init__(self):
        super().__post_init__()
        for dim in self.shape:
            if not isinstance(dim, DimExpr) and (type(dim) is not int or dim < 0):
                raise InputError("dimension", "shape", dim)
        if self.axes and len(self.axes) != len(self.shape):
            raise InputError("axes", "shape", self.axes, self.shape)
        if not self.dtype or type(self.differentiable) is not bool:
            raise InputError("spec", "tensor")
        if self.differentiable and self.dtype.startswith(("int", "uint", "bool")):
            raise InputError("discrete_gradient", "tensor", self.dtype)

    def gradient(self):
        return replace(self, parameter=None, differentiable=False)


@dataclass(frozen=True)
class TensorPlaceholder(Record):
    value_id: ValueId
    spec: TensorSpec


@dataclass(frozen=True)
class PortKey(Record):
    name: str
    index: Optional[int] = None

    def __str__(self):
        return self.name if self.index is None else f"{self.name}[{self.index}]"


@dataclass(frozen=True)
class Port(Record):
    name: str
    kind: str = "tensor"
    differentiable: bool = True
    optional: bool = False
    many: bool = False


@dataclass(frozen=True)
class InputPack(Record):
    entries: tuple

    def __getitem__(self, key):
        return dict(self.entries)[PortKey(key) if isinstance(key, str) else key]

    def items(self):
        return iter(self.entries)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


@dataclass(frozen=True)
class OutputPack(InputPack):
    pass


@dataclass(frozen=True)
class OpSchema(Record):
    inputs: tuple
    outputs: tuple
    attrs: Mapping
    writes: tuple = ()


@dataclass(frozen=True)
class WorkDomain(Record):
    dims: Mapping

    def __getitem__(self, name):
        return self.dims[name]


@dataclass(frozen=True)
class MathWork(Record):
    flops: int = 0
    counts: Optional[Mapping] = None
    expression: str = "0"

    def __post_init__(self):
        super().__post_init__()
        if self.counts is None:
            object.__setattr__(self, "counts", freeze({}))
        for v in self.counts.values():
            count(v)


@dataclass(frozen=True)
class Inference(Record):
    outputs: Mapping
    domain: WorkDomain
    aliases: Optional[Mapping] = None
    constraints: tuple = ()


@dataclass(frozen=True)
class ReplayRule(Record):
    allowed: bool = True
    restore: tuple = ()
    suppress: tuple = ()


@dataclass(frozen=True)
class GradMap(Record):
    entries: Mapping


@dataclass(frozen=True)
class Zero(Record):
    spec: TensorSpec


@dataclass(frozen=True)
class Attr(Record):
    value: object

    def __post_init__(self):
        if isinstance(self.value, tuple):
            for item in self.value:
                Attr(item)
        elif type(self.value) not in (str, int, bool) and not (
                type(self.value) is float and isfinite(self.value)):
            raise InputError("attribute", "attr", type(self.value).__name__)


class OpDef(ABC):
    __slots__ = ()
    version = 1

    def __setattr__(self, name, value):
        raise TypeError("operator definitions are read-only")

    @abstractmethod
    def schema(self):
        pass

    @abstractmethod
    def infer(self, specs, attrs):
        pass

    @abstractmethod
    def work(self, domain, attrs):
        pass

    def vjp(self, ctx, output_grads, requested):
        return GradMap({})

    def replay_rule(self, call):
        return ReplayRule(not self.schema().writes)


class MissingOperation(InputError):
    """A valid, unresolved semantic key. The analyzer can retain a partial graph."""

    def __init__(self, key):
        super().__init__("unknown_op", str(key), required=key)
        self.key = key
        self.location = key[0]


@dataclass(frozen=True)
class OpRegistry:
    definitions: Mapping

    def __post_init__(self):
        from types import MappingProxyType
        entries = {}
        for key, op in self.definitions.items():
            if not isinstance(op, OpDef):
                raise InputError("definition", str(key))
            versioned = (key, op.version) if isinstance(key, str) else key
            if versioned in entries or versioned[1] != op.version:
                raise InputError("op_version", str(key))
            entries[versioned] = op
        object.__setattr__(self, "definitions", MappingProxyType(entries))

    def resolve(self, op_key):
        key = (op_key, 1) if isinstance(op_key, str) else op_key
        if (not isinstance(key, tuple) or len(key) != 2 or not isinstance(key[0], str) or
                not key[0] or type(key[1]) is not int or key[1] < 0):
            raise InputError("op_key", "registry", repr(key), "(name, nonnegative version)")
        if key not in self.definitions:
            raise MissingOperation(key)
        return self.definitions[key]


@dataclass(frozen=True)
class OpNode(Record):
    id: NodeId
    op: str
    module: str
    phase: str
    inputs: InputPack
    attrs: Mapping
    outputs: OutputPack
    domain: WorkDomain
    work: MathWork
    replay: ReplayRule
    version: int = 1
    forward: Optional[NodeId] = None
    requested: tuple = ()
    constraints: tuple = ()

    @property
    def key(self):
        return self.op, self.version


@dataclass(frozen=True)
class Use(Record):
    node: NodeId
    port: PortKey


@dataclass(frozen=True)
class Contribution(Record):
    node: NodeId
    port: PortKey
    gradient: object


@dataclass(frozen=True)
class ValueTable(Record):
    refs: Mapping
    readers: Mapping
    aliases: Mapping

    def __getitem__(self, value_id):
        return self.refs[value_id]


@dataclass(frozen=True)
class TrainingGraph(Record):
    calls: tuple
    values: ValueTable
    parameters: Mapping
    contributions_by_value: Mapping
    gradients: Mapping
    gaps: tuple
    metadata: Mapping
    attempts: Mapping
    schema: str = "D02.v1"

    def producer(self, value_id):
        return self.calls[self.values[value_id].value_id.node.index]

    def uses(self, value_id):
        return self.values.readers.get(value_id, ())

    def contributions(self, value_id):
        return self.contributions_by_value.get(value_id, ())

    def nodes(self, module_path=""):
        if not module_path:
            return self.calls
        return tuple(n for n in self.calls if n.module == module_path or
                     n.module.startswith(module_path + "."))

    def at(self, sequence=0, attempt=0):
        if (sequence, attempt) == (0, 0):
            return self
        return self.attempts[sequence, attempt]

    @property
    def status(self):
        return "PENDING" if self.gaps else "READY"

    @property
    def effective_flops(self):
        return sum(n.work.flops for n in self.calls if n.phase in ("forward", "backward"))

    @property
    def work(self):
        return freeze({"parameters": sum(prod(p.shape) for p in self.parameters.values()),
                       "effective_flops": self.effective_flops, "complete": not self.gaps,
                       "tokens": self.metadata.get("tokens")})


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
                                        phase="source", replay=ReplayRule(False))["value"]
            self.versions[ref.name, version] = value
        return self.versions[ref.name, version]


def _typed(value, tag):
    if tag == "number":
        return type(value) in (int, float)
    if tag == "count":
        return type(value) is int and value >= 0
    return type(value).__name__ == tag


class GraphBuilder:
    def __init__(self, registry=None):
        if registry is None:
            from .ops import default_registry
            registry = default_registry()
        self.registry = registry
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

    def source(self, name, spec, op="Input"):
        return self.append(op, (), {"name": name}, {"value": spec},
                           phase="source", replay=ReplayRule(False))["value"]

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
            self.append("Element", {"x": tensor}, {"index": index}, {"value": scalar})
            self.aliases[scalar.value_id] = tensor.value_id
            self._elements[key] = scalar
        return self._elements[key]

    def _check(self, ref, location):
        if self.refs.get(ref.value_id) is not ref:
            raise InputError("producer", location, ref.value_id)

    def append(self, op, inputs, attrs, outputs, domain=None, work=None, replay=None,
               phase=None, forward=None, version=1, constraints=()):
        """Register a leaf already inferred by a rule, VJP, or state transition."""
        nid = NodeId(len(self.calls))
        if not isinstance(inputs, InputPack):
            items = inputs.items() if isinstance(inputs, Mapping) else inputs
            inputs = InputPack(tuple((PortKey(k) if isinstance(k, str) else k, v) for k, v in items))
        dependencies = {}
        for key, ref in inputs.items():
            if ref is not None:
                self._check(ref, f"{op}.{key}")
                dependencies[key] = ref.value_id
        entries = []
        for key, spec in outputs.items():
            key = PortKey(key) if isinstance(key, str) else key
            vid = ValueId(nid, key.name, key.index)
            if isinstance(spec, TensorSpec):
                for dim in spec.shape:
                    if isinstance(dim, DimExpr):
                        for symbol in dim.symbols:
                            self._check(symbol, "shape")
                            dependencies[PortKey("$shape", len(dependencies))] = symbol.value_id
                ref = TensorPlaceholder(vid, spec)
            elif isinstance(spec, (ScalarRef, EffectRef)) and spec.value_id == vid:
                ref = spec
            else:
                raise InputError("output_spec", f"{op}.{key}")
            entries.append((key, ref))
        pack = OutputPack(entries)
        node = OpNode(nid, op, self.path, phase or self.phase, inputs, attrs, pack,
                      domain or WorkDomain({}), work or MathWork(), replay or ReplayRule(),
                      version, forward, constraints=constraints)
        self.calls.append(node)
        for key, value in dependencies.items():
            self.readers[value].append(Use(nid, key))
        for _, ref in entries:
            self.refs[ref.value_id] = ref
        return pack

    def _bind(self, op, schema, inputs):
        if isinstance(inputs, InputPack):
            items = inputs.entries
        else:
            items = inputs.items() if isinstance(inputs, Mapping) else inputs
        supplied = {}
        ports = {p.name: p for p in schema.inputs}
        for key, value in items:
            if isinstance(key, PortKey):
                if key.index is not None:
                    values = supplied.setdefault(key.name, [])
                    if not isinstance(values, list) or len(values) != key.index:
                        raise InputError("duplicate_port", f"{op}.{key}")
                    values.append(value)
                    continue
                key = key.name
            if key in supplied:
                raise InputError("duplicate_port", f"{op}.{key}")
            supplied[key] = value
        for key in supplied.keys() - ports.keys():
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

    def apply(self, op_key, inputs, attrs=None):
        try:
            definition = self.registry.resolve(op_key)
        except MissingOperation as exc:
            exc.location = f"{self.path}.{exc.key[0]}"
            raise
        op = op_key if isinstance(op_key, str) else op_key[0]
        schema = definition.schema()
        pack = self._bind(op, schema, inputs)
        attrs = dict(attrs or {})
        for key, value in attrs.items():
            if key not in schema.attrs or not _typed(value, schema.attrs[key]):
                raise InputError("attribute", f"{op}.{key}", type(value).__name__)
            Attr(value)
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
        pack_out = self.append(op, pack, attrs, outputs, inference.domain,
                               definition.work(inference.domain, attrs), version=definition.version,
                               constraints=inference.constraints)
        self.calls[-1] = replace(self.calls[-1], replay=definition.replay_rule(self.calls[-1]))
        for new, base in (inference.aliases or {}).items():
            self.aliases[pack_out[new].value_id] = pack[base].value_id
        return pack_out

    def effect(self, op, inputs, state, version, attrs=None, work=None, phase=None):
        out = EffectRef(state, version, ValueId(NodeId(len(self.calls)), "done"))
        return self.append(op, inputs, attrs or {}, {"done": out}, work=work, phase=phase,
                           replay=ReplayRule(False, (), (state,)))["done"]

    def pending(self, reason, location, required=None):
        self.gaps.append(Failure("PENDING", reason, location, required=required))

    def freeze(self):
        values = ValueTable(self.refs, self.readers, self.aliases)
        return TrainingGraph(self.calls, values, self.store.parameters, self.contributions,
                             self.gradients, self.gaps, self.metadata, {})


class Module(ABC):
    def __init__(self, path="root"):
        self.path = path

    @abstractmethod
    def build(self, builder, inputs):
        pass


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

    def grad(self, key, op, inputs, work, attrs=None, domain=None):
        output = self.spec(key).gradient()
        return self.builder.append(op, inputs, attrs or {}, {"grad": output},
                                   domain or self.call.domain, work, forward=self.call.id)["grad"]


class GradBuilder:
    def _merge(self, builder, ref):
        vid = ref.value_id
        parts = [c.gradient for c in builder.contributions[vid] if not isinstance(c.gradient, Zero)]
        if len(parts) == 1:
            grad = parts[0]
        else:
            spec = ref.spec.gradient()
            if parts:
                entries = [(PortKey("terms", i), term) for i, term in enumerate(parts)]
                additions = prod(spec.shape) * (len(parts) - 1)
                grad = builder.append("GradSum", entries, {}, {"grad": spec},
                                      work=MathWork(counts={"add": additions}))["grad"]
            else:
                grad = builder.append("Zero", (), {}, {"grad": spec})["grad"]
        builder.gradients[vid] = grad
        return grad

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
                        upstream[key] = self._merge(builder, ref)
                    elif ref.value_id in builder.gradients:
                        upstream[key] = builder.gradients[ref.value_id]
                if not upstream or node.phase == "source":
                    continue
                op = builder.registry.resolve(node.key)
                differentiable = {p.name for p in op.schema().inputs if p.differentiable}
                requested = tuple(key for key, ref in node.inputs.items()
                                  if key.name in differentiable and isinstance(ref, TensorPlaceholder)
                                  and ref.spec.differentiable)
                if not requested:
                    continue
                builder.calls[node.id.index] = replace(node, requested=requested)
                ctx = GradContext(builder, node)
                grads = op.vjp(ctx, OutputPack(tuple(upstream.items())), requested)
                location = f"{node.module}.{node.op}"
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
