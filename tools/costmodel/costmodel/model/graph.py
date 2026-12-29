"""Logical graph. References identify immutable values, never physical allocations."""
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from math import prod
from operator import attrgetter
import re
from types import MappingProxyType
from typing import Optional
from ..common.contracts import FrozenRecord, InputError, NodeId, ValueId, count, freeze, readiness, record_digest, validate


class Extent(FrozenRecord):
    """Global row count or expression with no workload value until binding."""
    name: str
    args: tuple = ()

    def __mul__(self, other):
        return self if other == 1 else Extent("mul", (self, other))

    __rmul__ = __mul__

    def __add__(self, other):
        return self if other == 0 else Extent("add", (self, other))

    __radd__ = __add__

    def __sub__(self, other):
        return Extent("sub", (self, other))

    def __rsub__(self, other):
        return Extent("sub", (other, self))


def predecessors(size):
    return Extent("predecessors", (size,)) if isinstance(size, Extent) else max(0, size - 1)


class ParameterRef(FrozenRecord):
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
        validate(isinstance(self.name, str) and self.name and self.dtype and type(self.frozen) is bool
                 and (self.shared is None or isinstance(self.shared, str) and self.shared), "parameter", self.name)


class ScalarRef(FrozenRecord):
    value_id: ValueId
    dtype: str
    source: ValueId
    memory: str
    index: int


class EffectRef(FrozenRecord):
    state: str
    version: int
    value_id: ValueId


class DimExpr(FrozenRecord):
    symbols: tuple
    lower: int = 0
    upper: Optional[int] = None
    factor: int = 1

    def __post_init__(self):
        super().__post_init__()
        validate(self.symbols and all(isinstance(v, ScalarRef) for v in self.symbols), "scalar", "shape")
        validate(self.upper is None or self.lower <= self.upper, "range", "shape")

    def evaluate(self, bindings):
        value = self.factor * sum(count(bindings[ref]) for ref in self.symbols)
        validate(self.lower <= value and (self.upper is None or value <= self.upper),
                 "range", "shape", value, (self.lower, self.upper))
        return value


class TensorSpec(FrozenRecord):
    shape: tuple
    dtype: str = "BF16"
    differentiable: bool = True
    axes: tuple = ()
    parameter: Optional[ParameterRef] = None
    version: int = 0

    def __post_init__(self):
        super().__post_init__()
        for dim in self.shape:
            validate(isinstance(dim, (DimExpr, Extent)) or type(dim) is int and dim >= 0, "dimension", "shape", dim)
        validate(not self.axes or len(self.axes) == len(self.shape), "axes", "shape", self.axes, self.shape)
        validate(self.dtype and type(self.differentiable) is bool, "spec", "tensor")
        if self.differentiable and self.dtype.startswith(("int", "uint", "bool")):
            raise InputError("discrete_gradient", "tensor", self.dtype)

    def gradient(self):
        return replace(self, parameter=None, differentiable=False)


class TensorPlaceholder(FrozenRecord):
    value_id: ValueId
    spec: TensorSpec


class PortKey(FrozenRecord):
    name: str
    index: Optional[int] = None

    def __str__(self):
        return self.name if self.index is None else f"{self.name}[{self.index}]"


class InputPack(FrozenRecord):
    entries: tuple

    def __post_init__(self):
        super().__post_init__()
        if len(self.entries) > 1:
            validate(len({k for k, _ in self.entries}) == len(self.entries), "duplicate_port", "pack")

    @cached_property
    def _index(self):
        return MappingProxyType(dict(self.entries))

    def __getitem__(self, key):
        return self._index[PortKey(key) if isinstance(key, str) else key]

    def items(self):
        return iter(self.entries)

    def specs(self):
        return InputPack(tuple((k, v.spec if v else None) for k, v in self.entries))

    def parameters(self):
        return tuple(v for _,v in self.entries if hasattr(v,"spec") and v.spec.parameter)

    def get(self, key, default=None):
        return self._index.get(PortKey(key) if isinstance(key, str) else key, default)


@dataclass(frozen=True)
class OutputPack(InputPack):
    pass


class WorkDomain(FrozenRecord):
    dims: Mapping

    def __getitem__(self, name):
        return self.dims[name]


class MathWork(FrozenRecord):
    flops: object = 0
    counts: Optional[Mapping] = None
    expression: str = "0"

    def __post_init__(self):
        super().__post_init__()
        if self.counts is None:
            object.__setattr__(self, "counts", freeze({}))
        for v in (self.flops, *self.counts.values()):
            if not isinstance(v, Extent):
                count(v)


class ReplayRule(FrozenRecord):
    allowed: bool = True
    restore: tuple = ()
    suppress: tuple = ()


class OpNode(FrozenRecord):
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
    traits: Mapping = field(default_factory=dict)

    key = property(attrgetter("op", "version"))

    @property
    def layer(self):
        if "layer" in self.attrs:
            return self.attrs["layer"]
        match = re.search(r"(?:^|\.)(?:layer|projection)\.(\d+)", self.module)
        if match:
            return int(match.group(1))
        routed = any(self.traits.get(key) for key in ("router", "route_port", "grouped"))
        return 0 if routed else None

    @property
    def has_effects(self):
        return bool(self.traits.get("writes")) or self.replay != ReplayRule()


class Use(FrozenRecord):
    node: NodeId
    port: PortKey


@dataclass(frozen=True)
class Contribution(Use):
    gradient: object


class ValueTable(FrozenRecord):
    refs: Mapping
    readers: Mapping
    aliases: Mapping

    def __getitem__(self, value_id):
        return self.refs[value_id]


class Graph(FrozenRecord):
    calls: tuple
    values: ValueTable
    parameters: Mapping
    contributions_by_value: Mapping
    gradients: Mapping
    gaps: tuple
    metadata: Mapping
    attempts: Mapping
    schema: str = "D02.v1"

    @cached_property
    def fingerprint(self):
        try:
            from _lazyinfra_costmodel import training_digest
        except ImportError:
            return record_digest(self)
        return training_digest(self)

    status = property(readiness)

    @cached_property
    def routers(self):
        """The logical workload supplies one routing table per routed layer."""
        result = {}
        for node in self.calls:
            if node.traits.get("router"):
                layer = node.layer
                shape = node.domain["e"], node.domain["k"]
                expected = result.setdefault(layer, shape)
                validate(expected == shape, "routing_conflict", node.module, shape, expected)
        return freeze(result)

    def producer(self, value_id):
        return self.calls[self.values[value_id].value_id.node.index]

    def uses(self, value_id):
        return self.values.readers.get(value_id, ())

    def contributions(self, value_id):
        return self.contributions_by_value.get(value_id, ())

    def at(self, sequence=0, attempt=0):
        if (sequence, attempt) == (0, 0):
            return self
        return self.attempts[sequence, attempt]

    @property
    def effective_flops(self):
        if "effective_flops" in self.metadata:
            return self.metadata["effective_flops"]
        return sum(n.work.flops for n in self.calls if n.phase in ("forward", "backward"))

    @property
    def work(self):
        return freeze({"parameters": sum(prod(p.shape) for p in self.parameters.values()),
                       "effective_flops": self.effective_flops, "complete": not self.gaps,
                       "tokens": self.metadata.get("tokens")})


class LogicalLayer(FrozenRecord):
    id: NodeId
    module: str
    op: str
    attrs: Mapping
    inputs: InputPack
    outputs: OutputPack


class TrainingGraph(FrozenRecord):
    """Structural trace only. Port references identify edges and shared weights."""
    __snapshot_module__ = "costmodel.trace"
    calls: tuple
    parameters: Mapping
    aliases: Mapping
    objective: ValueId
    schema: str = "TrainingGraph.v1"

    @classmethod
    def trace(cls, calls, parameters, aliases, objective):
        layers = tuple(LogicalLayer(n.id, n.module, n.op, n.attrs, n.inputs, n.outputs)
                       for n in calls if n.phase in ("source", "forward") and n.id.index <= objective.node.index)
        identities = {n.id for n in layers}
        for layer in layers:
            for port, source in layer.inputs.items():
                if source is not None:
                    validate(source.value_id.node in identities, "producer", f"{layer.module}.{port}")
        edges = {k: v for k, v in aliases.items() if k.node in identities and v.node in identities}
        return cls(layers, parameters, edges, objective)

    @cached_property
    def fingerprint(self):
        return record_digest(self)


class ModelTemplate(Graph):
    """Portable D02 rule bundle, including symbolic VJPs for historical consumers."""
    __snapshot_name__ = "TrainingGraph"

    @cached_property
    def logical_graph(self):
        if "tensors" in self.metadata or "objective" not in self.metadata:
            # Archived execution-only bundles lack structural layer declarations.
            return None
        return TrainingGraph.trace(self.calls, self.parameters, self.values.aliases, self.metadata["objective"])


class ExecutionGraph(Graph):
    """Plan-local graph with bound shapes, policies and execution metadata."""

    @cached_property
    def fingerprint(self):
        # Legacy sample-based schedules include the original D02 wire name in
        # their lock. Preserve the name in the digest only, never in the IR.
        if "input_key" in self.metadata:
            return record_digest(self, wire_type=ModelTemplate)
        return super().fingerprint
