"""Logical graph. References identify immutable values, never physical allocations."""
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from math import prod
from operator import attrgetter
import re
from typing import Optional

from ..common.contracts import InputError, NodeId, Record, ValueId, count, digest, freeze, readiness


@dataclass(frozen=True)
class Extent(Record):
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


def predecessors(size):
    return Extent("predecessors", (size,)) if isinstance(size, Extent) else max(0, size - 1)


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
            if not isinstance(dim, (DimExpr, Extent)) and (type(dim) is not int or dim < 0):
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
        return dict(self.entries).get(PortKey(key) if isinstance(key, str) else key, default)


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


@dataclass(frozen=True)
class Use(Record):
    node: NodeId
    port: PortKey


@dataclass(frozen=True)
class Contribution(Use):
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

    fingerprint = cached_property(digest)
    status = property(readiness)

    @cached_property
    def routers(self):
        """The logical workload supplies one routing table per routed layer."""
        result = {}
        for node in self.calls:
            if node.traits.get("router"):
                layer = node.layer
                shape = node.domain["e"], node.domain["k"]
                if result.setdefault(layer, shape) != shape:
                    raise InputError("routing_conflict", node.module, shape, result[layer])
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


class Module(ABC):
    def __init__(self, path="root"):
        self.path = path

    @abstractmethod
    def build(self, builder, inputs):
        pass
