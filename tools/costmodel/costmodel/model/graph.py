"""Logical graph. References identify immutable values, never physical allocations."""
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite, prod
from typing import Optional

from ..common.contracts import InputError, NodeId, Record, ValueId, count, freeze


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


class Module(ABC):
    def __init__(self, path="root"):
        self.path = path

    @abstractmethod
    def build(self, builder, inputs):
        pass
