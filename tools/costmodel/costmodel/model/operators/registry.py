"""Versioned semantic definitions shared by all model architectures."""
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ...common.contracts import Failure, InputError, digest, freeze
from ..graph import GradMap, ReplayRule


class OpDef(ABC):
    __snapshot_module__ = "costmodel.graph"
    __slots__ = ()
    version = 1
    traits = MappingProxyType({})

    def __init_subclass__(cls):
        super().__init_subclass__()
        cls.traits = freeze(cls.traits)
        # Built-in definitions share the original namespace in saved task manifests.
        if cls.__module__.startswith(__package__ + "."):
            cls.__snapshot_module__ = "costmodel.ops"

    def __setattr__(self, name, value):
        raise TypeError("operator definitions are read-only")

    @property
    def rule_family(self):
        # A derived implementation must opt in again, including any configuration
        # that affects physical compatibility in its own declaration.
        return vars(type(self)).get("compatible_rules")

    @property
    def capabilities(self):
        return digest((self.version, self.rule_family, self.schema(), self.traits))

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


class BuiltinOp(OpDef):
    """Built-in signatures are immutable and shared by all calls."""
    def schema(self):
        return self.signature


class MissingOperation(InputError):
    """A valid, unresolved semantic key. The analyzer can retain a partial graph."""

    __snapshot_module__ = "costmodel.graph"

    def __init__(self, key, location=None):
        super().__init__("unknown_op", str(key), required=key)
        self.key = key
        self.location = location or key[0]
        if location:
            self.failure = Failure("PENDING", "missing_semantics", location, required=key)


def resolve_at(registry, key, module):
    try:
        return registry.resolve(key)
    except MissingOperation as error:
        raise MissingOperation(error.key, f"{module}.{error.key[0]}") from error


@dataclass(frozen=True)
class OpRegistry:
    __snapshot_module__ = "costmodel.graph"
    definitions: Mapping

    def __post_init__(self):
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
