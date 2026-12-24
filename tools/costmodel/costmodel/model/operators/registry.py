"""Versioned semantic definitions shared by all model architectures."""
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ...common.contracts import InputError
from ..graph import GradMap, ReplayRule


class OpDef(ABC):
    __snapshot_module__ = "costmodel.graph"
    __slots__ = ()
    version = 1

    def __init_subclass__(cls):
        super().__init_subclass__()
        # Built-in definitions share the original namespace in saved task manifests.
        if cls.__module__.startswith(__package__ + "."):
            cls.__snapshot_module__ = "costmodel.ops"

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

    __snapshot_module__ = "costmodel.graph"

    def __init__(self, key):
        super().__init__("unknown_op", str(key), required=key)
        self.key = key
        self.location = key[0]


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
