"""Versioned semantic definitions shared by all model architectures."""
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from ...common.contracts import Failure, InputError, digest, freeze


class OpDef(ABC):
    __snapshot_module__ = "costmodel.graph"
    __slots__ = ()
    version = 1
    traits = MappingProxyType({})
    check_bound = False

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
        return digest((self.version, self.rule_family, self.traits))

    def template_work(self, domain, attrs):
        """Keep unresolved conditions symbolic until the workload supplies concrete dimensions."""
        return self.work(domain, attrs)

    @abstractmethod
    def work(self, domain, attrs):
        pass


class MissingOperation(InputError):
    """A valid, unresolved semantic key. The analyzer can retain a partial graph."""

    __snapshot_module__ = "costmodel.graph"

    def __init__(self, key, location=None):
        super().__init__("unknown_op", str(key), required=key)
        self.key = key
        self.location = location or key[0]
        if location:
            self.failure = Failure("PENDING", "missing_semantics", location, required=key)


@dataclass(frozen=True)
class OpRegistry:
    __snapshot_module__ = "costmodel.graph"
    definitions: Mapping

    @staticmethod
    def _key(name, version=1):
        key = (name, version) if isinstance(name, str) else name
        if (not isinstance(key, tuple) or len(key) != 2 or not isinstance(key[0], str) or
                not key[0] or type(key[1]) is not int or key[1] < 0):
            raise InputError("op_key", "registry", repr(key), "(name, nonnegative version)")
        return key

    def __post_init__(self):
        entries = {}
        for key, op in self.definitions.items():
            if not isinstance(op, OpDef):
                raise InputError("definition", str(key))
            versioned = self._key(key, op.version)
            if versioned in entries or type(op.version) is not int or versioned[1] != op.version:
                raise InputError("op_version", str(key))
            entries[versioned] = op
        object.__setattr__(self, "definitions", MappingProxyType(entries))

    def resolve(self, op_key, module=None):
        key = self._key(op_key)
        if key not in self.definitions:
            raise MissingOperation(key, f"{module}.{key[0]}" if module else None)
        return self.definitions[key]
