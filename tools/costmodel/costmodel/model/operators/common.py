"""Shared contracts for logical operator expansion and local work."""
from collections.abc import Mapping

from ...common.contracts import FrozenRecord, validate
from ..graph import Extent, TensorSpec, MathWork, WorkDomain


class Port(FrozenRecord):
    name: str
    differentiable: bool = True
    optional: bool = False
    many: bool = False


class OpSchema(FrozenRecord):
    inputs: tuple
    outputs: tuple
    attrs: Mapping

    def __post_init__(self):
        super().__post_init__()
        for ports in (self.inputs, self.outputs):
            names = tuple(p.name for p in ports)
            validate(len(set(names)) == len(names), "duplicate_port", "operator", names)


def discrete(name, *, optional=False):
    return Port(name, differentiable=False, optional=optional)


def require(test, location, actual=None, expected=None, reason="shape"):
    validate(test, reason, location, actual, expected)


def concrete(*dims):
    return not any(isinstance(dim, Extent) for dim in dims)


def result(outputs, aliases=None, **dims):
    return outputs, WorkDomain(dims), aliases or {}


def derived(shape, *sources, axes=(), dtype=None):
    return TensorSpec(shape, dtype or sources[0].dtype, any(s.differentiable for s in sources if s), axes)


def gemm(m, k, n, *, matrices=1, counts=None, expression="2*m*k*n"):
    return MathWork(2 * m * k * n * matrices, counts, expression)
