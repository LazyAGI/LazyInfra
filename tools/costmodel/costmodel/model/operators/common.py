"""Shared shape checks, port semantics, inference results and matrix work."""
from ...common.contracts import InputError
from ..graph import Inference, MathWork, Port, TensorSpec, WorkDomain


def require(test, location, actual=None, expected=None, reason="shape"):
    if not test:
        raise InputError(reason, location, actual, expected)


def result(outputs, aliases=None, **dims):
    return Inference(outputs, WorkDomain(dims), aliases)


def derived(shape, *sources, axes=(), dtype=None):
    return TensorSpec(shape, dtype or sources[0].dtype, any(s.differentiable for s in sources if s), axes)


def discrete(name):
    return Port(name, differentiable=False)


def input_tensor(builder, name, shape, dtype="int32"):
    """Declare a source value that does not receive gradients."""
    return builder.source(name, TensorSpec(shape, dtype, False))


def gemm(m, k, n, *, matrices=1, counts=None, expression="2*m*k*n"):
    return MathWork(2 * m * k * n * matrices, counts, expression)
