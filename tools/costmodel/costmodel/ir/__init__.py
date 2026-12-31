"""Logical graph entry points. Placement belongs to the native compiler."""

from costmodel import native
from costmodel.dsl import parse
from costmodel.native import GradientTargets, Mesh, ModelIR, Op, Phase, TensorSpec

Spec = TensorSpec


def trace(source, inputs, *, symbols=None, arguments=None, goals=None, cache=True):
    if goals is None:
        goals = GradientTargets()
    program = parse(source, **(arguments or {}))
    program["exports"] = list(program["outputs"])
    program["operators"] = [dict(path=k, **call) for k, call in program["operators"].items()]
    return native.build(program, inputs, goals, symbols or {}, arguments or {}, cache)


def differentiate(model, goals, *, cache=True):
    """Restore existing declarations or explicitly request a new set of gradient targets."""
    if isinstance(model, ModelIR):
        if model.goals == goals:
            return model
        model = model.portable()
    return native.load(model, goals, cache)


__all__ = [
    "GradientTargets",
    "Mesh",
    "ModelIR",
    "Op",
    "Phase",
    "Spec",
    "TensorSpec",
    "differentiate",
    "trace",
]
