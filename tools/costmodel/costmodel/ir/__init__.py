"""Logical graph entry points. Placement belongs to the native compiler."""

from costmodel import native
from costmodel.dsl import expand
from costmodel.native import GradientTargets, Mesh, ModelIR, Op, Phase, TensorSpec

Spec = TensorSpec


def trace(source, inputs, *, symbols=None, arguments=None, goals=None, cache=True):
    if goals is None:
        goals = GradientTargets()
    program = expand(source, arguments)
    return native.build(program, inputs, goals, symbols or {}, arguments or {}, cache)


def differentiate(model, goals, *, cache=True):
    """Restore existing declarations or explicitly request a new set of gradient targets."""
    if isinstance(model, ModelIR):
        if goals is None or model.goals == goals:
            return model
        return model.with_goals(goals, cache)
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
