"""Logical Flow IR, independent of placement and scheduling."""

from .autograd import GradientTargets, ModelIR, differentiate, trace
from .contracts import Mesh, Op, Phase, Spec

__all__ = ["GradientTargets", "Mesh", "ModelIR", "Op", "Phase", "Spec", "differentiate", "trace"]
