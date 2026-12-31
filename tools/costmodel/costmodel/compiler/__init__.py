"""Materialize the local phases of a logical graph for one mesh."""

from costmodel import native
from costmodel.native import distribute_batch

__all__ = ["distribute", "distribute_batch"]


def distribute(model, mesh, training=None, *, cache=True):
    training = dict(training or {})
    if not isinstance(model, native.ModelIR):
        goals = None if "autograd" in model else native.GradientTargets.from_training(training)
        model = native.load(model, goals, cache)
    return native.distribute(model, mesh, training, cache)
