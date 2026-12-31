"""Materialize the local phases of a logical graph for one mesh."""

from costmodel import native
from costmodel.native import (
    CandidateRejected,
    DistributedCompiler,
    PartitionedIR,
    partition_batch,
)

__all__ = [
    "CandidateRejected",
    "DistributedCompiler",
    "PartitionedIR",
    "distribute",
    "distribute_batch",
    "partition",
    "partition_batch",
]


def partition(model, mesh, training=None, *, cache=True):
    training = dict(training or {})
    if not isinstance(model, native.ModelIR):
        goals = (
            None
            if "autograd" in model
            else native.GradientTargets.from_training(training)
        )
        model = native.load(model, goals, cache)
    return native.partition(model, mesh, training, cache)


distribute = partition
distribute_batch = partition_batch
