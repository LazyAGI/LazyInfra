"""Weighted losses and their input gradients."""
from ..graph import MathWork, predecessors
from .registry import OpDef


class LossOp(OpDef):
    traits = dict(supervised=True, input_dims=("m", "n"))

    def work(self, domain, attrs):
        m, n = domain["m"], domain["n"]
        counts = {"add": predecessors(m), "weight": m}
        if attrs.get("kind") == "cross_entropy":
            counts.update({"max_compare": m * (n - 1), "exp": m * n, "target": m,
                           "sum": m * (n - 1), "log": m})
        return MathWork(counts=counts)
