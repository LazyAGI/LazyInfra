"""Weighted losses and their input gradients."""
from math import prod

from ..graph import MathWork, predecessors
from .common import OpSchema, Port, derived, discrete, require, result
from .registry import OpDef


class LossOp(OpDef):
    check_bound = True
    traits = dict(supervised=True, input_dims=("m", "n"))
    signature = OpSchema((Port("x"), discrete("labels"), discrete("weights")), (Port("loss"),),
                         {"kind": "str"})

    def infer(self, specs, attrs):
        require(attrs.get("kind", "sum") in ("sum", "cross_entropy"), "Loss.kind", attrs.get("kind"),
                reason="missing_semantics")
        x = specs["x"]
        m, n = x.shape
        require(n or attrs.get("kind") != "cross_entropy", "Loss.x")
        require(specs["weights"].shape == specs["labels"].shape == (m,), "Loss.weights")
        return result({"loss": derived((), x, dtype="FP32")}, m=m, n=n)

    def work(self, domain, attrs):
        m, n = domain["m"], domain["n"]
        counts = {"add": predecessors(m), "weight": m}
        if attrs.get("kind") == "cross_entropy":
            counts.update({"max_compare": m * (n - 1), "exp": m * n, "target": m,
                           "sum": m * (n - 1), "log": m})
        return MathWork(counts=counts)

    def vjp(self, ctx, output_grads, requested):
        reads = {"upstream": output_grads["loss"], "labels": ctx.primal("labels"),
                 "weights": ctx.primal("weights")}
        if ctx.attrs.get("kind") == "cross_entropy":
            reads["x"] = ctx.primal("x")
        return {k: ctx.grad(k, "LossGrad", reads,
                           MathWork(counts={"weighted_grad": prod(ctx.spec(k).shape)}),
                           ctx.attrs, supervised=True, wait_forward=True) for k in requested}
