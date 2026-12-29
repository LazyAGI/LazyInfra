"""Gated feed-forward activations."""
from math import prod

from ..graph import MathWork
from .common import OpSchema, Port, derived, require, result
from .registry import OpDef


class GELUOp(OpDef):
    signature = OpSchema((Port("x"),), (Port("y"),), {})

    def infer(self, specs, attrs):
        x = specs["x"]
        return result({"y": derived(x.shape, x)}, size=prod(x.shape))

    def work(self, domain, attrs):
        return MathWork(counts={"erf": domain["size"], "mul": 3*domain["size"], "add": domain["size"]})

    def vjp(self, ctx, output_grads, requested):
        reads = {"dy": output_grads["y"], "x": ctx.primal("x")}
        return {k: ctx.grad(k, "GELUGrad", reads, MathWork(counts={"gelu_grad": ctx.call.domain["size"]}))
                for k in requested}


class SwiGLUOp(OpDef):
    signature = OpSchema((Port("gate"), Port("up")), (Port("y"),), {})

    def infer(self, specs, attrs):
        gate, up = specs["gate"], specs["up"]
        require(gate.shape == up.shape, "SwiGLU.up")
        return result({"y": derived(gate.shape, gate, up)}, size=prod(gate.shape))

    def work(self, domain, attrs):
        return MathWork(counts={"sigmoid": domain["size"], "mul": 2*domain["size"]})

    def vjp(self, ctx, output_grads, requested):
        dy = output_grads["y"]
        gate = ctx.primal("gate")
        grads = {}
        for k in requested:
            reads = {"dy": dy, "gate": gate}
            if k.name == "gate":
                reads["up"] = ctx.primal("up")
            grads[k] = ctx.grad(k, "SwiGLUGrad", reads,
                                MathWork(counts={"silu_grad" if k.name == "gate" else "silu":
                                                 ctx.call.domain["size"]}), {"target": k.name})
        return grads
