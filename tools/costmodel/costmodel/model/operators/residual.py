"""Residual addition and iterative multi-stream mixing."""
from math import prod

from ..graph import GradMap, MathWork, OpSchema, Port
from .common import derived, require, result
from .registry import OpDef


class AddOp(OpDef):
    def schema(self):
        return OpSchema((Port("left"), Port("right")), (Port("y"),), {})

    def infer(self, specs, attrs):
        left, right = specs["left"], specs["right"]
        require(left.shape == right.shape, "Add.right", right.shape, left.shape)
        return result({"y": derived(left.shape, left, right, axes=left.axes)}, size=prod(left.shape))

    def work(self, domain, attrs):
        return MathWork(counts={"add": domain["size"]})

    def vjp(self, ctx, output_grads, requested):
        dy = output_grads["y"]
        return GradMap({key: dy if dy.spec == ctx.spec(key).gradient() else
                        ctx.grad(key, "IdentityGrad", {"dy": dy}, MathWork()) for key in requested})


class MixOp(OpDef):
    def schema(self):
        return OpSchema((Port("state"), Port("coeff")), (Port("y"), Port("next")), {"iterations": "count"})

    def infer(self, specs, attrs):
        x, c = specs["state"], specs["coeff"]
        m, s, h = x.shape
        require(c.shape == (m, s*s+2*s), "Mix.coeff")
        return result({"y": derived((m, h), x, c), "next": derived(x.shape, x, c)},
                      m=m, s=s, h=h, rounds=attrs["iterations"])

    def work(self, domain, attrs):
        m, s, h = domain["m"], domain["s"], domain["h"]
        reductions = m*s*domain["rounds"]
        return MathWork(counts={"row_reduce": reductions, "column_reduce": reductions,
                                "normalize": 2*reductions*s, "mix_mul": m*h*s*(s+1),
                                "mix_add": m*h*(s-1)*(s+1)})

    def vjp(self, ctx, output_grads, requested):
        reads = {"state": ctx.primal("state"), "coeff": ctx.primal("coeff")}
        reads.update({k: v for k, v in output_grads.items()})
        d = ctx.call.domain
        grads = {}
        for key in requested:
            counts = {"mix_grad": d["m"]*d["h"]*d["s"]*d["s"]}
            if key.name == "coeff":
                counts["sinkhorn_grad"] = 2*d["rounds"]*d["m"]*d["s"]
            grads[key] = ctx.grad(key, "MixGrad", reads, MathWork(counts=counts), {"target": key.name})
        return GradMap(grads)


def add(builder, left, right):
    return builder.apply("Add", {"left": left, "right": right})["y"]
