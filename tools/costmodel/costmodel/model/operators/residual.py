"""Residual addition and iterative multi-stream mixing."""
from math import prod

from ..graph import MathWork
from .common import OpSchema, Port, derived, require, result
from .registry import OpDef


class AddOp(OpDef):
    traits = dict(sp=True)
    signature = OpSchema((Port("left"), Port("right")), (Port("y"),), {})

    def infer(self, specs, attrs):
        left, right = specs["left"], specs["right"]
        require(left.shape == right.shape, "Add.right", right.shape, left.shape)
        return result({"y": derived(left.shape, left, right, axes=left.axes)}, size=prod(left.shape))

    def work(self, domain, attrs):
        return MathWork(counts={"add": domain["size"]})

    def vjp(self, ctx, output_grads, requested):
        dy = output_grads["y"]
        return {key: dy if dy.spec == ctx.spec(key).gradient() else
                ctx.grad(key, "IdentityGrad", {"dy": dy}, MathWork()) for key in requested}


class MixOp(OpDef):
    check_bound = True
    signature = OpSchema((Port("state"), Port("coeff")), (Port("y"), Port("next")), {"iterations": "count"})

    def infer(self, specs, attrs):
        x, c = specs["state"], specs["coeff"]
        m, s, h = x.shape
        require(s, "Mix.state")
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
        reads.update(output_grads.items())
        d = ctx.call.domain
        grads = {}
        for key in requested:
            counts = {"mix_grad": d["m"]*d["h"]*d["s"]*d["s"]}
            if key.name == "coeff":
                counts["sinkhorn_grad"] = 2*d["rounds"]*d["m"]*d["s"]
            grads[key] = ctx.grad(key, "MixGrad", reads, MathWork(counts=counts), {"target": key.name})
        return grads


class StreamFactorsOp(OpDef):
    """RMS-scale the projected logits and normalize the stream routing matrix."""
    check_bound = True
    signature = OpSchema((Port("state"), Port("coeff"), Port("base", optional=True),
                          Port("scale", optional=True)), (Port("mix"),), {"iterations": "count"})

    def infer(self, specs, attrs):
        state, coeff = specs["state"], specs["coeff"]
        rows, streams, hidden = state.shape
        require(streams > 0 and coeff.shape == (rows, streams*(streams+2)), "StreamFactors.coeff")
        base, scale = specs["base"], specs["scale"]
        require((base is None and scale is None) or
                (base and scale and base.shape == (coeff.shape[1],) and scale.shape == (3,)), "StreamFactors.affine")
        return result({"mix": derived(coeff.shape, state, coeff, base, scale, dtype="FP32")},
                      m=rows, s=streams, h=hidden, rounds=attrs["iterations"], affine=int(base is not None))

    def work(self, domain, attrs):
        m, s = domain["m"], domain["s"]
        return MathWork(counts={"rms": 2*m*s*domain["h"] + m, "scale": (1+2*domain["affine"])*m*s*(s+2),
                                "sinkhorn": 2*domain["rounds"]*m*s*(2*s-1)})

    def vjp(self, ctx, output_grads, requested):
        d = ctx.call.domain
        m, s = d["m"], d["s"]
        reads = dict(dmix=output_grads["mix"], coeff=ctx.primal("coeff"), state=ctx.primal("state"))
        if d["affine"]:
            reads["scale"] = ctx.primal("scale")
            reads["base"] = ctx.primal("base")
        # Share the adjoint of the normalization across dlogits and the RMS correction.
        work = 2*d["rounds"]*m*s*(4*s-1)
        grads = {}
        for key in requested:
            terms = m*s*(s+2)
            size = {"state": m*s*d["h"], "coeff": terms*(1+d["affine"]),
                    "scale": 2*terms-3, "base": terms-s*(s+2)}[key.name]
            grads[key] = ctx.grad(key, "StreamFactorsGrad", reads,
                                  MathWork(counts={"scale": size, "sinkhorn": work}), {"target": key.name})
            work = 0
        return grads


class StreamCollapseOp(OpDef):
    """Contract the stream dimension with the previous projection's pre coefficients."""
    check_bound = True
    signature = OpSchema((Port("state"), Port("mix")), (Port("y"),), {})

    def infer(self, specs, attrs):
        state, mix = specs["state"], specs["mix"]
        m, s, h = state.shape
        require(s > 0 and mix.shape in ((m, s), (m, s*(s+2))), "StreamCollapse.mix")
        return result({"y": derived((m, h), state, mix)}, m=m, s=s, h=h)

    def work(self, domain, attrs):
        return MathWork(domain["m"]*domain["h"]*(2*domain["s"]-1))

    def vjp(self, ctx, output_grads, requested):
        d = ctx.call.domain
        grads = {}
        for key in requested:
            other = "mix" if key.name == "state" else "state"
            work = d["m"]*d["s"]*(d["h"] if other == "mix" else 2*d["h"]-1)
            reads = {"dy": output_grads["y"], other: ctx.primal(other)}
            grads[key] = ctx.grad(key, "StreamCollapseGrad", reads, MathWork(work), {"target": key.name})
        return grads


class StreamExpandOp(OpDef):
    """Apply the residual matrix and the post coefficients to a sublayer output."""
    check_bound = True
    signature = OpSchema((Port("state"), Port("mix"), Port("x")), (Port("y"),), {})

    def infer(self, specs, attrs):
        state, mix, x = specs["state"], specs["mix"], specs["x"]
        m, s, h = state.shape
        require(s > 0 and mix.shape == (m, s*(s+2)) and x.shape == (m, h), "StreamExpand")
        return result({"y": derived(state.shape, state, mix, x)}, m=m, s=s, h=h)

    def work(self, domain, attrs):
        return MathWork(domain["m"]*domain["s"]*domain["h"]*(2*domain["s"]+1))

    def vjp(self, ctx, output_grads, requested):
        d = ctx.call.domain
        m, s, h = d["m"], d["s"], d["h"]
        work = {"state": m*s*h*(2*s-1), "x": m*h*(2*s-1), "mix": m*s*(s+1)*(2*h-1)}
        grads = {}
        for key in requested:
            reads = {"dy": output_grads["y"]}
            for port in (("state", "x") if key.name == "mix" else ("mix",)):
                reads[port] = ctx.primal(port)
            grads[key] = ctx.grad(key, "StreamExpandGrad", reads, MathWork(work[key.name]), {"target": key.name})
        return grads
