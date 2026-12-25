"""Root-mean-square normalization."""
from ..graph import GradMap, MathWork, OpSchema, Port, TensorSpec, predecessors
from .common import derived, discrete, require, result
from .registry import BuiltinOp


class RMSNormOp(BuiltinOp):
    traits = dict(sp=True, input_dims=("m", "h"))
    signature = OpSchema((Port("x"), Port("gamma")), (Port("y"), discrete("r")),
                         {"axis": "int", "epsilon": "number"})

    def infer(self, specs, attrs):
        x, gamma = specs["x"], specs["gamma"]
        m, h = x.shape
        require(gamma.shape == (h,) and h > 0, "RMSNorm.gamma")
        require(attrs.get("axis", -1) in (1, -1) and attrs.get("epsilon", 0) >= 0, "RMSNorm.axis")
        return result({"y": derived(x.shape, x, gamma, axes=x.axes),
                       "r": TensorSpec((m,), "FP32", False)}, m=m, h=h)

    def work(self, domain, attrs):
        m, h = domain["m"], domain["h"]
        return MathWork(counts={"square": m*h, "add": m*(h-1), "rsqrt": m,
                                "mean": m, "epsilon": m, "mul": 2*m*h})

    def vjp(self, ctx, output_grads, requested):
        m, h = ctx.call.domain["m"], ctx.call.domain["h"]
        grads = {}
        for key in requested:
            inputs = {"x": ctx.primal("x"), "r": ctx.result("r"), "dy": output_grads["y"]}
            if key.name == "x":
                inputs["gamma"] = ctx.primal("gamma")
                work = MathWork(counts={"row_sum": m*(h-1), "mul": 5*m*h, "subtract": m*h})
                op = "RMSNormDX"
            else:
                work = MathWork(counts={"column_sum": h*predecessors(m), "mul": 2*m*h})
                op = "RMSNormDGamma"
            grads[key] = ctx.grad(key, op, inputs, work, ctx.attrs, sp=True,
                                  static_output=key.name == "gamma",
                                  direction="dx" if key.name == "x" else "dw")
        return GradMap(grads)
