"""Dense projections and grouped matrix products."""
from ..graph import Extent, GradMap, MathWork, OpSchema, Port, WorkDomain, predecessors
from .common import derived, discrete, gemm, require, result
from .registry import BuiltinOp


class LinearOp(BuiltinOp):
    compatible_rules = "dense_projection"
    traits = dict(matrix=True, projection="y", partial="row",
                  partition=dict(axis="m", inputs=("x",)))
    signature = OpSchema((Port("x"), Port("w"), Port("bias", optional=True)), (Port("y"),),
                         {"transpose_x": "bool", "transpose_w": "bool", "accumulate": "str"})

    def infer(self, specs, attrs):
        x, w, bias = specs["x"], specs["w"], specs["bias"]
        require(len(x.shape) == 2, "Linear.x", x.shape)
        require(len(w.shape) == 2, "Linear.w", w.shape)
        m, k = reversed(x.shape) if attrs.get("transpose_x") else x.shape
        wk, n = reversed(w.shape) if attrs.get("transpose_w") else w.shape
        require(k == wk, "Linear.w", wk, k)
        require(bias is None or bias.shape == (n,), "Linear.bias")
        return result({"y": derived((m, n), x, w, bias, axes=("row", "column"))},
                      m=m, k=k, n=n, bias=bias is not None)

    def work(self, domain, attrs):
        m, k, n = (domain[i] for i in ("m", "k", "n"))
        counts = {"add": m * n} if domain.dims.get("bias") else {}
        return gemm(m, k, n, counts=counts)

    def vjp(self, ctx, output_grads, requested):
        dy = output_grads["y"]
        domain = ctx.call.domain
        m, k, n = (domain[i] for i in ("m", "k", "n"))
        grads = {}
        for key in requested:
            if key.name == "bias":
                grads[key] = ctx.grad(key, "BiasGrad", {"dy": dy},
                                      MathWork(counts={"add": n * predecessors(m)}), projection="bias")
                continue
            is_x = key.name == "x"
            other = "w" if is_x else "x"
            inputs = {"dy": dy, other: ctx.primal(other)}
            shape = (m, n, k) if is_x else (k, m, n)
            grads[key] = ctx.grad(key, "LinearDX" if is_x else "LinearDW", inputs,
                                  gemm(*shape), dict(ctx.attrs), WorkDomain(dict(zip("mkn", shape))),
                                  matrix=True, projection=key.name, work_key=ctx.call.key,
                                  direction="dx" if is_x else "dw", partial="column" if is_x else None,
                                  partition=(dict(axis="m", inputs=("dy",)) if is_x else
                                             dict(axis="k", inputs=("dy", "x"), reduce=True)))
        return GradMap(grads)


class GroupedMatmulOp(BuiltinOp):
    """Stacked matrices share widths. A list can freeze or share individual weights."""
    traits = dict(matrix=True, grouped=True)
    signature = OpSchema((Port("x"), Port("weights", many=True), discrete("offsets")),
                         (Port("y"),), {"rows": "tuple", "transpose_w": "bool", "layer": "count"})

    def infer(self, specs, attrs):
        rows = attrs.get("rows", ())
        x = specs["x"]
        weights = [v for key, v in specs.items() if key.name == "weights"]
        symbolic = isinstance(x.shape[0], Extent)
        if not symbolic:
            require(rows and all(type(i) is int and i >= 0 for i in rows) and sum(rows) == x.shape[0],
                    "GroupedMatmul.x")
            require(specs["offsets"].shape == (len(rows)+1,), "GroupedMatmul.offsets")
        if len(weights) == 1 and len(weights[0].shape) == 3:
            require(symbolic or weights[0].shape[0] == len(rows), "GroupedMatmul.weights")
        else:
            require(len(weights) == len(rows) and all(w.shape == weights[0].shape for w in weights)
                    and len(weights[0].shape) == 2, "GroupedMatmul.weights")
        k, n = weights[0].shape[-2:]
        if attrs.get("transpose_w"):
            k, n = n, k
        require(k == x.shape[1], "GroupedMatmul.weights")
        return result({"y": derived((x.shape[0], n), x, *weights)}, rows=rows, k=k, n=n, m=x.shape[0])

    def work(self, domain, attrs):
        rows, k, n = domain["rows"], domain["k"], domain["n"]
        if isinstance(domain.dims.get("m"), Extent):
            return gemm(domain["m"], k, n, counts={"active": Extent("active", (rows,))})
        return gemm(sum(rows), k, n, counts={"active": sum(i > 0 for i in rows)},
                    expression="2*sum(rows)*k*n")

    def vjp(self, ctx, output_grads, requested):
        grads = {}
        for key in requested:
            reads = {"dy": output_grads["y"], "offsets": ctx.primal("offsets")}
            d = ctx.call.domain
            if key.name == "x":
                for q, value in ctx.call.inputs.items():
                    if q.name == "weights":
                        reads[q] = ctx.primal(q)
                op = "GroupedDX"
            else:
                reads["x"] = ctx.primal("x")
                if len(ctx.spec(key).shape) == 2:
                    d = WorkDomain(dict(d.dims, rows=(d["rows"][key.index],)))
                op = "GroupedDW"
            grads[key] = ctx.grad(key, op, reads, self.work(d, ctx.attrs),
                                  {"group": key.index, "transpose_w": ctx.attrs.get("transpose_w", False)}, d,
                                  matrix=True, grouped=True, work_key=ctx.call.key,
                                  direction="dx" if key.name == "x" else "dw", static_output=key.name != "x")
        return GradMap(grads)
