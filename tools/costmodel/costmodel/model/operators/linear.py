"""Dense projections and grouped matrix products."""
from ..graph import Extent, MathWork, WorkDomain, predecessors
from .common import OpSchema, Port, concrete, derived, discrete, gemm, require, result
from .registry import OpDef


def projection_dims(m, k, n, projection):
    """Orient a forward product or its adjoint in the local GEMM coordinates."""
    axes = {"y": (m, k, n), "x": (m, n, k), "w": (k, m, n)}
    return dict(zip("mkn", axes[projection]))


def linear_gradient(m, k, n, dx, key):
    """Use identical matrix axes and reductions for captured and expanded projections."""
    projection = "x" if dx else "w"
    dims = projection_dims(m, k, n, projection)
    partition = dict(axis="m", inputs=("dy",)) if dx else dict(axis="k", inputs=("dy", "x"), reduce=True)
    return WorkDomain(dims), dict(matrix=True, projection=projection, work_key=key,
                                  direction="dx" if dx else "dw", partial="column" if dx else None,
                                  partition=partition)


class LinearOp(OpDef):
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
            grad_domain, traits = linear_gradient(m, k, n, is_x, ctx.call.key)
            grads[key] = ctx.grad(key, "LinearDX" if is_x else "LinearDW", inputs,
                                  self.work(grad_domain, ctx.attrs), ctx.attrs, grad_domain, **traits)
        return grads


class GroupedMatmulOp(OpDef):
    """Stacked matrices share widths. A list can freeze or share individual weights."""
    check_bound = True
    traits = dict(matrix=True, grouped=True)
    signature = OpSchema((Port("x"), Port("weights", many=True), discrete("offsets")),
                         (Port("y"),), {"rows": "tuple", "transpose_w": "bool", "layer": "count"})

    def infer(self, specs, attrs):
        rows = attrs.get("rows", ())
        x = specs["x"]
        weights = [v for key, v in specs.items() if key.name == "weights"]
        require(len(x.shape) == 2, "GroupedMatmul.x")
        m = x.shape[0]
        if len(weights) == 1 and len(weights[0].shape) == 3:
            experts = weights[0].shape[0]
        else:
            experts = len(weights)
            require(len(weights[0].shape) == 2 and all(w.shape == weights[0].shape for w in weights),
                    "GroupedMatmul.weights")
        require(experts and specs["offsets"].shape == (experts + 1,), "GroupedMatmul.offsets")
        if not isinstance(rows, Extent):
            require(isinstance(rows, tuple) and len(rows) == experts and
                    all(isinstance(i, Extent) or type(i) is int and i >= 0 for i in rows), "GroupedMatmul.rows")
            require(not concrete(m, *rows) or sum(rows) == m, "GroupedMatmul.x")
        if concrete(m) and (isinstance(rows, Extent) or not concrete(*rows)):
            m = Extent("sum", (rows,))
        k, n = weights[0].shape[-2:]
        if attrs.get("transpose_w"):
            k, n = n, k
        require(k == x.shape[1], "GroupedMatmul.weights")
        return result({"y": derived((x.shape[0], n), x, *weights)}, rows=rows, k=k, n=n, m=m)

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
                reads.update((q, v) for q, v in ctx.call.inputs.items() if q.name == "weights")
                op = "GroupedDX"
            else:
                reads["x"] = ctx.primal("x")
                if len(ctx.spec(key).shape) == 2:
                    rows = d["rows"]
                    count = rows[key.index] if concrete(rows) else Extent("row", (rows, key.index))
                    d = WorkDomain(dict(d.dims, rows=(count,), m=count, expert_index=key.index))
                op = "GroupedDW"
            grads[key] = ctx.grad(key, op, reads, self.template_work(d, ctx.attrs),
                                  {"group": key.index, "transpose_w": ctx.attrs.get("transpose_w", False)}, d,
                                  matrix=True, grouped=True, work_key=ctx.call.key,
                                  direction="dx" if key.name == "x" else "dw", static_output=key.name != "x")
        return grads
