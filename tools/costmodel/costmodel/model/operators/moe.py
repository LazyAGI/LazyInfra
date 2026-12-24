"""Expert routing, dispatch and weighted output combination."""
from math import prod

from ..graph import GradMap, MathWork, OpSchema, Port, ReplayRule, TensorSpec
from .common import derived, discrete, require, result
from .registry import OpDef


class RouterOp(OpDef):
    def schema(self):
        return OpSchema((Port("scores"), discrete("mask")), (discrete("ids"), Port("gates"), discrete("counts")),
                        {"experts": "count", "choices": "count", "random": "bool", "statistics": "bool",
                         "layer": "count"})

    def infer(self, specs, attrs):
        scores = specs["scores"]
        m, e = scores.shape
        k = attrs.get("choices", 6)
        require(specs["mask"].shape == (m,) and e == attrs.get("experts", e) and 0 < k <= e,
                "Router.scores")
        return result({"ids": TensorSpec((m, k), "int32", False),
                       "gates": derived((m, k), scores), "counts": TensorSpec((e,), "int32", False)},
                      m=m, e=e, k=k)

    def work(self, domain, attrs):
        m, e, k = (domain[i] for i in ("m", "e", "k"))
        return MathWork(counts={"topk": m, "candidates": m*e, "compare": m*sum(e-i-1 for i in range(k)),
                                "exp": m*k, "add": m*(k-1), "reciprocal": m, "mul": m*k})

    def replay_rule(self, call):
        suppress = ("statistics",) if call.attrs.get("statistics") else ()
        restore = ("ids", "gates", "counts") if suppress or call.attrs.get("random") else ()
        return ReplayRule(True, restore, suppress)

    def vjp(self, ctx, output_grads, requested):
        reads = {"dg": output_grads["gates"], "gates": ctx.result("gates"), "ids": ctx.result("ids")}
        work = MathWork(counts={"softmax_grad": prod(ctx.result("gates").spec.shape)})
        return GradMap({k: ctx.grad(k, "RouterGrad", reads, work) for k in requested})


class DispatchOp(OpDef):
    def schema(self):
        return OpSchema((Port("x"), discrete("ids"), discrete("counts")),
                        (Port("y"), discrete("offsets"), discrete("inverse")),
                        {"rows": "tuple", "layer": "count", "order": "str"})

    def infer(self, specs, attrs):
        x, ids, counts = specs["x"], specs["ids"], specs["counts"]
        m, h = x.shape
        rows = attrs.get("rows", ())
        size = prod(ids.shape)
        require(counts.shape == (len(rows),) and ids.shape[0] == m and sum(rows) == size and
                all(type(n) is int and 0 <= n <= m for n in rows), "Dispatch.counts")
        return result({"y": derived((size, h), x), "offsets": TensorSpec((len(rows)+1,), "int64", False),
                       "inverse": TensorSpec((size, 3), "int32", False)}, rows=rows, size=size, h=h, m=m)

    def work(self, domain, attrs):
        return MathWork(counts={"bucket": domain["size"], "permute": domain["size"]*domain["h"]})

    def vjp(self, ctx, output_grads, requested):
        d = ctx.call.domain
        reads = {"dy": output_grads["y"], "inverse": ctx.result("inverse")}
        work = MathWork(counts={"scatter": d["size"]*d["h"], "add": (d["size"]-d["m"])*d["h"]})
        return GradMap({k: ctx.grad(k, "DispatchGrad", reads, work) for k in requested})


class CombineOp(OpDef):
    def schema(self):
        return OpSchema((Port("x"), Port("gates"), discrete("inverse")), (Port("y"),),
                        {"axis": "int", "accumulate": "str"})

    def infer(self, specs, attrs):
        x, g = specs["x"], specs["gates"]
        m, k = g.shape
        require(x.shape[0] == m*k and specs["inverse"].shape == (m*k, 3), "Combine.inverse")
        return result({"y": derived((m, x.shape[1]), x, g)}, m=m, k=k, h=x.shape[1])

    def work(self, domain, attrs):
        m, k, h = (domain[i] for i in ("m", "k", "h"))
        return MathWork(counts={"mul": m*k*h, "add": m*max(0, k-1)*h})

    def vjp(self, ctx, output_grads, requested):
        domain = ctx.call.domain
        slots, h = domain["m"] * domain["k"], domain["h"]
        grads = {}
        for key in requested:
            gate_grad = key.name == "gates"
            other = "x" if gate_grad else "gates"
            reads = {other: ctx.primal(other), "inverse": ctx.primal("inverse"), "dy": output_grads["y"]}
            work = MathWork(counts={"dot": slots, "mul": slots*h, "add": slots*max(0, h-1)}
                            if gate_grad else {"mul": slots*h})
            grads[key] = ctx.grad(key, "GateGrad" if gate_grad else "ExpertGrad", reads, work)
        return GradMap(grads)
