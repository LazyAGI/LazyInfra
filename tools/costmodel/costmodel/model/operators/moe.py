"""Expert routing, dispatch and weighted output combination."""
from math import prod

from ..graph import Extent, MathWork, ReplayRule, TensorSpec
from .common import OpSchema, Port, concrete, derived, discrete, require, result
from .registry import OpDef


class RouterOp(OpDef):
    traits = dict(router=True)
    signature = OpSchema((Port("scores"), discrete("mask")), (discrete("ids"), Port("gates"), discrete("counts")),
                         {"experts": "count", "choices": "count", "random": "bool", "statistics": "bool",
                          "layer": "count"})

    def infer(self, specs, attrs):
        scores = specs["scores"]
        m, e = scores.shape
        k = attrs.get("choices")
        require(type(attrs.get("layer", 0)) is int and type(e) is int and type(k) is int and 0 < k <= e and
                specs["mask"].shape == (m,) and e == attrs.get("experts", e),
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
        return {k: ctx.grad(k, "RouterGrad", reads, work) for k in requested}


class SoftmaxRouterOp(RouterOp):
    """Full FP32 softmax before top-k, followed by normalization over selected experts."""
    signature = OpSchema(RouterOp.signature.inputs,
                         (*RouterOp.signature.outputs, discrete("probabilities", optional=True)),
                         RouterOp.signature.attrs)

    def infer(self, specs, attrs):
        outputs, domain, aliases = super().infer(specs, attrs)
        outputs["probabilities"] = TensorSpec(specs["scores"].shape, "FP32", False)
        return outputs, domain, aliases

    def work(self, domain, attrs):
        m, e, k = (domain[i] for i in ("m", "e", "k"))
        counts = dict(super().work(domain, attrs).counts)
        counts.update(exp=m*e, add=m*(e+k-2), reciprocal=2*m, mul=m*(e+k), max_compare=m*(e-1))
        return MathWork(counts=counts)

    def vjp(self, ctx, output_grads, requested):
        reads = dict(dg=output_grads["gates"], gates=ctx.result("gates"), ids=ctx.result("ids"),
                     probabilities=ctx.result("probabilities"))
        work = MathWork(counts={"softmax_grad": prod(ctx.spec("scores").shape),
                                "normalize_grad": prod(ctx.result("gates").spec.shape)})
        return {k: ctx.grad(k, "SoftmaxRouterGrad", reads, work) for k in requested}


class DispatchOp(OpDef):
    check_bound = True
    traits = dict(route_port="expert_input")
    signature = OpSchema((Port("x"), discrete("ids"), discrete("counts")),
                         (Port("y"), discrete("offsets"), discrete("inverse")),
                         {"rows": "tuple", "layer": "count", "order": "str"})

    def infer(self, specs, attrs):
        x, ids, counts = specs["x"], specs["ids"], specs["counts"]
        m, h = x.shape
        rows = attrs.get("rows", ())
        require(len(ids.shape) == 2 and ids.shape[0] == m and len(counts.shape) == 1
                and 0 < ids.shape[1] <= counts.shape[0], "Dispatch.ids")
        size = self.slots(ids, attrs)
        if concrete(rows, m):
            require(counts.shape == (len(rows),) and all(type(n) is int and 0 <= n <= m for n in rows)
                    and sum(rows) == size <= prod(ids.shape), "Dispatch.counts")
        return result({"y": derived((size, h), x), "offsets": TensorSpec((counts.shape[0]+1,), "int64", False),
                       "inverse": TensorSpec((size, 3), "int32", False)}, rows=rows, size=size, h=h, m=m)

    def slots(self, ids, attrs):
        return prod(ids.shape)

    def work(self, domain, attrs):
        return MathWork(counts={"bucket": domain["size"], "permute": domain["size"]*domain["h"]})

    def gradient_work(self, d):
        return MathWork(counts={"scatter": d["size"]*d["h"], "add": (d["size"]-d["m"])*d["h"]})

    def vjp(self, ctx, output_grads, requested):
        reads = {"dy": output_grads["y"], "inverse": ctx.result("inverse")}
        work = self.gradient_work(ctx.call.domain)
        return {k: ctx.grad(k, "DispatchGrad", reads, work, route_port="token_gradient")
                for k in requested}


class CompactDispatchOp(DispatchOp):
    """Only accepted slots occupy expert buffers. Backward scatters into a zeroed token tensor."""
    def slots(self, ids, attrs):
        rows = attrs["rows"]
        return Extent(f"accepted.{attrs['layer']}") if isinstance(rows, Extent) else sum(rows)

    def gradient_work(self, d):
        size = d["size"] * d["h"]
        return MathWork(counts={"scatter": size, "add": size, "fill": d["m"] * d["h"]})


class RouteScaleOp(OpDef):
    """Apply the selected probabilities to expert rows before the down projection."""
    signature = OpSchema((Port("x"), Port("gates"), discrete("inverse")), (Port("y"),), {})

    def infer(self, specs, attrs):
        x, gates = specs["x"], specs["gates"]
        slots, width = x.shape
        require(len(gates.shape) == 2 and slots == prod(gates.shape) and
                specs["inverse"].shape == (slots, 3), "RouteScale.slots")
        return result({"y": derived(x.shape, x, gates)}, slots=slots, width=width)

    def work(self, domain, attrs):
        return MathWork(counts={"mul": domain["slots"] * domain["width"]})

    def vjp(self, ctx, output_grads, requested):
        slots, width = ctx.call.domain["slots"], ctx.call.domain["width"]
        grads = {}
        for key in requested:
            gate_grad = key.name == "gates"
            other = "x" if gate_grad else "gates"
            reads = {other: ctx.primal(other), "inverse": ctx.primal("inverse"), "dy": output_grads["y"]}
            counts = {"mul": slots * width}
            if gate_grad:
                counts["add"] = slots * (width - 1)
            grads[key] = ctx.grad(key, "GateGrad" if gate_grad else "RouteScaleGrad", reads, MathWork(counts=counts))
        return grads


class RouteSumOp(OpDef):
    """Sum already weighted expert rows. Its derivative needs only the routing map."""
    traits = dict(route_port="weighted_output")
    signature = OpSchema((Port("x"), discrete("ids"), discrete("inverse")), (Port("y"),), {})

    def infer(self, specs, attrs):
        x = specs["x"]
        m, k = specs["ids"].shape
        slots, h = x.shape
        require(k and slots == m*k and specs["inverse"].shape == (slots, 3), "RouteSum.slots")
        return result({"y": derived((m, h), x)}, m=m, k=k, h=h)

    def work(self, domain, attrs):
        return MathWork(counts={"add": domain["m"] * (domain["k"] - 1) * domain["h"]})

    def vjp(self, ctx, output_grads, requested):
        reads = {"dy": output_grads["y"], "inverse": ctx.primal("inverse")}
        work = MathWork(counts={"gather": prod(ctx.spec("x").shape)})
        return {key: ctx.grad(key, "ExpertGrad", reads, work, route_port="expert_gradient") for key in requested}


class CombineOp(OpDef):
    traits = dict(route_port="weighted_output")
    signature = OpSchema((Port("x"), Port("gates"), discrete("inverse")), (Port("y"),),
                         {"axis": "int", "accumulate": "str"})

    compact = False

    def infer(self, specs, attrs):
        x, gates = specs["x"], specs["gates"]
        require(len(x.shape) == len(gates.shape) == 2, "Combine.x")
        m, k = gates.shape
        slots, h = x.shape
        require(k and specs["inverse"].shape == (slots, 3), "Combine.inverse")
        dims = dict(m=m, k=k, h=h)
        if self.compact:
            require(not concrete(slots, m) or slots <= m*k, "CompactCombine.slots")
            dims["slots"] = slots
        else:
            require(slots == m*k, "Combine.slots")
        return result({"y": derived((m, h), x, gates)}, **dims)

    def work(self, domain, attrs):
        m, k, h = (domain[i] for i in ("m", "k", "h"))
        return MathWork(counts={"mul": m*k*h, "add": m*max(0, k-1)*h})

    def vjp(self, ctx, output_grads, requested):
        domain = ctx.call.domain
        slots, h = domain.dims.get("slots", domain["m"] * domain["k"]), domain["h"]
        grads = {}
        for key in requested:
            gate_grad = key.name == "gates"
            other = "x" if gate_grad else "gates"
            reads = {other: ctx.primal(other), "inverse": ctx.primal("inverse"), "dy": output_grads["y"]}
            work = MathWork(counts={"dot": slots, "mul": slots*h, "add": slots*max(0, h-1)}
                            if gate_grad else {"mul": slots*h})
            grads[key] = ctx.grad(key, "GateGrad" if gate_grad else "ExpertGrad", reads, work,
                                  route_port="gate_gradient" if gate_grad else "expert_gradient")
        return grads


class CompactCombineOp(CombineOp):
    """Scatter-add weighted expert rows back to their original positions, including empty tokens."""
    check_bound = True
    compact = True

    def work(self, domain, attrs):
        size = domain["slots"] * domain["h"]
        return MathWork(counts={"mul": size, "add": size, "fill": domain["m"] * domain["h"]})
