"""Mathematical leaves shared by logical analysis and local work estimation."""
from math import prod

from ...common.contracts import InputError
from ..graph import GradMap, Inference, MathWork, OpSchema, Port, ReplayRule, TensorSpec, WorkDomain
from .registry import OpDef, OpRegistry


def require(test, location, actual=None, expected=None, reason="shape"):
    if not test:
        raise InputError(reason, location, actual, expected)


def result(outputs, aliases=None, **dims):
    return Inference(outputs, WorkDomain(dims), aliases)


def derived(shape, *sources, axes=(), dtype=None):
    return TensorSpec(shape, dtype or sources[0].dtype, any(s.differentiable for s in sources if s), axes)


def discrete(name):
    return Port(name, differentiable=False)


def gemm(m, k, n):
    return MathWork(2 * m * k * n, expression="2*m*k*n")


class LinearOp(OpDef):
    def schema(self):
        return OpSchema((Port("x"), Port("w"), Port("bias", optional=True)), (Port("y"),),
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
        return MathWork(2 * m * k * n, counts, "2*m*k*n")

    def vjp(self, ctx, output_grads, requested):
        dy = output_grads["y"]
        domain = ctx.call.domain
        m, k, n = (domain[i] for i in ("m", "k", "n"))
        grads = {}
        for key in requested:
            if key.name == "bias":
                grads[key] = ctx.grad(key, "BiasGrad", {"dy": dy},
                                      MathWork(counts={"add": n * max(0, m - 1)}))
                continue
            is_x = key.name == "x"
            other = "w" if is_x else "x"
            inputs = {"dy": dy, other: ctx.primal(other)}
            shape = (m, n, k) if is_x else (k, m, n)
            grads[key] = ctx.grad(key, "LinearDX" if is_x else "LinearDW", inputs,
                                  gemm(*shape), dict(ctx.attrs), WorkDomain(dict(zip("mkn", shape))))
        return GradMap(grads)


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


class ReduceOp(OpDef):
    def schema(self):
        return OpSchema((Port("x"),), (Port("y"),), {"axis": "int", "identity": "number"})

    def infer(self, specs, attrs):
        x = specs["x"]
        axis = attrs.get("axis", -1)
        require(-len(x.shape) <= axis < len(x.shape), "Reduce.axis")
        axis %= len(x.shape)
        k = x.shape[axis]
        require(k or "identity" in attrs, "Reduce.x", k, "identity", "empty_set")
        shape = x.shape[:axis] + x.shape[axis + 1:]
        return result({"y": derived(shape, x)}, g=prod(shape), k=k)

    def work(self, domain, attrs):
        g, k = domain["g"], domain["k"]
        return MathWork(counts={"add": g * max(0, k - 1), "identity_writes": g if not k else 0})

    def vjp(self, ctx, output_grads, requested):
        return GradMap({k: ctx.grad(k, "Broadcast", {"dy": output_grads["y"]},
                                   MathWork(), ctx.attrs) for k in requested})


class LossOp(OpDef):
    def schema(self):
        return OpSchema((Port("x"), discrete("labels"), discrete("weights")), (Port("loss"),),
                        {"kind": "str"})

    def infer(self, specs, attrs):
        x = specs["x"]
        m, n = x.shape
        require(specs["weights"].shape == specs["labels"].shape == (m,), "Loss.weights")
        return result({"loss": derived((), x, dtype="FP32")}, m=m, n=n)

    def work(self, domain, attrs):
        m, n = domain["m"], domain["n"]
        counts = {"add": max(m - 1, 0), "weight": m}
        if attrs.get("kind") == "cross_entropy":
            counts.update({"max_compare": m * (n - 1), "exp": m * n, "target": m,
                           "sum": m * (n - 1), "log": m})
        return MathWork(counts=counts)

    def vjp(self, ctx, output_grads, requested):
        reads = {"upstream": output_grads["loss"], "labels": ctx.primal("labels"),
                 "weights": ctx.primal("weights")}
        if ctx.attrs.get("kind") == "cross_entropy":
            reads["x"] = ctx.primal("x")
        return GradMap({k: ctx.grad(k, "LossGrad", reads,
                                   MathWork(counts={"weighted_grad": prod(ctx.spec(k).shape)}),
                                   ctx.attrs) for k in requested})


class RMSNormOp(OpDef):
    def schema(self):
        return OpSchema((Port("x"), Port("gamma")), (Port("y"), discrete("r")),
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
                work = MathWork(counts={"column_sum": h*max(0, m-1), "mul": 2*m*h})
                op = "RMSNormDGamma"
            grads[key] = ctx.grad(key, op, inputs, work, ctx.attrs)
        return GradMap(grads)


class ViewOp(OpDef):
    def schema(self):
        return OpSchema((Port("x"),), (Port("y"),),
                        {"shape": "tuple", "offset": "count", "strides": "tuple"})

    def infer(self, specs, attrs):
        x = specs["x"]
        shape = attrs.get("shape", x.shape)
        spec = derived(shape, x)
        strides = attrs.get("strides", ())
        offset = attrs.get("offset", 0)
        if strides:
            require(len(strides) == len(shape) and all(type(i) is int and i >= 0 for i in strides),
                    "View.strides")
            extent = 1 + sum((size - 1) * step for step, size in zip(strides, shape)) if prod(shape) else 0
        else:
            extent = prod(shape)
        require(offset + extent <= prod(x.shape), "View.x", offset + extent, prod(x.shape), "bounds")
        return result({"y": spec}, aliases={"y": "x"}, size=prod(shape))

    def work(self, domain, attrs):
        return MathWork()

    def replay_rule(self, call):
        return ReplayRule(True, ("x",))

    def vjp(self, ctx, output_grads, requested):
        strides = ctx.attrs.get("strides")
        name = "ScatterAdd" if strides else "InverseView"
        work = MathWork(counts={"scatter": ctx.call.domain["size"]}) if strides else MathWork()
        return GradMap({k: ctx.grad(k, name, {"dy": output_grads["y"]}, work, ctx.attrs)
                        for k in requested})


class CopyOp(OpDef):
    def schema(self):
        return OpSchema((Port("x"),), (Port("y"),), {"dtype": "str"})

    def infer(self, specs, attrs):
        x = specs["x"]
        dtype = attrs.get("dtype", x.dtype)
        return result({"y": derived(x.shape, x, dtype=dtype, axes=x.axes)},
                      size=prod(x.shape), cast=dtype != x.dtype)

    def work(self, domain, attrs):
        size = domain["size"]
        return MathWork(counts={"read": size, "write": size, "cast": size if domain["cast"] else 0})

    def vjp(self, ctx, output_grads, requested):
        return GradMap({k: ctx.grad(k, "CopyGrad", {"dy": output_grads["y"]},
                                   self.work(ctx.call.domain, ctx.attrs), {"dtype": ctx.spec(k).dtype})
                        for k in requested})


class EmbeddingOp(OpDef):
    def schema(self):
        return OpSchema((Port("table"), discrete("ids")), (Port("y"),),
                        {"indices": "tuple", "repeats": "count"})

    def infer(self, specs, attrs):
        table, ids = specs["table"], specs["ids"]
        total, width = table.shape
        refs = prod(ids.shape)
        rows = attrs.get("indices")
        if rows is not None:
            require(len(rows) == refs and all(type(i) is int and 0 <= i < total for i in rows),
                    "Embedding.ids", len(rows), refs)
        return result({"y": derived((refs, width), table)}, refs=refs, width=width,
                      unique=len(set(rows)) if rows is not None else None, table_rows=total)

    def work(self, domain, attrs):
        return MathWork(counts={"lookup": domain["refs"], "read_elements": domain["refs"]*domain["width"]})

    def vjp(self, ctx, output_grads, requested):
        domain = ctx.call.domain
        work = MathWork(counts={"scatter": domain["refs"]*domain["width"], "references": domain["refs"]})
        return GradMap({k: ctx.grad(k, "EmbeddingGrad", {"dy": output_grads["y"], "ids": ctx.primal("ids")},
                                   work, {"sparse": True}) for k in requested})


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


class GroupedMatmulOp(OpDef):
    """Stacked matrices share widths. A list can freeze or share individual weights."""
    def schema(self):
        return OpSchema((Port("x"), Port("weights", many=True), discrete("offsets")),
                        (Port("y"),), {"rows": "tuple", "transpose_w": "bool", "layer": "count"})

    def infer(self, specs, attrs):
        rows = attrs.get("rows", ())
        x = specs["x"]
        weights = [v for key, v in specs.items() if key.name == "weights"]
        require(rows and all(type(i) is int and i >= 0 for i in rows) and sum(rows) == x.shape[0],
                "GroupedMatmul.x")
        require(specs["offsets"].shape == (len(rows)+1,), "GroupedMatmul.offsets")
        if len(weights) == 1 and len(weights[0].shape) == 3:
            require(weights[0].shape[0] == len(rows), "GroupedMatmul.weights")
        else:
            require(len(weights) == len(rows) and all(w.shape == weights[0].shape for w in weights)
                    and len(weights[0].shape) == 2, "GroupedMatmul.weights")
        k, n = weights[0].shape[-2:]
        if attrs.get("transpose_w"):
            k, n = n, k
        require(k == x.shape[1], "GroupedMatmul.weights")
        return result({"y": derived((sum(rows), n), x, *weights)}, rows=rows, k=k, n=n)

    def work(self, domain, attrs):
        rows, k, n = domain["rows"], domain["k"], domain["n"]
        return MathWork(2 * sum(rows) * k * n, {"active": sum(i > 0 for i in rows)}, "2*sum(rows)*k*n")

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
                                  {"group": key.index, "transpose_w": ctx.attrs.get("transpose_w", False)}, d)
        return GradMap(grads)


class SparseAttentionOp(OpDef):
    def schema(self):
        return OpSchema((Port("q"), Port("kv"), Port("compressed", optional=True), discrete("index"),
                         discrete("mask"), Port("positions", differentiable=False, optional=True)),
                        (Port("y"), discrete("stats")),
                        {"d": "count", "heads": "count", "window": "count", "scale": "number",
                         "pairs": "count", "compressed_pairs": "count", "scan": "count",
                         "kv_rows": "count", "rotary": "count", "layer": "count"})

    def infer(self, specs, attrs):
        q, kv, comp = specs["q"], specs["kv"], specs["compressed"]
        d, heads = attrs["d"], attrs["heads"]
        pairs = attrs["pairs"]
        cp = attrs.get("compressed_pairs", 0)
        require(d > 0 and q.shape[1] == d*heads and kv.shape[1] % d == 0, "SparseAttention.q")
        require(cp <= pairs and (not cp or comp is not None), "SparseAttention.compressed")
        require(comp is None or comp.shape[1] == d, "SparseAttention.compressed")
        require(attrs.get("scan", pairs) >= pairs, "SparseAttention.scan")
        return result({"y": derived(q.shape, q, kv, comp),
                       "stats": TensorSpec((q.shape[0], heads), "FP32", False)},
                      d=d, pairs=pairs, compressed_pairs=cp, scanned=attrs.get("scan", pairs),
                      kv_rows=attrs.get("kv_rows"), rows=q.shape[0]*heads)

    def work(self, domain, attrs):
        p, d = domain["pairs"], domain["d"]
        return MathWork(4*d*p, {"exp": p, "row_stats": domain.dims.get("rows", 0)}, "4*d*pairs")

    @staticmethod
    def rebuild_work(domain):
        return MathWork(2*domain["d"]*domain["pairs"], expression="2*d*pairs")

    def vjp(self, ctx, output_grads, requested):
        reads = {k: ctx.primal(k) for k, v in ctx.call.inputs.items() if v is not None}
        reads.update({"stats": ctx.result("stats"), "dy": output_grads["y"]})
        d = ctx.call.domain
        p, cp, width = d["pairs"], d["compressed_pairs"], d["d"]
        pairs = {"q": p, "kv": p-cp, "compressed": cp}
        grads = {}
        # dP is common to dQ and dK. Charge it once, even if Q is frozen.
        need_dp = True
        for key in requested:
            cost = (2 if key.name == "q" else 4)*width*pairs[key.name]
            if need_dp:
                cost += 2*width*p
                need_dp = False
            work = MathWork(cost, {"pairs": pairs[key.name]}, "dP once + dQ or dK,dV")
            grads[key] = ctx.grad(key, "SparseGrad", reads, work, {"target": key.name})
        return GradMap(grads)


class SwiGLUOp(OpDef):
    def schema(self):
        return OpSchema((Port("gate"), Port("up")), (Port("y"),), {})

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
        return GradMap(grads)


class SegmentOp(OpDef):
    """Row grouping, compression, map back to token positions, or visual merge."""
    def schema(self):
        return OpSchema((Port("x"), discrete("map")), (Port("y"),),
                        {"rows": "count", "references": "count", "nonempty": "count", "kind": "str"})

    def infer(self, specs, attrs):
        x = specs["x"]
        rows, refs = attrs["rows"], attrs["references"]
        nonempty = attrs.get("nonempty", rows)
        require(nonempty <= min(refs, rows) and prod(specs["map"].shape) >= refs, "Segment.map")
        return result({"y": derived((rows, x.shape[1]), x)}, rows=rows, refs=refs,
                      width=x.shape[1], nonempty=nonempty)

    def work(self, domain, attrs):
        return MathWork(counts={"add": (domain["refs"] - domain["nonempty"])*domain["width"],
                                "read_rows": domain["refs"]})

    def vjp(self, ctx, output_grads, requested):
        reads = {"dy": output_grads["y"], "map": ctx.primal("map")}
        return GradMap({k: ctx.grad(k, "InverseSegment", reads,
                                   MathWork(counts={"map": ctx.call.domain["refs"]}), ctx.attrs)
                        for k in requested})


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


class IndexOp(OpDef):
    """Discrete top-k selection. An auxiliary continuous score loss requires its own declaration."""
    def schema(self):
        return OpSchema((discrete("q"), discrete("keys"), discrete("candidates")), (discrete("index"),),
                        {"pairs": "count", "width": "count", "heads": "count", "k": "count",
                         "layer": "count", "scan": "count"})

    def infer(self, specs, attrs):
        m, w = specs["q"].shape
        require(w == attrs["width"]*attrs["heads"], "Index.q")
        require(specs["keys"].shape[1] == w, "Index.keys")
        return result({"index": TensorSpec((m, attrs["k"]), "int32", False)},
                      pairs=attrs["pairs"], d=attrs["width"], scanned=attrs.get("scan", attrs["pairs"]), m=m)

    def work(self, domain, attrs):
        return MathWork(2*domain["pairs"]*domain["d"],
                        {"topk": domain["m"], "candidates": domain["pairs"]}, "2*d*pairs")


def default_registry():
    return OpRegistry({
        "Linear": LinearOp(), "Add": AddOp(), "Reduce": ReduceOp(), "Loss": LossOp(),
        "RMSNorm": RMSNormOp(), "View": ViewOp(), "Copy": CopyOp(), "Embedding": EmbeddingOp(),
        "Router": RouterOp(), "Dispatch": DispatchOp(), "Combine": CombineOp(),
        "GroupedMatmul": GroupedMatmulOp(), "SparseAttention": SparseAttentionOp(),
        "SwiGLU": SwiGLUOp(), "Segment": SegmentOp(), "Mix": MixOp(), "Index": IndexOp(),
    })
