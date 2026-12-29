"""Attention, rotary positions and discrete index selection."""
from ..graph import MathWork, TensorSpec
from .common import OpSchema, Port, concrete, derived, discrete, require, result
from .registry import OpDef


class RotaryTableOp(OpDef):
    signature = OpSchema((discrete("positions"),), (discrete("table"),), {"width": "count"})

    def infer(self, specs, attrs):
        m, = specs["positions"].shape
        d = attrs["width"]
        require(d > 0 and d % 2 == 0, "RotaryTable.width")
        return result({"table": TensorSpec((m, 2, d), "parameter", False)}, angles=m * (d // 2))

    def work(self, domain, attrs):
        n = domain["angles"]
        return MathWork(2*n, {"sin": 2*n, "cos": 2*n, "cast": 4*n})


class ChannelPoolOp(OpDef):
    """Normalize logits along each segment, independently per feature channel."""
    signature = OpSchema((Port("values"), Port("scores"), discrete("map")), (Port("y"),),
                         {"rows": "count", "references": "count"})
    check_bound = True

    def infer(self, specs, attrs):
        values, scores = specs["values"], specs["scores"]
        rows, refs = attrs["rows"], attrs["references"]
        require(len(values.shape) == 2 and values.shape == scores.shape, "ChannelPool.inputs")
        if concrete(rows, refs):
            require(rows <= refs and specs["map"].shape == (refs, 2), "ChannelPool.map")
        width = values.shape[1]
        return result({"y": derived((rows, width), values, scores)}, rows=rows, refs=refs, width=width)

    def work(self, domain, attrs):
        # Max, shift, exp, sum, normalize, weighted value and sum.
        elements = domain["refs"]*domain["width"]
        reductions = (domain["refs"]-domain["rows"])*domain["width"]
        return MathWork(counts={"softmax": 3*elements + 2*reductions, "pool": elements + reductions})

    def vjp(self, ctx, output_grads, requested):
        d = ctx.call.domain
        n = d["refs"]*d["width"]
        grads = {}
        for key in requested:
            # Rebuild probabilities and use dscore = dy * p * (value - pooled).
            reads = {"dy": output_grads["y"], "scores": ctx.primal("scores"), "map": ctx.primal("map")}
            work = 6*n - 2*d["rows"]*d["width"]
            if key.name == "scores":
                reads.update(values=ctx.primal("values"), pooled=ctx.result("y"))
                work += 2*n
            grads[key] = ctx.grad(key, "ChannelPoolGrad", reads, MathWork(counts={"pool": work}),
                                  {"target": key.name})
        return grads


class PackedAttentionOp(OpDef):
    """Bidirectional attention over independent segments with a joint QKV projection."""
    signature = OpSchema((Port("qkv"),), (Port("y"), discrete("lse")),
                         {"heads": "count", "d": "count", "pairs": "count", "rotary": "count"})

    def infer(self, specs, attrs):
        qkv = specs["qkv"]
        rows, width = qkv.shape
        heads, d, rotary = attrs["heads"], attrs["d"], attrs.get("rotary", 0)
        require(heads > 0 and d > 0 and width == 3*heads*d, "PackedAttention.qkv")
        require(rotary <= d and rotary % 2 == 0, "PackedAttention.rotary")
        return result({"y": derived((rows, heads*d), qkv), "lse": TensorSpec((rows, heads), "FP32", False)},
                      pairs=attrs["pairs"], heads=heads, d=d, rows=rows, rotary=rotary)

    def work(self, domain, attrs):
        # Pairs count ordered, same-segment pairs across all heads.
        pairs = domain["pairs"]
        rotary = 6*domain["rows"]*domain["heads"]*domain["rotary"]
        return MathWork(4*domain["d"]*pairs, {"softmax": pairs, "rotary": rotary})

    def vjp(self, ctx, output_grads, requested):
        reads = dict(qkv=ctx.primal("qkv"), y=ctx.result("y"), lse=ctx.result("lse"), dy=output_grads["y"])
        d = ctx.call.domain
        # Reconstruct scores from Q,K and the log-normalizers, then form dP, dV, dQ and dK.
        work = MathWork(10*d["d"]*d["pairs"], {"softmax_grad": d["pairs"],
                                             "rotary": ctx.call.work.counts["rotary"]})
        return {k: ctx.grad(k, "PackedAttentionGrad", reads, work, ctx.attrs) for k in requested}


class DenseAttentionOp(OpDef):
    """Masked, materialized attention. KV projection width is independent of the query width."""
    traits = dict(context=("k", "v"))
    signature = OpSchema((Port("q"), Port("k"), Port("v"), discrete("rotary"), discrete("mask")),
                         (Port("y"), discrete("probabilities", optional=True), discrete("softmax", optional=True)),
                         {"heads": "count", "kv_heads": "count", "d": "count"})

    @staticmethod
    def dimensions(specs, attrs):
        q, k, v = specs["q"], specs["k"], specs["v"]
        m, width = q.shape
        h, kv, d = (attrs[name] for name in ("heads", "kv_heads", "d"))
        require(d > 0 and h >= kv > 0 and h % kv == 0 and width == h*d, "DenseAttention.heads")
        require(k.shape == v.shape == (m, kv*d) and q.dtype == k.dtype == v.dtype, "DenseAttention.kv")
        return derived(q.shape, q, k, v), m, h, kv, d

    def infer(self, specs, attrs):
        y, m, h, kv, d = self.dimensions(specs, attrs)
        rows, length = specs["mask"].shape
        require(length and rows == m and specs["rotary"].shape == (m, 2, d), "DenseAttention.mask")
        scores = (m, h, length)
        return result({"y": y, "probabilities": TensorSpec(scores, y.dtype, False),
                       "softmax": TensorSpec(scores, "FP32", False)}, m=m, length=length, heads=h, kv=kv, d=d)

    def work(self, domain, attrs):
        m, length, h, kv, d = (domain[k] for k in ("m", "length", "heads", "kv", "d"))
        pairs = m * length * h
        if "gradients" in attrs:
            keys = attrs["gradients"]
            dp = "q" in keys or "k" in keys
            rotary = 3*m*d*((h if "q" in keys else 0) + (kv if "k" in keys else 0))
            return MathWork(2*d*pairs*(len(keys) + int(dp)),
                            {"softmax_grad": pairs if dp else 0, "rotary": rotary,
                             "kv_reduce": m*d*(h-kv)*len(set(keys) & {"k", "v"})})
        rotary = m * (h + kv) * d * 3
        return MathWork(4*d*pairs, {"exp": pairs, "scale": pairs, "mask": pairs, "rotary": rotary})

    def vjp(self, ctx, output_grads, requested):
        # Compute the shared score gradient once. Both softmax outputs survive until the backward.
        keys = tuple(k.name for k in requested)
        reads = dict(dy=output_grads["y"], probabilities=ctx.result("probabilities"))
        if "q" in keys or "k" in keys:
            reads.update(softmax=ctx.result("softmax"), v=ctx.primal("v"), rotary=ctx.primal("rotary"))
        if "q" in keys:
            reads["k"] = ctx.primal("k")
        if "k" in keys:
            reads["q"] = ctx.primal("q")
        return self.gradient(ctx, reads, requested)

    def gradient(self, ctx, reads, requested):
        keys = tuple(k.name for k in requested)
        attrs = dict(ctx.attrs, gradients=keys)
        outputs = {k.name: ctx.spec(k).gradient() for k in requested}
        grads = ctx.builder.append(ctx.call.op + "Grad", reads, attrs, outputs, ctx.call.domain,
                                   self.work(ctx.call.domain, attrs), forward=ctx.call.id, module=ctx.call.module,
                                   traits=dict(self.traits, work_key=ctx.call.key, direction="dx"))
        ctx.builder.metadata.setdefault("precision_gradients", {})[grads[keys[0]].value_id.node] = "dx"
        return {k: grads[k.name] for k in requested}


class CausalSDPAOp(DenseAttentionOp):
    """Fused causal attention with precomputed rotary positions and score recomputation."""
    signature = OpSchema((Port("q"), Port("k"), Port("v"), discrete("rotary")),
                         (Port("y"), discrete("lse", optional=True)),
                         dict(DenseAttentionOp.signature.attrs, length="count"))

    def infer(self, specs, attrs):
        y, m, h, kv, d = self.dimensions(specs, attrs)
        length = attrs["length"]
        require(length and specs["rotary"].shape == (length, d), "CausalSDPA.rotary")
        return result({"y": y, "lse": TensorSpec((m, h), "FP32", False)},
                      m=m, length=length, heads=h, kv=kv, d=d)

    def work(self, domain, attrs):
        m, length, h, kv, d = (domain[k] for k in ("m", "length", "heads", "kv", "d"))
        # Each product costs 2*d per unmasked pair, including the diagonal.
        product = m * h * (length + 1) * d
        if "gradients" in attrs:
            keys = set(attrs["gradients"])
            products = 1 + len(keys) + int(bool(keys & {"q", "k"}))
            rotary = 3*m*d*((h if "q" in keys else 0) + (kv if "k" in keys else 0))
            return MathWork(products * product, {"softmax_grad": m*h, "rotary": rotary,
                            "kv_reduce": m*d*(h-kv)*len(keys & {"k", "v"})})
        return MathWork(2 * product, {"softmax_rows": m*h, "rotary": 3*m*d*(h+kv)})

    def vjp(self, ctx, output_grads, requested):
        through_scores = any(k.name != "v" for k in requested)
        names = ("q", "k", "v", "rotary") if through_scores else ("q", "k", "rotary")
        reads = {name: ctx.primal(name) for name in names}
        reads["dy"] = output_grads["y"]
        if through_scores:
            reads["y"] = ctx.result("y")
        reads["lse"] = ctx.result("lse")
        return self.gradient(ctx, reads, requested)


def _scan(attrs, op):
    pairs = attrs["pairs"]
    scan = attrs.get("scan", pairs)
    require(not concrete(pairs, scan) or scan >= pairs, f"{op}.scan")
    return scan


class SparseAttentionOp(OpDef):
    check_bound = True
    traits = dict(context=("kv", "compressed", "index"), scan_pairs=True)
    signature = OpSchema((Port("q"), Port("kv"), Port("compressed", optional=True), discrete("index"),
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
        require(len(q.shape) == len(kv.shape) == 2 and d > 0 and heads > 0 and q.shape[1] == d*heads
                and kv.shape[1] > 0 and kv.shape[1] % d == 0 and attrs.get("rotary", 0) <= d, "SparseAttention.q")
        require(comp is None or len(comp.shape) == 2 and comp.shape[1] == d, "SparseAttention.compressed")
        require(comp is not None or not concrete(cp) or not cp, "SparseAttention.compressed")
        require(not concrete(cp, pairs) or cp <= pairs, "SparseAttention.compressed")
        sink = specs.get("sink")
        require(sink is None or sink.shape == (heads,), "SparseAttention.sink")
        return result({"y": derived(q.shape, q, kv, comp, sink),
                       "stats": TensorSpec((q.shape[0], heads), "FP32", False)},
                      d=d, pairs=pairs, compressed_pairs=cp, scanned=_scan(attrs, "SparseAttention"),
                      kv_rows=attrs.get("kv_rows"), rows=q.shape[0]*heads,
                      rotary=3*q.shape[0]*(heads+1)*attrs.get("rotary", 0))

    def work(self, domain, attrs):
        p, d = domain["pairs"], domain["d"]
        return MathWork(4*d*p, {"exp": p, "row_stats": domain.dims.get("rows", 0),
                                "rotary": domain.dims.get("rotary", 0)}, "4*d*pairs")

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
            if key.name == "sink":
                # dS_h = -sum_i exp(s_h - lse_ih) * dot(dO_ih, O_ih).
                inputs = dict(sink=ctx.primal("sink"), stats=ctx.result("stats"),
                              y=ctx.result("y"), dy=output_grads["y"])
                grads[key] = ctx.grad(key, "AttentionSinkGrad", inputs, MathWork(d["rows"]*(2*width+3)))
                continue
            cost = (2 if key.name == "q" else 4)*width*pairs[key.name]
            counts = {"pairs": pairs[key.name]}
            if need_dp:
                cost += 2*width*p
                counts["rotary"] = d["rotary"]
                need_dp = False
            work = MathWork(cost, counts, "dP once + dQ or dK,dV")
            grads[key] = ctx.grad(key, "SparseGrad", reads, work, {"target": key.name},
                                  context=self.traits["context"])
        return grads


class SparseAttentionWithSinkOp(SparseAttentionOp):
    """A separate signature preserves the serialized input ports of legacy attention."""
    base = SparseAttentionOp.signature
    signature = OpSchema((*base.inputs, Port("sink")), base.outputs, base.attrs)


class IndexOp(OpDef):
    """Discrete top-k selection. An auxiliary continuous score loss requires its own declaration."""
    check_bound = True
    traits = dict(scan_pairs=True)
    signature = OpSchema((discrete("q"), discrete("keys"), discrete("candidates"),
                          Port("weights", optional=True, differentiable=False)), (discrete("index"),),
                         {"pairs": "count", "width": "count", "heads": "count", "k": "count",
                          "layer": "count", "scan": "count"})

    def infer(self, specs, attrs):
        m, w = specs["q"].shape
        require(w > 0 and w == attrs["width"]*attrs["heads"], "Index.q")
        keys = specs["keys"].shape
        require(len(keys) == 2 and keys[1] in (w, attrs["width"]), "Index.keys")
        return result({"index": TensorSpec((m, attrs["k"]), "int32", False)},
                      pairs=attrs["pairs"], d=attrs["width"], scanned=_scan(attrs, "Index"), m=m)

    def work(self, domain, attrs):
        return MathWork(2*domain["pairs"]*domain["d"],
                        {"topk": domain["m"], "candidates": domain["pairs"]}, "2*d*pairs")
