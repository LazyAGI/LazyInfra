"""Sparse attention and discrete index selection."""
from ..graph import Extent, GradMap, MathWork, OpSchema, Port, TensorSpec
from .common import derived, discrete, require, result
from .registry import BuiltinOp


class SparseAttentionOp(BuiltinOp):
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
        require(d > 0 and q.shape[1] == d*heads and kv.shape[1] % d == 0, "SparseAttention.q")
        if not isinstance(pairs, Extent):
            require(cp <= pairs and (not cp or comp is not None), "SparseAttention.compressed")
            require(attrs.get("scan", pairs) >= pairs, "SparseAttention.scan")
        require(comp is None or comp.shape[1] == d, "SparseAttention.compressed")
        return result({"y": derived(q.shape, q, kv, comp),
                       "stats": TensorSpec((q.shape[0], heads), "FP32", False)},
                      d=d, pairs=pairs, compressed_pairs=cp, scanned=attrs.get("scan", pairs),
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
            cost = (2 if key.name == "q" else 4)*width*pairs[key.name]
            counts = {"pairs": pairs[key.name]}
            if need_dp:
                cost += 2*width*p
                counts["rotary"] = d["rotary"]
                need_dp = False
            work = MathWork(cost, counts, "dP once + dQ or dK,dV")
            grads[key] = ctx.grad(key, "SparseGrad", reads, work, {"target": key.name},
                                  context=self.traits["context"])
        return GradMap(grads)


class IndexOp(BuiltinOp):
    """Discrete top-k selection. An auxiliary continuous score loss requires its own declaration."""
    traits = dict(scan_pairs=True)
    signature = OpSchema((discrete("q"), discrete("keys"), discrete("candidates"),
                          Port("weights", optional=True, differentiable=False)), (discrete("index"),),
                         {"pairs": "count", "width": "count", "heads": "count", "k": "count",
                          "layer": "count", "scan": "count"})

    def infer(self, specs, attrs):
        m, w = specs["q"].shape
        require(w == attrs["width"]*attrs["heads"], "Index.q")
        require(specs["keys"].shape[1] in (w, attrs["width"]), "Index.keys")
        return result({"index": TensorSpec((m, attrs["k"]), "int32", False)},
                      pairs=attrs["pairs"], d=attrs["width"], scanned=attrs.get("scan", attrs["pairs"]), m=m)

    def work(self, domain, attrs):
        return MathWork(2*domain["pairs"]*domain["d"],
                        {"topk": domain["m"], "candidates": domain["pairs"]}, "2*d*pairs")
