"""Sparse attention and discrete index selection."""
from ..graph import MathWork
from .registry import OpDef


class SparseAttentionOp(OpDef):
    traits = dict(context=("kv", "compressed", "index"), scan_pairs=True)

    def work(self, domain, attrs):
        p, d = domain["pairs"], domain["d"]
        return MathWork(4*d*p, {"exp": p, "row_stats": domain.dims.get("rows", 0),
                                "rotary": domain.dims.get("rotary", 0)}, "4*d*pairs")

    @staticmethod
    def rebuild_work(domain):
        return MathWork(2*domain["d"]*domain["pairs"], expression="2*d*pairs")


class IndexOp(OpDef):
    """Discrete top-k selection. An auxiliary continuous score loss requires its own declaration."""
    traits = dict(scan_pairs=True)

    def work(self, domain, attrs):
        return MathWork(2*domain["pairs"]*domain["d"],
                        {"topk": domain["m"], "candidates": domain["pairs"]}, "2*d*pairs")
