"""Residual addition and iterative multi-stream mixing."""
from ..graph import MathWork
from .registry import OpDef


class AddOp(OpDef):
    traits = dict(sp=True)

    def work(self, domain, attrs):
        return MathWork(counts={"add": domain["size"]})


class MixOp(OpDef):

    def work(self, domain, attrs):
        m, s, h = domain["m"], domain["s"], domain["h"]
        reductions = m*s*domain["rounds"]
        return MathWork(counts={"row_reduce": reductions, "column_reduce": reductions,
                                "normalize": 2*reductions*s, "mix_mul": m*h*s*(s+1),
                                "mix_add": m*h*(s-1)*(s+1)})
