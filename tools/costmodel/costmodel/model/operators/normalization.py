"""Root-mean-square normalization."""
from ..graph import MathWork
from .registry import OpDef


class RMSNormOp(OpDef):
    traits = dict(sp=True, input_dims=("m", "h"))

    def work(self, domain, attrs):
        m, h = domain["m"], domain["h"]
        return MathWork(counts={"square": m*h, "add": m*(h-1), "rsqrt": m,
                                "mean": m, "epsilon": m, "mul": 2*m*h})
