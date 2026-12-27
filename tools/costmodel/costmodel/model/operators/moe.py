"""Expert routing, dispatch and weighted output combination."""
from ..graph import MathWork
from .registry import OpDef


class RouterOp(OpDef):
    traits = dict(router=True)

    def work(self, domain, attrs):
        m, e, k = (domain[i] for i in ("m", "e", "k"))
        return MathWork(counts={"topk": m, "candidates": m*e, "compare": m*sum(e-i-1 for i in range(k)),
                                "exp": m*k, "add": m*(k-1), "reciprocal": m, "mul": m*k})


class DispatchOp(OpDef):
    traits = dict(route_port="expert_input")

    def work(self, domain, attrs):
        return MathWork(counts={"bucket": domain["size"], "permute": domain["size"]*domain["h"]})


class CombineOp(OpDef):
    traits = dict(route_port="weighted_output")

    def work(self, domain, attrs):
        m, k, h = (domain[i] for i in ("m", "k", "h"))
        return MathWork(counts={"mul": m*k*h, "add": m*max(0, k-1)*h})
