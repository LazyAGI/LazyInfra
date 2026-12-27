"""Gated feed-forward activations."""
from ..graph import MathWork
from .registry import OpDef


class SwiGLUOp(OpDef):

    def work(self, domain, attrs):
        return MathWork(counts={"sigmoid": domain["size"], "mul": 2*domain["size"]})
