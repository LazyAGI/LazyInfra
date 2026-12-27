"""Matrix work for local shards and optimizer iterations."""
from ..graph import MathWork


def gemm(m, k, n, *, matrices=1, counts=None, expression="2*m*k*n"):
    return MathWork(2 * m * k * n * matrices, counts, expression)
