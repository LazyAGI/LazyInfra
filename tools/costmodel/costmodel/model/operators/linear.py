"""Dense projections and grouped matrix products."""
from ..graph import Extent
from .common import gemm
from .registry import OpDef


class LinearOp(OpDef):
    compatible_rules = "dense_projection"
    traits = dict(matrix=True, projection="y", partial="row",
                  partition=dict(axis="m", inputs=("x",)))

    def work(self, domain, attrs):
        m, k, n = (domain[i] for i in ("m", "k", "n"))
        counts = {"add": m * n} if domain.dims.get("bias") else {}
        return gemm(m, k, n, counts=counts)


class GroupedMatmulOp(OpDef):
    """Stacked matrices share widths. A list can freeze or share individual weights."""
    traits = dict(matrix=True, grouped=True)

    def work(self, domain, attrs):
        rows, k, n = domain["rows"], domain["k"], domain["n"]
        if isinstance(domain.dims.get("m"), Extent):
            return gemm(domain["m"], k, n, counts={"active": Extent("active", (rows,))})
        return gemm(sum(rows), k, n, counts={"active": sum(i > 0 for i in rows)},
                    expression="2*sum(rows)*k*n")
