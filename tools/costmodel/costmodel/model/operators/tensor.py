"""Tensor layout, copying, reduction and row grouping."""
from ..graph import MathWork, predecessors
from .registry import OpDef


class AtenOp(OpDef):
    """Operations whose full logical work follows directly from FX tensor sizes."""
    unscaled_revision = "c694082a8616f1f269c7825c6b295aeead6a806712f12217c15a5bdfc8350348"
    views = ("t.default", "expand.default", "slice.Tensor", "split.Tensor", "view.default", "detach.default")
    elements = {"ones_like.default": "fill", "new_zeros.default": "fill", "cat.default": "copy",
                "index_select.default": "gather", "rand_like.default": "random", "mul.Tensor": "mul",
                "add.Tensor": "add", "relu.default": "max", "threshold_backward.default": "select"}
    # Ordered row layouts are implementations of these ATen contracts. A fill
    # can fuse only with the unique consuming permutation or broadcast.
    row_layout = {"index_select.default":"gather", "index_add.default":"scatter",
                  "slice.Tensor":"split", "split.Tensor":"split", "cat.default":"concat",
                  "sum.default":"sum", "new_zeros.default":"zeros", "ones_like.default":"ones",
                  "expand.default":"broadcast"}
    supported = (*views, *elements, "index_add.default", "sum.default")
    traits = dict(views=views, elements=elements)

    def work(self, domain, attrs):
        operation = attrs["target"].removeprefix("aten.")
        if operation in self.views:
            return MathWork()
        if operation == "sum.default":
            return MathWork(counts={"add": predecessors(domain["input"])})
        rows = domain.dims.get("rows")
        local = sum(rows) * domain["width"] if isinstance(rows, tuple) else None
        if operation == "index_add.default":
            size = domain["source"] if local is None else local
            counts = {"scatter": size, "add": size}
        else:
            size = domain["size"] if local is None or operation == "new_zeros.default" else local
            counts = {self.elements[operation]: size}
        if "add" in counts and attrs.get("alpha", 1) != 1:
            return MathWork(2*size, dict(counts, mul=size), "alpha * source + destination")
        return MathWork(counts=counts)


class ReduceOp(OpDef):
    traits = dict(reduce_axis=True)

    def work(self, domain, attrs):
        g, k = domain["g"], domain["k"]
        return MathWork(counts={"add": g * max(0, k - 1), "identity_writes": g if not k else 0})


class ViewOp(OpDef):
    traits = dict(alias=True)

    def work(self, domain, attrs):
        return MathWork()


class CopyOp(OpDef):

    def work(self, domain, attrs):
        size = domain["size"]
        return MathWork(counts={"read": size, "write": size, "cast": size if domain["cast"] else 0})


class SegmentOp(OpDef):
    """Row grouping, compression, map back to token positions, or visual merge."""

    def work(self, domain, attrs):
        return MathWork(counts={"add": (domain["refs"] - domain["nonempty"])*domain["width"],
                                "read_rows": domain["refs"]})
