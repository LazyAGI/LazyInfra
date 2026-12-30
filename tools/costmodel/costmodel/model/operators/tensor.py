"""Tensor layout, copying, reduction and row grouping."""
from math import prod

from ..graph import Extent, MathWork, ReplayRule, predecessors
from .common import OpSchema, Port, concrete, derived, discrete, require, result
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


class ExtendedAtenOp(OpDef):
    """Additional work rules for optional, unfused AOT reference imports."""
    views = ("transpose.int", "_unsafe_view.default", "unsqueeze.default", "squeeze.dim",
             "alias.default", "empty_like.default")
    elements = {
        "_to_copy.default": "cast", "clone.default": "copy", "fill.Scalar": "fill",
        "zeros.default": "fill", "zeros_like.default": "fill", "arange.start": "sequence",
        "mul.Scalar": "mul", "add.Scalar": "add", "sub.Tensor": "subtract",
        "div.Scalar": "div", "div.Tensor": "div", "neg.default": "neg",
        "pow.Tensor_Scalar": "pow", "rsqrt.default": "rsqrt", "sin.default": "sin",
        "cos.default": "cos", "sigmoid.default": "sigmoid", "silu.default": "silu",
        "embedding.default": "gather", "floor_divide.default": "floor_divide",
        "slice_backward.default": "scatter", "_softmax.default": "softmax",
        "_softmax_backward_data.default": "softmax_grad", "sort.stable": "sort",
    }
    supported = (*views, *elements, "mean.dim", "sum.dim_IntList", "bmm.default",
                 "embedding_dense_backward.default", "scatter.src", "topk.default")
    traits = dict(views=views, elements=elements)

    def work(self, domain, attrs):
        op = attrs["target"].removeprefix("aten.")
        size, source = domain["size"], domain["input"]
        if op in self.views:
            return MathWork()
        if op in self.elements:
            return MathWork(counts={self.elements[op]: size})
        if op == "bmm.default":
            return MathWork(2 * size * domain["k"], expression="2*batch*m*n*k")
        if op in ("sum.dim_IntList", "mean.dim"):
            counts = {"add": max(0, source - size)}
            if op == "mean.dim":
                counts["mean"] = size
            return MathWork(counts=counts)
        if op == "topk.default":
            return MathWork(counts={"topk": size, "candidates": source})
        if op == "scatter.src":
            return MathWork(counts={"scatter": domain["source"]})
        return MathWork(counts={"scatter": source, "add": source})


class ReduceOp(OpDef):
    check_bound = True
    traits = dict(reduce_axis=True)
    signature = OpSchema((Port("x"),), (Port("y"),), {"axis": "int", "identity": "number"})

    def infer(self, specs, attrs):
        x = specs["x"]
        axis = attrs.get("axis", -1)
        require(-len(x.shape) <= axis < len(x.shape), "Reduce.axis")
        axis %= len(x.shape)
        k = x.shape[axis]
        require(k or "identity" in attrs, "Reduce.x", k, "identity", "empty_set")
        shape = x.shape[:axis] + x.shape[axis + 1:]
        return result({"y": derived(shape, x)}, g=prod(shape), k=k)

    def template_work(self, domain, attrs):
        g, k = domain["g"], domain["k"]
        if isinstance(k, Extent):
            return MathWork(counts={"add": g * predecessors(k), "identity_writes": g * Extent("empty", (k,))})
        return self.work(domain, attrs)

    def work(self, domain, attrs):
        g, k = domain["g"], domain["k"]
        return MathWork(counts={"add": g * max(0, k - 1), "identity_writes": g if not k else 0})

    def vjp(self, ctx, output_grads, requested):
        return {k: ctx.grad(k, "Broadcast", {"dy": output_grads["y"]},
                           MathWork(), ctx.attrs) for k in requested}


class ViewOp(OpDef):
    check_bound = True
    traits = dict(alias=True)
    signature = OpSchema((Port("x"),), (Port("y"),),
                         {"shape": "tuple", "offset": "count", "strides": "tuple"})

    def infer(self, specs, attrs):
        x = specs["x"]
        shape = attrs.get("shape", x.shape)
        spec = derived(shape, x)
        strides = attrs.get("strides", ())
        offset = attrs.get("offset", 0)
        size, capacity = prod(shape), prod(x.shape)
        if strides:
            require(len(strides) == len(shape) and all(type(i) is int and i >= 0 for i in strides),
                    "View.strides")
        if concrete(size, capacity, offset):
            extent = 1 + sum((n - 1) * s for n, s in zip(shape, strides)) if strides and size else size
            require(offset + extent <= capacity, "View.x", offset + extent, capacity, "bounds")
        return result({"y": spec}, aliases={"y": "x"}, size=size)

    def work(self, domain, attrs):
        return MathWork()

    def replay_rule(self, call):
        return ReplayRule(True, ("x",))

    def vjp(self, ctx, output_grads, requested):
        strides = ctx.attrs.get("strides")
        name = "ScatterAdd" if strides else "InverseView"
        work = MathWork(counts={"scatter": ctx.call.domain["size"]}) if strides else MathWork()
        return {k: ctx.grad(k, name, {"dy": output_grads["y"]}, work, ctx.attrs)
                for k in requested}


class CopyOp(OpDef):
    signature = OpSchema((Port("x"),), (Port("y"),), {"dtype": "str"})

    def infer(self, specs, attrs):
        x = specs["x"]
        dtype = attrs.get("dtype", x.dtype)
        cast = dtype != x.dtype
        if cast and "parameter" in (x.dtype, dtype):
            cast = Extent("cast", (x.dtype if dtype == "parameter" else dtype,))
        return result({"y": derived(x.shape, x, dtype=dtype, axes=x.axes)},
                      size=prod(x.shape), cast=cast)

    def template_work(self, domain, attrs):
        work = self.work(domain, attrs)
        if isinstance(domain["cast"], Extent):
            return MathWork(counts=dict(work.counts, cast=domain["size"] * domain["cast"]))
        return work

    def work(self, domain, attrs):
        size = domain["size"]
        return MathWork(counts={"read": size, "write": size, "cast": size if domain["cast"] else 0})

    def vjp(self, ctx, output_grads, requested):
        return {k: ctx.grad(k, "CopyGrad", {"dy": output_grads["y"]},
                           ctx.call.work, {"dtype": ctx.spec(k).dtype}, work_key=ctx.call.key)
                for k in requested}


class SegmentOp(OpDef):
    """Row grouping, compression, map back to token positions, or visual merge."""
    check_bound = True
    signature = OpSchema((Port("x"), discrete("map")), (Port("y"),),
                         {"rows": "count", "references": "count", "nonempty": "count", "kind": "str"})

    def infer(self, specs, attrs):
        x = specs["x"]
        rows, refs = attrs["rows"], attrs["references"]
        nonempty = attrs.get("nonempty", rows)
        require(len(x.shape) == 2, "Segment.x")
        capacity = prod(specs["map"].shape)
        if concrete(nonempty, refs, rows, capacity):
            require(nonempty <= min(refs, rows) and capacity >= refs, "Segment.map")
        return result({"y": derived((rows, x.shape[1]), x)}, rows=rows, refs=refs,
                      width=x.shape[1], nonempty=nonempty)

    def work(self, domain, attrs):
        return MathWork(counts={"add": (domain["refs"] - domain["nonempty"])*domain["width"],
                                "read_rows": domain["refs"]})

    def vjp(self, ctx, output_grads, requested):
        reads = {"dy": output_grads["y"], "map": ctx.primal("map")}
        return {k: ctx.grad(k, "InverseSegment", reads,
                           MathWork(counts={"map": ctx.call.domain["refs"]}), ctx.attrs)
                for k in requested}


class SegmentWithMarkersOp(SegmentOp):
    """Scatter feature rows and learned delimiter vectors into one sequence."""
    signature = OpSchema((*SegmentOp.signature.inputs, Port("markers", many=True)),
                         SegmentOp.signature.outputs, SegmentOp.signature.attrs)

    def infer(self, specs, attrs):
        outputs, domain, aliases = super().infer(specs, attrs)
        markers = [value for key, value in specs.items() if key.name == "markers"]
        require(all(m.shape == (domain["width"],) for m in markers), "SegmentWithMarkers.width")
        outputs["y"] = derived(outputs["y"].shape, specs["x"], *markers)
        return outputs, domain, aliases
