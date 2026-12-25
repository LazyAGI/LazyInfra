"""Tensor layout, copying, reduction and row grouping."""
from math import prod

from ..graph import Extent, GradMap, MathWork, OpSchema, Port, ReplayRule
from .common import derived, discrete, input_tensor, require, result
from .registry import BuiltinOp


class ReduceOp(BuiltinOp):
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

    def work(self, domain, attrs):
        g, k = domain["g"], domain["k"]
        return MathWork(counts={"add": g * max(0, k - 1), "identity_writes": g if not k else 0})

    def vjp(self, ctx, output_grads, requested):
        return GradMap({k: ctx.grad(k, "Broadcast", {"dy": output_grads["y"]},
                                   MathWork(), ctx.attrs) for k in requested})


class ViewOp(BuiltinOp):
    traits = dict(alias=True)
    signature = OpSchema((Port("x"),), (Port("y"),),
                         {"shape": "tuple", "offset": "count", "strides": "tuple"})

    def infer(self, specs, attrs):
        x = specs["x"]
        shape = attrs.get("shape", x.shape)
        spec = derived(shape, x)
        strides = attrs.get("strides", ())
        offset = attrs.get("offset", 0)
        if strides:
            require(len(strides) == len(shape) and all(type(i) is int and i >= 0 for i in strides),
                    "View.strides")
            extent = 1 + sum((size - 1) * step for step, size in zip(strides, shape)) if prod(shape) else 0
        else:
            extent = prod(shape)
        if not isinstance(extent, Extent):
            require(offset + extent <= prod(x.shape), "View.x", offset + extent, prod(x.shape), "bounds")
        return result({"y": spec}, aliases={"y": "x"}, size=prod(shape))

    def work(self, domain, attrs):
        return MathWork()

    def replay_rule(self, call):
        return ReplayRule(True, ("x",))

    def vjp(self, ctx, output_grads, requested):
        strides = ctx.attrs.get("strides")
        name = "ScatterAdd" if strides else "InverseView"
        work = MathWork(counts={"scatter": ctx.call.domain["size"]}) if strides else MathWork()
        return GradMap({k: ctx.grad(k, name, {"dy": output_grads["y"]}, work, ctx.attrs)
                        for k in requested})


class CopyOp(BuiltinOp):
    signature = OpSchema((Port("x"),), (Port("y"),), {"dtype": "str"})

    def infer(self, specs, attrs):
        x = specs["x"]
        dtype = attrs.get("dtype", x.dtype)
        return result({"y": derived(x.shape, x, dtype=dtype, axes=x.axes)},
                      size=prod(x.shape), cast=dtype != x.dtype)

    def work(self, domain, attrs):
        size = domain["size"]
        return MathWork(counts={"read": size, "write": size, "cast": size if domain["cast"] else 0})

    def vjp(self, ctx, output_grads, requested):
        return GradMap({k: ctx.grad(k, "CopyGrad", {"dy": output_grads["y"]},
                                   self.work(ctx.call.domain, ctx.attrs), {"dtype": ctx.spec(k).dtype})
                        for k in requested})


class SegmentOp(BuiltinOp):
    """Row grouping, compression, map back to token positions, or visual merge."""
    signature = OpSchema((Port("x"), discrete("map")), (Port("y"),),
                         {"rows": "count", "references": "count", "nonempty": "count", "kind": "str"})

    def infer(self, specs, attrs):
        x = specs["x"]
        rows, refs = attrs["rows"], attrs["references"]
        nonempty = attrs.get("nonempty", rows)
        if not isinstance(refs, Extent):
            require(nonempty <= min(refs, rows) and prod(specs["map"].shape) >= refs, "Segment.map")
        return result({"y": derived((rows, x.shape[1]), x)}, rows=rows, refs=refs,
                      width=x.shape[1], nonempty=nonempty)

    def work(self, domain, attrs):
        return MathWork(counts={"add": (domain["refs"] - domain["nonempty"])*domain["width"],
                                "read_rows": domain["refs"]})

    def vjp(self, ctx, output_grads, requested):
        reads = {"dy": output_grads["y"], "map": ctx.primal("map")}
        return GradMap({k: ctx.grad(k, "InverseSegment", reads,
                                   MathWork(counts={"map": ctx.call.domain["refs"]}), ctx.attrs)
                        for k in requested})


def segment(builder, x, kind, rows, references, nonempty=None, *, mapping=None):
    """Build a row reduction using the given map or source/destination pairs."""
    if mapping is None:
        mapping = input_tensor(builder, kind, (references, 2))
    attrs = {"kind": kind, "rows": rows, "references": references}
    if nonempty is not None:
        attrs["nonempty"] = nonempty
    return builder.apply("Segment", {"x": x, "map": mapping}, attrs)["y"]
