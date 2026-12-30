"""Atomic Op library. Methods manipulate specs, port symbols and cost records only."""

from dataclasses import replace
from math import ceil, prod
from typing import ClassVar

from costmodel.ir.contracts import (
    BITS,
    FLOAT,
    OPS,
    Access,
    EnumValue,
    Op,
    OwnerRef,
    Phase,
    combine,
    cuda,
    divide,
    require,
    strides,
    tc,
)

from . import transfer  # Registers explicit transfer Ops alongside the compute Ops.

__all__ = ["OPS", "EnumValue", "OwnerRef", "transfer"]


def segments(args):
    text = args.get("segments", "")
    return tuple(int(i) for i in text.split(",")) if text else ()


def contraction(x, args, mesh, group="tp"):
    """Dimension and ownership rule for ...k,kn->...n."""
    n = args["out"]
    k = x.shape[-1]
    how = args["tp"] if getattr(mesh, group) > 1 else "replicate"
    width_parts = segments(args)
    wlayout = {}
    y = x.width(n)
    if how == "column":
        require(x.at(group) == "R", f"{group} column needs R, declare g or CopyTP")
        wlayout[group] = "S-1"
        y = y.place(group, "S-1")
    elif how == "row":
        require(x.at(group) == "S-1", f"{group} row needs S(K)")
        require(not args.get("bias"), "row bias must be added after explicit reduction")
        require(not x.segments, "row needs a single partitioned K")
        wlayout[group] = "S-2"
        y = y.place(group, "P")
    else:
        require(x.at(group) not in ("P", "S-1"), "replicated contraction needs complete K")
    return (k, n), wlayout, replace(y, segments=width_parts), how


class Contract(Op, abstract=True):
    def gemm(self):
        *prefix, k = self.x.local(self.mesh)
        n = self.y.local(self.mesh)[-1]
        return 2 * prod(prefix) * k * n


class Linear(Contract):
    remat_axis = -1  # Megatron dim 0 in [N,K] corresponds to N here.
    options: ClassVar[dict] = {
        "out": int,
        "tp": ("replicate", "column", "row"),
        "bias": False,
        "weight_dtype": ("bf16", "fp16", "fp32", "fp8", "int8", "fp4"),
        "share": "",
        "segments": "",
    }
    group = "tp"

    def infer(self):
        require(self.x.dtype in FLOAT, "GEMM requires floating point input")
        shape, wlayout, y, how = contraction(self.x, self.args, self.mesh, self.group)
        w = self.param("W", shape, self.args["weight_dtype"], wlayout, y.segments)
        if how == "column":
            self.grad_layout["X"] = self.x.place(self.group, "P")
        if self.args["bias"]:
            self.param("B", (shape[1],), self.x.dtype, ({self.group: "S-1"} if how == "column" else {}))
        self.y = y
        self.work = tc(self.gemm(), self.x.dtype, w.dtype)
        if "B" in self.params:
            self.work.update(cuda(y.size(self.mesh), y.dtype))
        return y

    def backward(self, need, dy):
        if "X" in need:
            yield Phase(
                "Dgrad", ("dY", "W"), ("dX",), tc(self.gemm(), self.y.dtype, self.params["W"].dtype)
            )
        if "W" in need:
            yield Phase("Wgrad", ("X", "dY"), ("dW",), tc(self.gemm(), self.x.dtype, self.y.dtype))
        if "B" in need:
            yield Phase(
                "Bgrad",
                ("dY",),
                ("dB",),
                cuda(max(0, self.y.size(self.mesh) - self.params["B"].size(self.mesh))),
            )


class UpProj(Linear):
    options: ClassVar[dict] = Linear.options | {"tp": ("column", "replicate", "row")}


class DownProj(Linear):
    options: ClassVar[dict] = Linear.options | {"tp": ("row", "replicate", "column")}


class OutProj(DownProj):
    pass


class LMHead(Linear):
    pass


class PatchConv(Linear):
    """Non-overlapping flattened patches."""

    remat_axis = None


class MergeConv(PatchConv):
    pass


class QKV(Contract):
    remat_axis = -1
    options: ClassVar[dict] = {"dim": int, "tp": ("replicate", "column"), "bias": False}
    outputs = ("Q", "K", "V")

    def infer(self):
        dim = self.args["dim"]
        shape, layout, total, how = contraction(self.x, self.args | {"out": 3 * dim}, self.mesh)
        self.param("W", shape, layout=layout, segments=(dim,) * 3)
        if self.args["bias"]:
            self.param("B", (dim * 3,), layout=layout, segments=(dim,) * 3)
        if how == "column":
            self.grad_layout["X"] = self.x.place("tp", "P")
        self.work = tc(
            2 * self.x.size(self.mesh) * total.local(self.mesh)[-1], self.x.dtype, self.params["W"].dtype
        )
        if self.args["bias"]:
            self.work.update(cuda(total.size(self.mesh)))
        return (total.width(dim),) * 3

    def backward(self, need, dy):
        reads = list(dy)
        if "X" in need:
            reads.append("W")
        if "W" in need:
            reads.append("X")
        ops = 2 * self.x.size(self.mesh) * self.y.local(self.mesh)[-1] * len(dy)
        work = combine(
            tc(ops, self.y.dtype, self.params["W"].dtype) if "X" in need else {},
            tc(ops, self.x.dtype, self.y.dtype) if "W" in need else {},
        )
        if "B" in need:
            work.update(cuda(len(dy) * (self.y.size(self.mesh) - self.y.local(self.mesh)[-1])))
        yield Phase(
            "Backward",
            tuple(reads),
            tuple("d" + k for k in need),
            work,
            estimate="fused selected QKV gradients, dense contribution buffers",
        )


class MatMul(Contract):
    inputs = ("X", "Z")

    def infer(self):
        a, b = self.xs
        require(len(b.shape) == 2 and a.shape[-1] == b.shape[0], "contraction dimension mismatch")
        require(
            not b.layout and a.at("tp") not in ("P", "S-1"), "MatMul needs complete K and replicated RHS"
        )
        self.work = tc(2 * a.size(self.mesh) * b.shape[1], a.dtype, b.dtype)
        for group in a.layout:
            self.grad_layout["Z"] = self.grad_layout.get("Z", b).place(group, "P")
        return a.width(b.shape[1])

    def backward(self, need, dy):
        for k, other in (("X", "Z"), ("Z", "X")):
            if k in need:
                yield Phase("Grad" + k, ("dY", other), ("d" + k,), self.work)


class Elementwise(Op, abstract=True):
    factor = 1

    def infer(self):
        return self.x

    def backward(self, need, dy):
        yield Phase(
            "Backward",
            ("X", "dY"),
            ("dX",),
            cuda(2 * self.factor * self.x.size(self.mesh)),
            estimate="elementwise derivative coefficient",
        )


class Add(Elementwise):
    inputs = ("X", "Z")

    def infer(self):
        self.aligned(self.xs[1])
        return super().infer()

    def backward(self, need, dy):
        yield Phase(
            "Backward", aliases={"d" + k: {"source": "dY", "offset": 0, "strides": None} for k in need}
        )


class Mul(Elementwise):
    inputs = ("X", "Z")

    def infer(self):
        x, z = self.xs
        require(x.shape[:-1] == z.shape[:-1] and z.shape[-1] in (1, x.shape[-1]), "broadcast mismatch")
        if z.shape[-1] == 1 and x.shape[-1] != 1:
            for g, v in x.layout.items():
                if v == "S-1":
                    require(z.at(g) == "R", "broadcast expected R")
                    self.grad_layout["Z"] = self.grad_layout.get("Z", z).place(g, "P")
                else:
                    require(z.at(g) == v, "incompatible broadcast")
            require(all(g in x.layout for g in z.layout), "incompatible broadcast")
        else:
            require(x.layout == z.layout, "multiply layouts disagree")
        return super().infer()

    def backward(self, need, dy):
        reads = ["dY"]
        n = self.x.size(self.mesh)
        cost = n * len(need)
        if "X" in need:
            reads.append("Z")
        if "Z" in need:
            reads.append("X")
            cost += n - self.xs[1].size(self.mesh)
        yield Phase("Backward", tuple(reads), tuple("d" + k for k in need), cuda(cost))


class SiLU(Elementwise):
    factor = None

    def infer(self):
        self.work = cuda(3 * self.x.size(self.mesh), Exp=self.x.size(self.mesh))
        return super().infer()

    def backward(self, need, dy):
        e = self.x.size(self.mesh)
        yield Phase("Backward", ("X", "dY"), ("dX",), cuda(8 * e, Exp=e))


class Sigmoid(Elementwise):
    factor = None

    def infer(self):
        e = self.x.size(self.mesh)
        self.work = cuda(3 * e, Exp=e)
        return super().infer()

    def backward(self, need, dy):
        yield Phase("Backward", ("Y", "dY"), ("dX",), cuda(3 * self.y.size(self.mesh)))


class GELU(Elementwise):
    options: ClassVar[dict] = {"approx": ("exact", "tanh")}
    factor = 8
    estimate = "GELU approximation"


class Scale(Elementwise):
    options: ClassVar[dict] = {"factor": 1.0}

    def backward(self, need, dy):
        yield Phase("Backward", ("dY",), ("dX",), self.work)


class Clamp(Elementwise):
    options: ClassVar[dict] = {"limit": int, "upper_only": False}


class Normalize(Op, abstract=True):
    def infer(self):
        x = self.x
        group = self.args.get("group") or x.shape[-1]
        width = x.local(self.mesh)[-1]
        blocks = divide(width, group)
        self.rows = prod(x.local(self.mesh)[:-1]) * blocks
        self.elements = x.size(self.mesh)
        self.group = group
        return x

    def stats(self, name):
        x = self.x
        s = x.width(divide(x.shape[-1], self.group), dtype="fp32")
        if x.shape[-1] == self.group:
            s = s.with_shape(*x.shape[:-1])
        self.aux[name] = s


class RMSNorm(Normalize):
    options: ClassVar[dict] = {"group": 0, "affine": ("group", "channel"), "share": ""}

    def infer(self):
        x = super().infer()
        shared = self.args["affine"] == "group"
        layout = {} if shared else {g: v for g, v in x.layout.items() if v == "S-1"}
        self.param("W", (self.group if shared else x.shape[-1],), layout=layout)
        self.stats("rstd")
        self.work = cuda(4 * self.elements + self.rows, Rsqrt=self.rows)
        return x

    def forward(self, need, dy):
        return Phase("Forward", ("X", "W"), ("Y", Access("rstd", when=bool(need))), self.work)

    def backward(self, need, dy):
        e = self.elements
        n = self.params["W"].size(self.mesh)
        cost = 7 * e if "X" in need else 0
        reads = ("X", "rstd", "dY", Access("W", when="X" in need))
        if "W" in need:
            cost += max(0, (2 if "X" in need else 3) * e - n)
        yield Phase("Backward", reads, tuple("d" + k for k in need), cuda(cost))


class LayerNorm(Normalize):
    def infer(self):
        x = super().infer()
        self.param("W", (self.group,))
        self.param("B", (self.group,))
        self.stats("mean")
        self.stats("rstd")
        self.work = cuda(7 * self.elements, Rsqrt=self.rows)
        return x

    def backward(self, need, dy):
        yield Phase(
            "Backward",
            ("X", "W", "mean", "rstd", "dY"),
            tuple("d" + k for k in need),
            cuda(12 * self.elements),
            estimate="fused layer normalization",
        )


class Softmax(Normalize):
    def infer(self):
        x = super().infer()
        e, r = self.elements, self.rows
        self.work = cuda(3 * e - r, Exp=e, Compare=e - r)
        return x

    def backward(self, need, dy):
        yield Phase("Backward", ("Y", "dY"), ("dX",), cuda(4 * self.elements - self.rows))


class GatedNorm(Normalize):
    inputs = ("X", "Gate")
    options: ClassVar[dict] = {"group": int}

    def infer(self):
        x = super().infer()
        self.aligned(self.xs[1])
        self.param("W", (self.group,))
        self.stats("rstd")
        self.work = cuda(8 * self.elements, Rsqrt=self.rows, Exp=self.elements)
        return x

    def backward(self, need, dy):
        yield Phase(
            "Backward",
            ("X", "Gate", "W", "rstd", "dY"),
            tuple("d" + k for k in need),
            cuda(17 * self.elements, Exp=self.elements),
            estimate="fused gated normalization",
        )


class Split(Op):
    options: ClassVar[dict] = {"left": int}
    outputs = ("Left", "Right")

    def widths(self):
        return self.args["left"], self.x.shape[-1] - self.args["left"]

    def infer(self):
        x = self.x
        widths = self.widths()
        require(sum(widths) == x.shape[-1] and min(widths) > 0, "split widths")
        if "S-1" in x.layout.values():
            require(widths == x.segments, "feature split requires explicitly segmented projection")
        outs = tuple(x.width(w) for w in widths)
        offset = 0
        for k, v in zip(self.outputs, outs):
            self.view(k, "X", offset, strides(x.local(self.mesh)))
            offset += v.local(self.mesh)[-1]
        return outs

    def backward(self, need, dy):
        yield Phase(
            "Backward",
            tuple(dy),
            ("dX",),
            estimate="materialized gradient reassembly, zero fill missing regions",
        )


class SplitQKV(Split):
    options: ClassVar[dict] = {"q": int, "k": int, "v": int}
    outputs = ("Q", "K", "V")

    def widths(self):
        return tuple(self.args[k] for k in ("q", "k", "v"))


class SplitAxes(Split):
    options: ClassVar[dict] = {"head": int}

    def infer(self):
        h = self.args["head"]
        x = self.x
        d = divide(h, 2)
        heads = divide(x.shape[-1], h)
        y = x.with_shape(*x.shape[:-1], heads, d)
        for g, v in x.layout.items():
            if v == "S-1":
                y = y.place(g, "S-2")
        stride = strides(x.local(self.mesh))[:-1] + (h, 1)
        self.view("Left", "X", 0, stride)
        self.view("Right", "X", d, stride)
        return y, y


class FlattenHeads(Op):
    def infer(self):
        x = self.x
        y = x.with_shape(*x.shape[:-2], prod(x.shape[-2:]))
        for g, v in x.layout.items():
            if v == "S-2":
                y = y.place(g, "S-1")
        return y

    def backward(self, need, dy):
        yield Phase("Backward", tuple(dy), ("dX",))


class JoinAxes(FlattenHeads):
    inputs = ("X", "Z")
    options: ClassVar[dict] = {"head": int}

    def infer(self):
        self.aligned(self.xs[1])
        require(self.x.shape[-1] * 2 == self.args["head"], "head split mismatch")
        y = super().infer()
        return y.width(2 * y.shape[-1])

    def backward(self, need, dy):
        yield Phase("Backward", tuple(dy), tuple("d" + k for k in need))


class Concat(Op):
    inputs = ("X", "Z")

    def infer(self):
        for z in self.xs[1:]:
            require(
                self.x.shape[:-1] == z.shape[:-1]
                and self.x.layout == z.layout
                and self.x.dtype == z.dtype,
                "concat type/layout mismatch",
            )
        return self.x.width(sum(t.shape[-1] for t in self.xs))

    def backward(self, need, dy):
        yield Phase("Backward", tuple(dy), tuple("d" + k for k in need))


class Concat3(Concat):
    inputs = ("X", "Z", "T")


class Pack(Concat):
    def infer(self):
        x, z = self.xs
        require(
            x.layout == z.layout and x.shape[:1] + x.shape[2:] == z.shape[:1] + z.shape[2:],
            "Pack requires compatible tokens",
        )
        require(x.dtype == z.dtype or {x.dtype, z.dtype} == {"fp8", "fp4"}, "Pack dtype mismatch")
        dtype = x.dtype if BITS[x.dtype] >= BITS[z.dtype] else z.dtype
        if x.dtype != z.dtype:
            self.work = cuda(0, Convert=z.size(self.mesh))
            self.estimate = "convert packed low-bit branch to wider format"
        return x.with_shape(x.shape[0], x.shape[1] + z.shape[1], *x.shape[2:], dtype=dtype)


class Unpack(Split):
    inputs = ("X", "Prefix")
    options: ClassVar[dict] = {}
    metadata = (1,)

    def infer(self):
        x, prefix = self.xs
        require(x.shape[0] == prefix.shape[0] and x.shape[1] >= prefix.shape[1], "invalid unpack extent")
        n = prefix.shape[1]
        shape = x.local(self.mesh)
        self.view("Left", "X", 0, strides(shape))
        self.view("Right", "X", prefix.local(self.mesh)[1] * prod(shape[2:]), strides(shape))
        return tuple(x.with_shape(x.shape[0], length, *x.shape[2:]) for length in (n, x.shape[1] - n))


class TokenSlice(Op, abstract=True):
    def backward(self, need, dy):
        yield Phase("Backward", tuple(dy), ("dX",), estimate="scatter to zero-initialized gradient")


class LastToken(TokenSlice):
    options: ClassVar[dict] = {}

    def infer(self):
        x = self.x
        n = x.shape[1]
        require(n > 0 and "S1" not in x.layout.values(), "LastToken needs full nonempty sequence")
        length = min(self.args.get("size", 1), n)
        stride = strides(x.local(self.mesh))
        self.view("Y", "X", (n - length) * stride[1], stride)
        return x.with_shape(x.shape[0], length, *x.shape[2:])


class WindowTail(LastToken):
    options: ClassVar[dict] = {"size": int}


class PopToken(TokenSlice):
    outputs = ("First", "Tail")

    def infer(self):
        x = self.x
        require(x.shape[1] > 0, "empty token list")
        stride = strides(x.local(self.mesh))
        self.view("First", "X", 0, stride)
        self.view("Tail", "X", stride[1], stride)
        return x.with_shape(x.shape[0], 1, *x.shape[2:]), x.with_shape(
            x.shape[0], x.shape[1] - 1, *x.shape[2:]
        )


class EmptyPrefix(Op):
    options: ClassVar[dict] = {"rank": int}
    outputs = ("Log", "Embedding")
    metadata = (0,)

    def infer(self):
        y = self.x.with_shape(self.x.shape[0], 0, self.x.shape[-1])
        return y, y.width(self.args["rank"])


class Embedding(Op):
    remat_axis = 0
    options: ClassVar[dict] = {"vocab": int, "dim": int, "tp": ("replicate", "vocab"), "share": ""}
    nondiff = ("X",)

    def infer(self):
        x = self.x
        require(x.dtype in ("i32", "i64"), "embedding expects integer indices")
        rows = self.args.get("vocab", self.args.get("rows"))
        width = self.args["dim"]
        p = self.mesh.tp if self.args["tp"] == "vocab" else 1
        weight = self.param("W", (rows, width), layout={"tp": "S0"} if p > 1 else {})
        if rows % p and self.args.get("pad"):
            self.params["W"] = replace(weight, padded=(((rows + p - 1) // p) * p, width))
        y = x.width(width * x.shape[-1], dtype="bf16")
        self.touched = ceil(y.size(self.mesh) / p)
        self.access["W"] = Access("W", elements=self.touched, region="selected rows, including repeats")
        self.estimate = "uniform vocabulary hits, no row cache"
        return y.place("tp", "P" if p > 1 else "R")

    def backward(self, need, dy):
        yield Phase(
            "Wgrad",
            ("X", "dY"),
            ("dW",),
            cuda(self.touched),
            estimate="dense scatter gradient, one dense write",
        )


class HashEmbedding(Embedding):
    remat_axis = None
    options: ClassVar[dict] = {"rows": int, "dim": int, "tp": ("replicate", "vocab"), "pad": False}


class NGram(Op):
    options: ClassVar[dict] = {"order": int, "heads": int}
    no_grad = True

    def infer(self):
        x = self.x
        y = x.width((self.args["order"] - 1) * self.args["heads"], dtype="i32")
        self.work = cuda(y.size(self.mesh) * self.n_out * self.args["order"], "i32")
        return (y,) * self.n_out


class EngramHash(NGram):
    inputs = ("X", "Mask")
    outputs = ("A", "B")


class ReplaceImages(Op):
    inputs = ("X", "Image", "Mask")
    options: ClassVar[dict] = {"delimiters": 0}
    nondiff = ("Mask",)

    def infer(self):
        x, image, mask = self.xs
        require(
            x.shape[:2] == mask.shape[:2]
            and x.shape[-1] == image.shape[-1]
            and x.shape[0] == image.shape[0]
            and x.layout == mask.layout == image.layout,
            "ReplaceImages shape/layout",
        )
        if self.args["delimiters"]:
            self.param("W", (self.args["delimiters"], x.shape[-1]))
        return x

    def backward(self, need, dy):
        yield Phase(
            "Backward",
            ("dY", "Mask"),
            tuple("d" + k for k in need),
            cuda(self.params["W"].size(self.mesh)) if "W" in need else {},
            estimate="mask-guided scatter, delimiter gradients estimated",
        )


class RoPE(Op):
    options: ClassVar[dict] = {
        "axes": ("time", "hw", "thw", "mrope"),
        "dim": 0,
        "inverse": False,
        "heads": 1,
    }

    def infer(self):
        x = self.x
        size = self.args["dim"] or x.local(self.mesh)[-1]
        require(x.local(self.mesh)[-1] >= size and size % 2 == 0, "invalid RoPE width")
        heads = self.args.get("heads", 1)
        if heads > 1 and x.at("tp") == "S-1":
            heads = divide(heads, self.mesh.tp)
        require(heads * size <= x.local(self.mesh)[-1], "rotary span exceeds width")
        self.work = cuda(3 * prod(x.local(self.mesh)[:-1]) * size * heads)
        return x

    def backward(self, need, dy):
        yield Phase("Backward", (*dy, *self.inputs[1:]), ("dX",), self.work)


class ApplyRoPE(RoPE):
    inputs = ("X", "Pos")
    nondiff = ("Pos",)

    def infer(self):
        require(self.x.shape[:2] == self.xs[1].shape[:2], "position length mismatch")
        return super().infer()


class Coordinates(Elementwise):
    options: ClassVar[dict] = {"axes": ("time", "hw", "thw", "mrope")}
    factor = 4
    no_grad = True


class Quant(Op):
    options: ClassVar[dict] = {"bits": 8}
    estimate = "packed payload without scales, straight-through training gradient"

    def infer(self):
        bits = self.args["bits"]
        require(bits in (4, 8), "unsupported quantization")
        self.work = cuda(2 * self.x.size(self.mesh))
        return replace(self.x, dtype=f"fp{bits}")

    def backward(self, need, dy):
        yield Phase("Backward", ("dY",), ("dX",), estimate="straight-through estimator")


class Cast(Op):
    options: ClassVar[dict] = {"to": ("fp32", "bf16", "fp16")}

    def infer(self):
        self.work = cuda(0, Convert=self.x.size(self.mesh))
        return replace(self.x, dtype=self.args["to"] if self.args else self.xs[1].dtype)

    def backward(self, need, dy):
        yield Phase("Backward", ("dY",), ("dX",), self.work)


class CastLike(Cast):
    options: ClassVar[dict] = {}
    inputs = ("X", "Like")
    metadata = (1,)


class PositionAdd(Op):
    options: ClassVar[dict] = {"table": int}

    def infer(self):
        self.param("W", (self.args["table"], self.x.shape[-1]))
        self.access["W"] = Access(
            "W", count=4, elements=self.x.size(self.mesh), region="interpolation rows"
        )
        self.work = cuda(8 * self.x.size(self.mesh))
        return self.x

    def backward(self, need, dy):
        n = self.x.size(self.mesh)
        yield Phase(
            "Backward",
            ("dY",),
            tuple("d" + k for k in need),
            cuda(8 * n if "W" in need else 0),
            estimate="four interpolation weights, dense positional gradient",
        )


class Convolution(Op, abstract=True):
    def backward(self, need, dy):
        kernel_work = {
            key: v
            for key, v in self.work.items()
            if key.startswith("TensorCore") or not "B" in self.params
        }
        if "X" in need:
            yield Phase("Dgrad", ("dY", "W"), ("dX",), kernel_work)
        if "W" in need:
            yield Phase("Wgrad", ("X", "dY"), ("dW",), kernel_work)
        if "B" in need:
            yield Phase("Bgrad", ("dY",), ("dB",), cuda(self.y.size(self.mesh) - self.args["out"]))


class DepthConv(Convolution):
    options: ClassVar[dict] = {"kernel": int, "dilation": 1}

    def infer(self):
        k = self.args["kernel"]
        layout = {g: "S0" for g, v in self.x.layout.items() if v == "S-1"}
        self.param("W", (self.x.shape[-1], k), layout=layout)
        require("S1" not in self.x.layout.values(), "depth conv requires full sequence")
        self.work = cuda(2 * self.x.size(self.mesh) * k)
        return self.x


class Conv2D(Convolution):
    options: ClassVar[dict] = {"kernel": int, "out": int}

    def infer(self):
        k = self.args["kernel"]
        out = self.args["out"]
        self.param("W", (k, k, self.x.shape[-1], out))
        self.param("B", (out,))
        y = self.x.width(out)
        self.work = combine(tc(2 * k * k * self.x.size(self.mesh) * out), cuda(y.size(self.mesh)))
        return y


class TileSplit(Op):
    options: ClassVar[dict] = {"factor": int}

    def infer(self):
        n = self.args["factor"] ** 2
        b, t, h = self.x.shape
        return self.x.with_shape(b, t * n, divide(h, n))

    def backward(self, need, dy):
        yield Phase("Backward", ("dY",), ("dX",), estimate="inverse patch movement")


class PixelShuffle(TileSplit):
    pass


class TileMerge(Op):
    options: ClassVar[dict] = {"factor": int, "pad": False}

    def infer(self):
        n = self.args["factor"] ** 2
        b, t, h = self.x.shape
        return self.x.with_shape(b, ceil(t / n) if self.args["pad"] else divide(t, n), h * n)

    def backward(self, need, dy):
        yield Phase("Backward", ("dY",), ("dX",), estimate="inverse patch movement")


class Select(Op):
    inputs = ("X", "Indices")
    nondiff = ("Indices",)
    estimate = "compact indices, selected rows only"

    def infer(self):
        x, idx = self.xs
        require(idx.dtype in ("i32", "i64") and idx.shape[0] == x.shape[0], "select index mismatch")
        y = x.with_shape(x.shape[0], idx.shape[1], x.shape[-1])
        self.access["X"] = Access("X", elements=y.size(self.mesh), region="indexed rows")
        return y

    def backward(self, need, dy):
        yield Phase(
            "Backward",
            ("Indices", "dY"),
            ("dX",),
            cuda(self.y.size(self.mesh)),
            estimate="dense scatter-add",
        )


class Sinusoid(Op):
    options: ClassVar[dict] = {"dim": int}

    def infer(self):
        y = self.x.width(self.args["dim"], dtype="bf16")
        self.work = cuda(2 * y.size(self.mesh), SinCos=y.size(self.mesh))
        return y


class Velocity(Op):
    inputs = ("X", "Prediction", "Time")
    options: ClassVar[dict] = {"eps": 0.05}
    factor = 3

    def infer(self):
        require(
            self.x.shape == self.xs[1].shape and self.x.shape[:2] == self.xs[2].shape[:2],
            "velocity dimensions",
        )
        return self.x

    def backward(self, need, dy):
        reads = ("X", "Prediction", "Time", "dY") if "Time" in need else ("Time", "dY")
        yield Phase(
            "Backward",
            reads,
            tuple("d" + k for k in need),
            cuda(len(need) * self.x.size(self.mesh)),
            estimate="velocity derivative coefficient",
        )


class ExpandHC(Op):
    options: ClassVar[dict] = {"streams": int}

    def infer(self):
        return self.x.width(self.x.shape[-1] * self.args["streams"])

    def backward(self, need, dy):
        yield Phase("Backward", ("dY",), ("dX",), cuda(self.y.size(self.mesh) - self.x.size(self.mesh)))


class InitialMix(Op):
    options: ClassVar[dict] = {"streams": int}
    metadata = (0,)

    def infer(self):
        return self.x.width(self.args["streams"], dtype="fp32")


class HCMixes(Op):
    options: ClassVar[dict] = {"streams": int, "iterations": int}
    outputs = ("Pre", "Post", "Matrix")
    estimate = "fused HC mixing and fixed Sinkhorn iterations"

    def infer(self):
        h = self.args["streams"]
        n = h * (h + 2)
        x = self.x
        self.param("W", (x.shape[-1], n), "fp32")
        self.param("Base", (n,), "fp32")
        self.param("Scale", (3,), "fp32")
        coeff = x.width(h, dtype="fp32")
        rows = prod(x.local(self.mesh)[:-1])
        self.work = cuda(rows * (2 * x.shape[-1] * n + 4 * h * h * self.args["iterations"]))
        return coeff, coeff, coeff.width(h * h)


class WeightedPair(Op, abstract=True):
    def backward(self, need, dy):
        other = self.inputs[1]
        reads = ["dY"]
        if "X" in need:
            reads.append(other)
        if other in need:
            reads.append("X")
        n = max(self.x.size(self.mesh), self.y.size(self.mesh))
        work = sum(2 * n - self.xs[self.inputs.index(k)].size(self.mesh) for k in need)
        yield Phase("Backward", tuple(reads), tuple("d" + k for k in need), cuda(work))


class HCPre(WeightedPair):
    inputs = ("X", "Pre")

    def infer(self):
        x, pre = self.xs
        require(x.shape[:-1] == pre.shape[:-1] and x.layout == pre.layout, "HC mixing layout")
        self.work = cuda(2 * x.size(self.mesh))
        return x.width(divide(x.shape[-1], pre.shape[-1]))


class HCPost(Op):
    inputs = ("X", "Residual", "Post", "Matrix")

    def infer(self):
        x, r, p, m = self.xs
        h = p.shape[-1]
        require(
            x.shape[-1] * h == r.shape[-1]
            and m.shape[-1] == h * h
            and all(v.layout == x.layout and v.shape[:-1] == x.shape[:-1] for v in self.xs),
            "HC expansion",
        )
        self.work = cuda(2 * r.size(self.mesh) * (h + 1))
        return r

    def backward(self, need, dy):
        r = self.y.size(self.mesh)
        h = self.xs[2].shape[-1]
        work = cuda(
            2
            * r
            * (
                (int("X" in need) + int("Post" in need))
                + h * (int("Residual" in need) + int("Matrix" in need))
            )
        )
        yield Phase(
            "Backward",
            (*self.inputs, "dY"),
            tuple("d" + k for k in need),
            work,
            estimate="fused HC output products",
        )


class HCMean(Op):
    options: ClassVar[dict] = {"streams": int}

    def infer(self):
        self.work = cuda(self.x.size(self.mesh))
        return self.x.width(divide(self.x.shape[-1], self.args["streams"]))

    def backward(self, need, dy):
        yield Phase("Backward", ("dY",), ("dX",), self.work)


class WeightedMean(WeightedPair):
    options: ClassVar[dict] = {"streams": int}
    inputs = ("X", "Weight")

    def infer(self):
        self.aligned(self.xs[1])
        self.work = cuda(2 * self.x.size(self.mesh))
        return self.x.width(divide(self.x.shape[-1], self.args["streams"]))


class Inject(WeightedPair):
    options: ClassVar[dict] = {"streams": int}
    inputs = ("X", "Weight")

    def infer(self):
        x, w = self.xs
        require(
            w.shape == x.shape[:-1] + (self.args["streams"],) and w.layout == x.layout,
            "injection weights",
        )
        y = x.width(x.shape[-1] * self.args["streams"])
        self.work = cuda(y.size(self.mesh))
        return y


class SignedRootGate(Op):
    inputs = ("X", "Key")
    options: ClassVar[dict] = {"streams": int, "norm": False}

    def infer(self):
        self.aligned(self.xs[1])
        x = self.x
        if self.args["norm"]:
            self.param("W", (2, x.shape[-1]), "fp32")
        y = x.width(self.args["streams"])
        self.work = cuda(
            (10 if self.params else 2) * x.size(self.mesh), Sqrt=y.size(self.mesh), Exp=y.size(self.mesh)
        )
        return y


class MaskImageGate(Op):
    inputs = ("X", "Mask")
    nondiff = ("Mask",)
    factor = 1

    def infer(self):
        require(
            self.x.shape[:2] == self.xs[1].shape[:2] and self.x.layout == self.xs[1].layout, "mask shape"
        )
        return self.x

    def backward(self, need, dy):
        yield Phase("Backward", ("dY", "Mask"), ("dX",), self.work)


class BranchLinear(Op):
    options: ClassVar[dict] = {"streams": int}

    def infer(self):
        d = divide(self.x.shape[-1], self.args["streams"])
        self.param("W", (d, d))
        self.work = tc(2 * self.x.size(self.mesh) * d)
        return self.x

    def backward(self, need, dy):
        for k, other in (("X", "W"), ("W", "X")):
            if k in need:
                yield Phase("Grad" + k, ("dY", other), ("d" + k,), self.work)


class BranchAdd(Op):
    inputs = ("X", "Delta")
    options: ClassVar[dict] = {"streams": int}
    factor = 1

    def infer(self):
        x, d = self.xs
        require(
            x.shape[:-1] == d.shape[:-1]
            and x.shape[-1] == d.shape[-1] * self.args["streams"]
            and x.layout == d.layout,
            "branch broadcast",
        )
        return x

    def backward(self, need, dy):
        yield Phase(
            "Backward",
            ("dY",),
            tuple("d" + k for k in need),
            cuda(self.x.size(self.mesh) - self.xs[1].size(self.mesh)) if "Delta" in need else {},
        )


class LogDecay(Op):
    def infer(self):
        x = self.x
        layout = {g: "S-1" for g, v in x.layout.items() if v == "S-1"}
        self.param("W", (2, x.shape[-1]), "fp32", layout)
        self.work = cuda(4 * x.size(self.mesh), Exp=x.size(self.mesh))
        return x

    def backward(self, need, dy):
        n = self.x.size(self.mesh)
        yield Phase(
            "Backward",
            ("X", "W", "dY"),
            tuple("d" + k for k in need),
            cuda(8 * n, Exp=n),
            estimate="recomputed decay factors",
        )


class GatedDeltaRule(Op):
    inputs = ("Q", "K", "V", "Decay", "Beta")
    options: ClassVar[dict] = {"head": int}
    estimate = "recurrent fused kernel, per-token approximation"

    def infer(self):
        q, k, v, d, b = self.xs
        h = self.args["head"]
        require(
            q == k
            and d == b
            and all(t.layout == q.layout and t.shape[:2] == q.shape[:2] for t in self.xs),
            "GatedDeltaRule input mismatch",
        )
        require(v.shape[-1] == d.shape[-1] * h and v.shape[-1] % q.shape[-1] == 0, "GQA value heads")
        divide(q.local(self.mesh)[-1], h)
        self.work = cuda(v.size(self.mesh) * (8 * h + 4))
        return v


class CompressMean(Op):
    inputs = ("X", "Pos")
    outputs = ("Pooled", "Position")
    options: ClassVar[dict] = {"ratio": int}
    nondiff = ("Pos",)

    def infer(self):
        x, pos = self.xs
        n = ceil(x.shape[1] / self.args["ratio"])
        self.work = cuda(x.size(self.mesh))
        return tuple(t.with_shape(t.shape[0], n, t.shape[-1]) for t in (x, pos))


class SoftmaxPool(Op):
    inputs = ("X", "Scores")
    options: ClassVar[dict] = {"ratio": int}

    def infer(self):
        self.aligned(self.xs[1])
        b, t, h = self.x.shape
        self.work = cuda(6 * self.x.size(self.mesh), Exp=self.x.size(self.mesh))
        return self.x.with_shape(b, divide(t, self.args["ratio"]), h)


class IndexScores(Op):
    inputs = ("Q", "K")
    options: ClassVar[dict] = {"head": int}

    def infer(self):
        q, k = self.xs[:2]
        heads = divide(q.local(self.mesh)[-1], self.args["head"])
        y = q.width(k.shape[1], dtype="fp32")
        if q.at("tp") == "S-1":
            y = y.place("tp", "P")
        pairs = y.size(self.mesh) * heads
        self.work = combine(tc(2 * pairs * self.args["head"], q.dtype, k.dtype), cuda(pairs * self.n_in))
        return y


class WeightedScores(IndexScores):
    inputs = ("Q", "K", "Weight")


class CausalMask(Elementwise):
    pass


class CandidateMask(Op):
    options: ClassVar[dict] = {"blocks": int, "size": int}
    no_grad = True

    def infer(self):
        self.work = cuda(self.x.size(self.mesh) + ceil(self.x.size(self.mesh) / self.args["size"]))
        return replace(self.x, dtype="bool")


class ApplyMask(Op):
    inputs = ("X", "Mask")
    nondiff = ("Mask",)
    factor = 1

    def infer(self):
        require(self.x.shape == self.xs[1].shape, "candidate mask mismatch")
        return self.x


class TopKIndices(Op):
    options: ClassVar[dict] = {"k": int}
    no_grad = True
    estimate = "one score scan, top-k selection proxy"

    def infer(self):
        self.work = cuda(0, Compare=self.x.size(self.mesh))
        return self.x.width(min(self.args["k"], self.x.shape[-1]), dtype="i32")


class SelectGroups(Op):
    options: ClassVar[dict] = {"budget": int, "ratio": int}
    no_grad = True
    estimate = "upper bound on selected positions including incomplete block"

    def infer(self):
        self.work = cuda(0, Compare=self.x.size(self.mesh))
        return self.x.width(
            min(self.x.shape[1], self.args["budget"] + self.args["ratio"] - 1), dtype="i32"
        )


class WindowIndices(Op):
    options: ClassVar[dict] = {"size": int}
    metadata = (0,)

    def infer(self):
        y = self.x.width(min(self.args["size"], self.x.shape[1]), dtype="i32")
        self.work = cuda(y.size(self.mesh), "i32")
        return y


class DraftIndices(Op):
    inputs = ("Prefix", "X")
    metadata = (0, 1)
    options: ClassVar[dict] = {"size": int}

    def infer(self):
        prefix, x = self.xs
        y = x.width(min(self.args["size"], prefix.shape[1]) + x.shape[1], dtype="i32")
        self.work = cuda(y.size(self.mesh), "i32")
        return y


class Attention(Op, abstract=True):
    options: ClassVar[dict] = {"head": int, "window": 0, "causal": True}
    inputs = ("Q", "K", "V")

    def infer(self):
        q, k, v = self.xs[:3]
        h = self.args["head"]
        grouped = len(q.shape) == 4
        shared = q.at("tp") == "S-1" and k.at("tp") == "R" and "budget" in self.args
        if shared:
            self.grad_layout["K"] = k.place("tp", "P")
            self.grad_layout["V"] = v.place("tp", "P")
        require(
            len(q.shape) in (3, 4)
            and len(k.shape) == len(q.shape)
            and k.shape == v.shape
            and q.shape[0] == k.shape[0]
            and (q.layout == k.layout or shared and q.place("tp", "R").layout == k.layout)
            and k.layout == v.layout,
            "attention head layouts",
        )
        require(
            "S1" not in q.layout.values() and "P" not in q.layout.values(),
            "attention needs complete sequence and reduced values",
        )
        if grouped:
            require(q.shape[-1] == h == k.shape[-1], "invalid head dim")
            heads = q.local(self.mesh)[2]
            kvheads = k.local(self.mesh)[2]
        else:
            heads = divide(q.local(self.mesh)[-1], h)
            kvheads = divide(k.local(self.mesh)[-1], h)
        divide(heads * self.mesh.tp if shared else heads, kvheads)
        length = k.shape[1]
        span = min(length, self.args.get("window") or length)
        if "budget" in self.args:
            span = min(length, self.xs[3].shape[-1])
        pairs = q.shape[1] * span
        if self.args.get("causal") and q.shape[1] == length:
            pairs -= span * (span - 1) // 2
        return self.profile_attention(q, heads, pairs)

    def profile_attention(self, q, heads, pairs):
        h = self.args["head"]
        e = q.local(self.mesh)[0] * heads * pairs
        self.pairs = e
        self.work = combine(tc(4 * e * h, q.dtype, q.dtype), cuda(5 * e, Exp=e))
        lse = q.with_shape(q.shape[0], q.shape[1], prod(q.shape[2:]) // h, dtype="fp32")
        for g, p in q.layout.items():
            if p == "S-2":
                lse = lse.place(g, "S-1")
        self.aux["LSE"] = lse
        return q

    def forward(self, need, dy):
        return Phase(
            "Forward",
            (*self.data_inputs, *self.params),
            ("Y", "LSE") if need else ("Y",),
            self.work,
            estimate=self.estimate or "fused attention, one pass over each operand",
        )

    def backward(self, need, dy):
        e = self.pairs
        work = combine(tc(10 * e * self.args["head"], self.x.dtype, self.x.dtype), cuda(10 * e, Exp=e))
        yield Phase(
            "Backward",
            (*self.data_inputs, *self.params, "Y", "LSE", "dY"),
            tuple("d" + k for k in need),
            work,
            workspace=4 * self.x.size(self.mesh),
            estimate="full fused gradients, recompute scores, fp32 dQ scratch",
        )


class SelfAttention(Attention):
    pass


class FlashAttention(Attention):
    inputs = ("Q", "K", "V", "Mask")
    optional = (3,)
    nondiff = ("Mask",)
    estimate = "opaque fused kernel, one pass, implicit mask"


class PackedAttention(Attention):
    inputs = ("Q", "K", "V", "QRanges", "KRanges", "Types")
    nondiff = inputs[3:]
    options: ClassVar[dict] = Attention.options | {"causal": False}
    estimate = "dense upper bound for variable-length block masks"


class IndexedAttention(Attention):
    inputs = ("Q", "K", "V", "Index")
    nondiff = ("Index",)
    options: ClassVar[dict] = {"head": int, "budget": int}
    estimate = "selected token upper bound"


class SparseAttention(Attention):
    inputs = ("Q", "KV", "Index")
    nondiff = ("Index",)
    options: ClassVar[dict] = {"head": int}
    estimate = "all selected positions valid, KV payload read once"

    def infer(self):
        q, kv, index = self.xs
        h = self.args["head"]
        heads = divide(q.local(self.mesh)[-1], h)
        require(
            kv.shape[-1] == h
            and kv.at("tp") == "R"
            and q.shape[:2] == index.shape[:2]
            and kv.shape[0] == q.shape[0],
            "sparse attention shapes",
        )
        if q.at("tp") == "S-1":
            self.grad_layout["KV"] = kv.place("tp", "P")
        self.param(
            "Sink", (divide(q.shape[-1], h),), "fp32", {"tp": "S-1"} if q.at("tp") == "S-1" else {}
        )
        return self.profile_attention(q, heads, q.shape[1] * min(kv.shape[1], index.shape[-1]))


class GroupLinear(Op):
    options: ClassVar[dict] = {"groups": int, "rank": int}

    def infer(self):
        g, r = self.args["groups"], self.args["rank"]
        layout = {"tp": "S0"} if self.x.at("tp") == "S-1" else {}
        self.param("W", (g, divide(self.x.shape[-1], g), r), layout=layout)
        self.work = tc(2 * self.x.size(self.mesh) * r, self.x.dtype, "bf16")
        return self.x.width(g * r, dtype="bf16")

    def backward(self, need, dy):
        ops = 2 * self.x.size(self.mesh) * self.args["rank"]
        if "X" in need:
            yield Phase("GradX", ("dY", "W"), ("dX",), tc(ops, self.y.dtype, self.params["W"].dtype))
        if "W" in need:
            yield Phase("GradW", ("dY", "X"), ("dW",), tc(ops, self.x.dtype, self.y.dtype))


class Sample(Op):
    requires_rng = True
    no_grad = True

    def infer(self):
        self.work = cuda(self.x.size(self.mesh))
        return self.x.width(1, dtype="i32")


class NoiseTokens(Op):
    options: ClassVar[dict] = {"size": int, "token": int}
    no_grad = True

    def infer(self):
        return self.x.with_shape(self.x.shape[0], self.args["size"], 1)


class TextMask(Op):
    metadata = (0,)

    def infer(self):
        return self.x.width(1, dtype="bool")


class Router(Op):
    outputs = ("Weights", "Ids")
    options: ClassVar[dict] = {
        "experts": int,
        "top": int,
        "score": ("softmax", "sqrtsoftplus"),
        "scale": 1.0,
    }
    estimate = "fused score, selection and normalization"

    def infer(self):
        x = self.x
        e, k = self.args["experts"], self.args["top"]
        require(k <= e, "top exceeds experts")
        if self.n_in > 1:
            require(
                x.shape[:2] == self.xs[1].shape[:2] and x.layout == self.xs[1].layout,
                "router mask layout",
            )
            self.param("Bias", (2, e), "fp32")
        self.param("W", (x.shape[-1], e))
        scores = prod(x.local(self.mesh)[:-1]) * e
        self.work = combine(tc(2 * x.size(self.mesh) * e), cuda(4 * scores, Exp=scores, Compare=scores))
        return x.width(k, dtype="fp32"), x.width(k, dtype="i32")

    def backward(self, need, dy):
        yield Phase(
            "Backward",
            ("X", "W", "Ids", "Weights", "dWeights"),
            tuple("d" + k for k in need),
            combine(
                tc(2 * self.x.size(self.mesh) * self.args["experts"] * len(need)),
                cuda(6 * self.ys[0].size(self.mesh)),
            ),
            estimate="selected scores, dense router gradient estimate",
        )

    def gradients(self):
        return {"Weights": ["X", "W"]}


class ImageRouter(Router):
    inputs = ("X", "Mask")
    nondiff = ("Mask",)


class Exchange(Op, abstract=True):
    group = "ep"
    collective_forward = collective_backward = ("AllToAll",)
    estimate = "balanced expert traffic, uniform peer destinations"

    def traffic(self, values):
        if self.mesh.ep == 1:
            return ("NoOp", "ep", 0, 0)
        from costmodel.ir.contracts import nbytes

        size = sum(nbytes(t.size(self.mesh), t.dtype) for t in values)
        return ("AllToAll", "ep", size, 1)


class Dispatch(Exchange):
    parallel_axis = "ep"
    inputs = ("X", "Weights", "Ids")
    outputs = ("Tokens", "P", "Route")
    nondiff = ("Ids",)
    options: ClassVar[dict] = {"experts": int}

    def infer(self):
        x, w, i = self.xs
        require(
            w.shape == i.shape
            and x.shape[:-1] == w.shape[:-1]
            and x.layout == w.layout == i.layout
            and i.dtype == "i32",
            "route dimensions or layout mismatch",
        )
        b, s, d = x.shape
        k = w.shape[-1]
        divide(self.args["experts"], self.mesh.ep)
        t = x.with_shape(b, s * k, d)
        self.work = cuda(t.size(self.mesh) // d, "i32")
        return t, t.width(1, dtype=w.dtype), t.width(2, dtype="i32")

    def gradients(self):
        return {"Tokens": ["X"], "P": ["Weights"]}

    def forward(self, need, dy):
        return Phase(
            "Forward",
            self.inputs,
            self.outputs,
            self.work,
            comm=self.traffic(self.ys),
            estimate=self.estimate,
        )

    def backward(self, need, dy):
        values = [v for k, v in zip(self.outputs, self.ys) if "d" + k in dy]
        yield Phase(
            "Backward",
            (*dy, "Route"),
            tuple("d" + s for s in need),
            cuda(self.y.size(self.mesh) - self.x.size(self.mesh)) if "X" in need else {},
            comm=self.traffic(values),
            estimate=self.estimate,
        )


class Combine(Exchange):
    inputs = ("X", "Route")
    nondiff = ("Route",)
    options: ClassVar[dict] = {"top": int}

    def infer(self):
        x, r = self.xs
        require(x.shape[:2] == r.shape[:2] and x.layout == r.layout, "combine routing mismatch")
        b, s, d = x.shape
        y = x.with_shape(b, divide(s, self.args["top"]), d, dtype="bf16")
        self.work = cuda(x.size(self.mesh) - y.size(self.mesh))
        return y

    def forward(self, need, dy):
        return Phase(
            "Forward",
            self.inputs,
            self.outputs,
            self.work,
            comm=self.traffic([self.x]),
            estimate=self.estimate,
        )

    def backward(self, need, dy):
        yield Phase(
            "Backward", ("dY", "Route"), ("dX",), comm=self.traffic([self.x]), estimate=self.estimate
        )


class GroupedLinear(Contract):
    inputs = ("X", "Route")
    nondiff = ("Route",)
    options: ClassVar[dict] = {
        "out": int,
        "experts": int,
        "weight_dtype": ("bf16", "fp4", "fp8"),
        "tp": ("column", "row"),
        "segments": "",
    }
    estimate = "balanced grouped GEMM, active expert weights read once, no padding"

    def infer(self):
        x, route = self.xs
        require(x.shape[:2] == route.shape[:2], "expert token range mismatch")
        (k, n), layout, y, how = contraction(x, self.args, self.mesh, "etp")
        if how == "column":
            self.grad_layout["X"] = x.place("etp", "P")
        if self.mesh.ep > 1:
            layout["ep"] = "S0"
        w = self.param("W", (self.args["experts"], k, n), self.args["weight_dtype"], layout, y.segments)
        profiles = w.local(self.mesh)
        active = min(profiles[0], prod(x.local(self.mesh)[:-1]))
        self.access["W"] = Access("W", elements=active * prod(profiles[1:]), region="active experts")
        self.y = y
        self.work = tc(self.gemm(), x.dtype, w.dtype)
        return y

    def backward(self, need, dy):
        if "X" in need:
            yield Phase(
                "Dgrad", ("dY", self.access["W"], "Route"), ("dX",), self.work, estimate=self.estimate
            )
        if "W" in need:
            yield Phase(
                "Wgrad",
                ("X", "dY", "Route"),
                ("dW",),
                tc(self.gemm(), self.x.dtype, self.y.dtype),
                estimate="dense expert gradient storage, balanced routes",
            )
