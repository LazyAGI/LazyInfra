"""Metadata shared by registered atomic kernels and the static compiler."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import isfinite, prod
from typing import ClassVar

BITS = {
    "bool": 8,
    "i32": 32,
    "i64": 64,
    "bf16": 16,
    "fp16": 16,
    "fp32": 32,
    "fp8": 8,
    "fp4": 4,
    "int8": 8,
}
FLOAT = {"bf16", "fp16", "fp32", "fp8", "fp4"}
COMM_RULES = {
    ("grad", "AllReduce", g) for g in ("tp", "dp", "ep", "cp", "etp", "replica", "gtp_remat", "fsdp")
} | {
    ("weight", "AllGather", "gtp_remat"),
    ("grad", "ReduceScatter", "gtp_remat"),
    ("grad", "ReduceScatter", "fsdp"),
    ("grad", "ReduceScatter", "dp"),
    ("weight", "AllGather", "dp"),
    ("weight", "AllGather", "fsdp"),
    ("weight", "SendRecv", "pp"),
    ("grad", "SendRecv", "pp"),
}
OPS = {}


def communication_rules(role, kind, axis, *stages):
    """A declaration without a stage filter covers all uses of that role."""
    valid = ("Forward", "Recompute", "Backward") if role == "weight" else ("Wgrad",)
    require(
        (role, kind, axis) in COMM_RULES, f"unsupported communication declaration {(role, kind, axis)}"
    )
    require(set(stages) <= set(valid), f"invalid {role} communication stage {stages}")
    return tuple((role, kind, axis, s) for s in stages or valid)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def divide(n, p):
    require(p > 0 and n % p == 0, f"cannot evenly partition {n} by {p}")
    return n // p


def nbytes(elements, dtype):
    return (elements * BITS[dtype] + 7) // 8


class EnumValue(str):
    """Bare identifier, different from a quoted string in the source."""


@dataclass(frozen=True)
class OwnerRef:
    alias: str
    slot: str


@dataclass(frozen=True)
class Mesh:
    tp: int = 1
    sp: bool = False
    dp: int | None = None
    zero: int = 0
    fsdp: int = 1
    ep: int = 1
    etp: int = 1
    cp: int = 1
    pp: int = 1
    gtp: int | None = None
    gtp_alignment: int = 0

    def __post_init__(self):
        if self.gtp is None:
            object.__setattr__(self, "gtp", self.tp)
        for name, v in vars(self).items():
            if name == "dp" and v is None:
                continue
            if name == "gtp_alignment":
                require(type(v) is int and v >= 0, "negative GTP alignment")
                continue
            if name == "sp":
                require(type(v) is bool, "sp must be bool")
            elif name == "zero":
                require(type(v) is int and 0 <= v <= 3, "invalid ZeRO level")
            else:
                require(type(v) is int and v >= 1, f"bad mesh dimension {name}")
        require(self.gtp >= self.tp and self.gtp % self.tp == 0, "GTP must be a positive multiple of TP")
        require(
            sum((self.zero > 0, self.fsdp > 1, self.gtp_remat > 1)) <= 1,
            "overlapping parameter partitions",
        )
        if self.dp is None:
            object.__setattr__(self, "dp", self.inner)
        require(self.dp % self.inner == 0, "DP must contain whole restore groups")
        require(not self.zero or self.dp > 1, "ZeRO needs dp > 1")

    @property
    def sequence(self):
        return self.sp and self.tp > 1

    @property
    def gtp_remat(self):
        return self.gtp // self.tp

    @property
    def inner(self):
        return max(self.fsdp, self.gtp_remat)

    @property
    def replica(self):
        return 1 if self.zero == 3 else self.dp // self.inner

    @property
    def data_axes(self):
        if self.inner > 1:
            return (self.weight_group, "replica", "ep")
        return ("dp", "ep")

    def groups(self):
        # Mixed-radix rank coordinates, fastest-changing axis first. DP already includes R.
        inner = self.weight_group if self.inner > 1 else None
        axes = ["tp"] + ([inner] if inner else []) + ["cp", "ep", "replica" if inner else "dp", "pp"]
        stride = 1
        indices = {}
        for name in axes:
            size = getattr(self, name)
            indices[name] = {"degree": size, "stride": stride}
            stride *= size
        return {
            "world_size": stride,
            "coordinates": indices,
            "data_axes": list(self.data_axes),
            "data_degree": self.dp * self.ep,
            "restore_axis": self.weight_group,
            "replica_axis": None if self.zero == 3 else ("replica" if inner else "dp"),
        }

    @property
    def weight_group(self):
        if self.gtp_remat > 1:
            return "gtp_remat"
        if self.zero == 3:
            return "dp"
        if self.fsdp > 1:
            return "fsdp"
        return None


@dataclass(frozen=True)
class Spec:
    shape: tuple
    dtype: str = "bf16"
    layout: dict = field(default_factory=dict)
    segments: tuple = ()
    stage: int = 0
    padded: tuple = ()

    def __post_init__(self):
        require(self.dtype in BITS, f"bad dtype {self.dtype}")
        require(all(type(i) is int and i >= 0 for i in self.shape), f"bad shape {self.shape}")
        if self.segments:
            require(
                sum(self.segments) == self.shape[-1] and min(self.segments) > 0, "bad segment widths"
            )

    def with_shape(self, *shape, **kw):
        return replace(self, shape=tuple(shape), segments=(), **kw)

    def width(self, n, **kw):
        return self.with_shape(*self.shape[:-1], n, **kw)

    def place(self, group, how):
        layout = self.layout.copy()
        if how == "R":
            layout.pop(group, None)
        else:
            layout[group] = how
        return replace(self, layout=layout)

    def at(self, group):
        return self.layout.get(group, "R")

    def local(self, mesh):
        dims = list(self.padded or self.shape)
        for group, place in self.layout.items():
            if place == "P":
                continue
            require(place.startswith("S"), f"unknown placement {place}")
            axis = int(place[1:])
            require(-len(dims) <= axis < len(dims), f"invalid axis {axis} for {dims}")
            count = getattr(mesh, group)
            dims[axis] = divide(dims[axis], count)
            if axis % len(dims) == len(dims) - 1:
                for segment in self.segments:
                    divide(segment, count)
        return tuple(dims)

    def size(self, mesh):
        return prod(self.local(mesh))

    def desc(self, mesh):
        shape = self.local(mesh)
        info = {
            "shape": self.shape,
            "local": shape,
            "dtype": self.dtype,
            "layout": self.layout,
            "bytes": nbytes(prod(shape), self.dtype),
            "stage": self.stage,
        }
        if self.padded:
            info["padded"] = self.padded
        if self.segments:
            info["segments"] = self.segments
        return info


@dataclass(frozen=True)
class Access:
    ref: str
    count: int = 1
    when: bool = True
    elements: int | None = None
    region: str = "full"


@dataclass(frozen=True)
class Phase:
    name: str
    reads: tuple = ()
    writes: tuple = ()
    compute: dict = field(default_factory=dict)
    aliases: dict = field(default_factory=dict)
    workspace: int = 0
    estimate: str = ""
    comm: tuple = ()  # explicit kind, group, global-within-group bytes, repetitions


def cuda(n, dtype="fp32", **special):
    result = {f"CUDA.{dtype}": n}
    result.update({f"Special.{op}.{dtype}": v for op, v in special.items()})
    return {k: v for k, v in result.items() if v}


def tc(n, x="bf16", w="bf16"):
    return {f"TensorCore.{x}x{w}.fp32": n} if n else {}


def combine(*costs):
    result = {}
    for cost in costs:
        for key, v in cost.items():
            result[key] = result.get(key, 0) + v
    return result


def ports(refs):
    return tuple(x if isinstance(x, Access) else Access(x) for x in refs)


class Op:
    """Ports are symbols local to this schema. A binding holds metadata only."""

    options: ClassVar[dict] = {}
    inputs = ("X",)
    outputs = ("Y",)
    optional = ()
    metadata = ()
    nondiff = ()
    no_grad = False
    primary = "W"
    factor = None
    estimate = ""
    reverse = ""
    communication = ""
    group = ""
    collective_forward = ()
    collective_backward = ()
    accepts_partial = False
    workspace = 0
    parallel_axis = None
    remat_axis = None
    requires_rng = False

    def __init_subclass__(cls, *, abstract=False):
        cls.n_in, cls.n_out = len(cls.inputs), len(cls.outputs)
        if not abstract:
            require(cls.__name__ not in OPS, "duplicate Op")
            OPS[cls.__name__] = cls

    @classmethod
    def bind(cls, provided, deferred=()):
        rules = cls.options
        require(
            not provided.keys() - rules.keys(),
            f"unknown {cls.__name__} attributes {provided.keys() - rules.keys()}",
        )
        args = {}
        for name, rule in rules.items():
            if name not in provided:
                require(rule is not int, f"missing option {name}")
                args[name] = EnumValue(rule[0]) if isinstance(rule, tuple) else rule
                continue
            v = provided[name]
            if isinstance(v, deferred):
                continue
            if name == "share":
                ok = type(v) in (EnumValue, OwnerRef)
            elif isinstance(rule, tuple):
                ok = type(v) is EnumValue and v in rule
            elif rule is int or type(rule) is int:
                ok = type(v) is int and (v > 0 or v == 0 and rule == 0)
            elif type(rule) is float:
                ok = type(v) in (float, int) and isfinite(v)
            else:
                ok = type(v) is type(rule)
            require(ok, f"invalid {name}={v!r}")
            args[name] = v
        return args

    def __init__(self, args, xs, mesh):
        self.mesh = mesh
        self.args = args
        self.xs = tuple(xs)
        self.x = xs[0]
        self.params = {}
        self.aux = {}
        self.views = {}
        self.grad_layout = {}
        self.grad_groups = {}
        self.access = {}
        self.attrs = {}
        self.work = {}
        self.data_inputs = tuple(
            k for i, k in enumerate(self.inputs) if i not in self.metadata and xs[i] is not None
        )
        require(
            all(x is None or x.stage == self.x.stage for x in xs), "device mismatch, declare SendRecv"
        )
        for key, x in zip(self.inputs, xs):
            if x is not None:
                x.local(mesh)
                partial = {g for g, p in x.layout.items() if p == "P"}
                if partial and key in self.data_inputs:
                    require(
                        self.accepts_partial and partial == {self.group},
                        f"{key} requires reduced input, explicitly reduce {sorted(partial)}",
                    )
        outputs = self.infer()
        self.ys = (outputs,) if isinstance(outputs, Spec) else tuple(outputs)
        require(len(self.ys) == self.n_out, "output arity")
        self.y = self.ys[0]
        for value in (*self.params.values(), *self.ys, *self.aux.values()):
            value.local(mesh)
        if self.factor is not None:
            self.work = cuda(self.y.size(mesh) * self.factor)

    def param(self, name, shape, dtype="bf16", layout=None, segments=(), reduce=None):
        w = Spec(tuple(shape), dtype, layout or {}, tuple(segments), self.x.stage)
        self.params[name] = w
        if reduce is None:
            reduce = [g for g, v in self.x.layout.items() if v.startswith("S") and w.at(g) == "R"]
        self.grad_groups[name] = tuple(reduce)
        return w

    def gradients(self):
        if self.no_grad:
            return {}
        candidates = [
            key
            for key, x in zip(self.inputs, self.xs)
            if x and key in self.data_inputs and key not in self.nondiff and x.dtype in FLOAT
        ]
        candidates += list(self.params)
        return {key: candidates for key, v in zip(self.outputs, self.ys) if v.dtype in FLOAT}

    def forward(self, need, dy):
        if self.views:
            return Phase("Forward", aliases=self.views)
        reads = tuple(self.access.get(k, k) for k in (*self.data_inputs, *self.params))
        return Phase(
            "Forward",
            reads,
            self.outputs + tuple(self.aux),
            self.work,
            workspace=self.workspace,
            estimate=self.estimate,
        )

    def backward(self, need, dy):
        """Conservative fused kernel profile for non-GEMM primitives."""
        reads = tuple(self.access.get(k, k) for k in (*self.data_inputs, *self.params))
        yield Phase(
            "Backward",
            (*dy, *reads),
            tuple("d" + k for k in need),
            {k: 2 * v for k, v in self.work.items()},
            estimate="fused estimate: 2x forward work, input replay, one output pass",
        )

    def infer(self):
        raise NotImplementedError

    def aligned(self, *xs):
        for v in xs:
            require(
                v.shape == self.x.shape and v.layout == self.x.layout and v.dtype == self.x.dtype,
                f"expected {self.x}, got {v}",
            )

    def view(self, out, source, offset=0, strides=None):
        self.views[out] = {"source": source, "offset": offset, "strides": strides}


def strides(shape):
    return tuple(prod(shape[i + 1 :]) for i in range(len(shape)))
