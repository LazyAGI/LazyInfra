"""Only explicit DSL nodes can redistribute activations. The transpose belongs to the same site."""

from dataclasses import replace
from typing import ClassVar

from costmodel.ir.contracts import Op, Phase, divide, nbytes, require, strides


def transfer(kind, group, value, mesh, count=1):
    return (kind, group, nbytes(value.size(mesh), value.dtype), count)


class Boundary(Op, abstract=True):
    group = "tp"
    action = "identity"

    def infer(self):
        group = self.group
        x = self.x
        m = self.mesh
        p = getattr(m, group)
        source = x.at(group)
        axis = "S1" if len(x.shape) >= 3 else "S0"
        self.attrs["group"] = group
        self.attrs["axis"] = axis
        self.reverse = self.action
        self.communication = "NoOp"
        y = x
        if self.action == "send":
            dest = self.args["stage"] if m.pp > 1 else 0
            require(dest < m.pp, "stage out of mesh")
            y = replace(x, stage=dest)
            if dest != x.stage:
                self.communication = "SendRecv"
        elif p > 1:
            if self.action == "heads":
                require(source == "S-1", "head repair requires a column projection")
                divide(x.shape[-1], self.args["head"])
                if x.local(m)[-1] % self.args["head"]:
                    self.communication = "AllGather"
                    y = x.place(group, "R")
            elif self.action == "headcopy":
                require(source in ("S-1", "R"), "invalid KV layout")
            elif self.action == "g":
                require(source == (axis if m.sequence else "R"), f"g input layout {source}")
                if m.sequence:
                    self.communication = "AllGather"
                    y = x.place(group, "R")
            elif self.action == "copy":
                require(source == "R", "copy boundary requires R")
            elif self.action == "shard" and (group != "tp" or m.sequence):
                require(source == "R", "shard boundary requires R")
                y = x.place(group, axis)
                self.communication = "Slice"
            elif self.action == "gather":
                required = "S-1" if self.args["axis"] == "feature" else axis
                require(source == required, f"AllGather expects {required}, got {source}")
                self.communication = "AllGather"
                y = x.place(group, "R")
            elif self.action in ("reduce", "f", "scatter"):
                require(source == "P", f"expected Partial before {self.action}, got {source}")
                if self.action == "scatter" or (self.action == "f" and m.sequence):
                    self.communication = "ReduceScatter"
                    y = x.place(group, "S-1" if self.args.get("axis") == "feature" else axis)
                else:
                    self.communication = "AllReduce"
                    y = x.place(group, "R")
            elif self.action == "exchange":
                target = self.args["to"]
                src, dst = (axis, "S-2") if target == "head" else ("S-2", axis)
                require(
                    len(x.shape) == 4 and source == src, "AllToAll expects [B,S,H,D] and matching source"
                )
                y = x.place(group, dst)
                self.communication = "AllToAll"
        return y

    def forward(self, need, dy):
        if self.communication in ("NoOp", "Slice"):
            self.view(
                "Y",
                "X",
                strides=strides(self.x.local(self.mesh)) if self.communication == "Slice" else None,
            )
            return Phase("Forward", aliases=self.views, comm=(self.communication, self.group, 0, 0))
        full = self.y if self.communication == "AllGather" else self.x
        return Phase(
            "Forward", ("X",), ("Y",), comm=transfer(self.communication, self.group, full, self.mesh)
        )


class g(Boundary):
    collective_forward = ("AllGather",)
    collective_backward = ("AllReduce", "ReduceScatter")
    action = "g"


class f(Boundary):
    accepts_partial = True
    collective_forward = ("AllReduce", "ReduceScatter")
    collective_backward = ("AllGather",)
    action = "f"


class CopyTP(Boundary):
    collective_backward = ("AllReduce",)
    action = "copy"


class CopyETP(CopyTP):
    parallel_axis = "etp"
    group = "etp"


class GatherHeads(Boundary):
    collective_forward = ("AllGather",)
    options: ClassVar[dict] = {"head": int}
    action = "heads"


class HeadGrad(Boundary):
    collective_backward = ("AllReduce",)
    action = "headcopy"


class AllGather(Boundary):
    collective_forward = ("AllGather",)
    options: ClassVar[dict] = {"axis": ("sequence", "feature")}
    action = "gather"


class AllReduce(Boundary):
    accepts_partial = True
    collective_forward = ("AllReduce",)
    action = "reduce"


class ExpertReduce(AllReduce):
    group = "etp"


class ReduceScatter(AllGather):
    accepts_partial = True
    collective_forward = ("ReduceScatter",)
    collective_backward = ("AllGather",)
    action = "scatter"


class SeqShard(Boundary):
    collective_backward = ("AllGather",)
    action = "shard"


class ContextShard(SeqShard):
    parallel_axis = "cp"
    group = "cp"


class ContextGather(AllGather):
    group = "cp"


class Ulysses(Boundary):
    collective_forward = collective_backward = ("AllToAll",)
    group = "cp"
    action = "exchange"
    options: ClassVar[dict] = {"to": ("head", "sequence")}


class SendRecv(Boundary):
    collective_forward = collective_backward = ("SendRecv",)
    parallel_axis = "pp"
    group = "pp"
    action = "send"
    options: ClassVar[dict] = {"stage": 0}


class NoOp(Boundary):
    pass


def transpose(rule, x, y, grad, mesh):
    """Select a declared reverse, never search for a communication path."""
    group = rule["group"]
    kind = rule["kind"]
    backward = "NoOp"
    if rule["reverse"] in ("copy", "g", "headcopy") and grad.at(group) == "P":
        require(rule["reverse"] != "headcopy" or x.at(group) == "R", "head gradient requires R")
        backward = "ReduceScatter" if x.at(group).startswith("S") else "AllReduce"
    elif kind == "ReduceScatter" or kind == "Slice":
        backward = "AllGather"
    elif kind == "AllGather":
        require(grad.at(group) == "R", "expected complete incoming gradient after gather")
        backward = "Slice"
    elif kind in ("SendRecv", "AllToAll"):
        backward = kind
    else:
        require(grad.at(group) != "P" or rule["reverse"] == "identity", "unexpected Partial gradient")
    dx = x.place(group, "R") if x.at(group) == "P" else x
    if rule["reverse"] == "identity":
        dx = grad
    if backward in ("NoOp", "Slice"):
        view = {
            "source": "dY",
            "offset": 0,
            "strides": strides(grad.local(mesh)) if backward == "Slice" else None,
        }
        return dx, Phase("Backward", aliases={"dX": view}, comm=(backward, group, 0, 0))
    full = dx if backward == "AllGather" else grad
    return dx, Phase("Backward", ("dY",), ("dX",), comm=transfer(backward, group, full, mesh))
