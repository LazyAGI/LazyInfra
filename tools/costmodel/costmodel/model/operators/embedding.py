"""Table lookups and grouped n-gram embeddings."""
from math import prod

from ...common.contracts import InputError
from ..graph import MathWork
from .common import OpSchema, Port, concrete, derived, discrete, require, result
from .registry import OpDef


class EmbeddingOp(OpDef):
    check_bound = True
    signature = OpSchema((Port("table"), discrete("ids")), (Port("y"),),
                         {"indices": "tuple", "repeats": "count"})

    def infer(self, specs, attrs):
        table, ids = specs["table"], specs["ids"]
        require(ids.dtype in ("int32", "int64"), "Embedding.ids", ids.dtype, reason="dtype")
        total, width = table.shape
        refs = prod(ids.shape)
        rows = attrs.get("indices")
        if rows is not None:
            require(not concrete(refs) or len(rows) == refs, "Embedding.ids", len(rows), refs)
            require(all(type(i) is int and i >= 0 for i in rows)
                    and (not concrete(total) or max(rows, default=-1) < total), "Embedding.ids")
        return result({"y": derived((refs, width), table)}, refs=refs, width=width,
                      unique=len(set(rows)) if rows is not None else None, table_rows=total)

    def work(self, domain, attrs):
        return MathWork(counts={"lookup": domain["refs"], "read_elements": domain["refs"]*domain["width"]})

    def vjp(self, ctx, output_grads, requested):
        domain = ctx.call.domain
        work = MathWork(counts={"scatter": domain["refs"]*domain["width"], "references": domain["refs"]})
        return {k: ctx.grad(k, "EmbeddingGrad", {"dy": output_grads["y"], "ids": ctx.primal("ids")},
                           work, {"sparse": True}, static_output=True) for k in requested}


def engram_rows(builder, entries, positions, layer, length, gram, heads):
    """Collect table references in token order and count occupied output rows."""
    rows = []
    nonempty = 0
    for pos in positions:
        indices = entries.get(pos, {}).get(layer, {}).get("rows")
        if indices is None:
            builder.pending("missing_engram", f"layer.{layer}.engram", pos)
            break
        if len(indices) > min(pos[-1], gram - 1) * heads or any(row >= length for row in indices):
            raise InputError("engram_range", f"layer.{layer}.engram", pos)
        rows.extend(indices)
        nonempty += bool(indices)
    return tuple(rows), nonempty


class MemoryGateOp(OpDef):
    """Add a shared value to each stream through a signed-root cosine gate.

    The projection contains S keys and one shared value. The dot product
    uses learned elementwise Q/K weights and unweighted RMS statistics.
    """
    check_bound = True
    signature = OpSchema((Port("state"), Port("kv"), Port("q_weight"), Port("k_weight")), (Port("y"),), {})

    def infer(self, specs, attrs):
        state, kv = specs["state"], specs["kv"]
        rows, streams, width = state.shape
        require(kv.shape == (rows, (streams+1)*width), "MemoryGate.kv")
        require(specs["q_weight"].shape == specs["k_weight"].shape == (streams, width), "MemoryGate.weights")
        return result({"y": derived(state.shape, state, kv, specs["q_weight"], specs["k_weight"])},
                      rows=rows, streams=streams, width=width)

    def work(self, domain, attrs):
        streams, width = domain["streams"], domain["width"]
        groups = domain["rows"]*streams
        # Two sums of squares, weighted dot, normalization and residual FMA.
        return MathWork(counts={"weights": streams*width, "rms": 2*groups*(2*width+2),
                                "dot": groups*(3*width+2), "gate": 7*groups, "residual": 2*groups*width})

    def vjp(self, ctx, output_grads, requested):
        d = ctx.call.domain
        rows, streams, width = d["rows"], d["streams"], d["width"]
        groups = rows*streams
        size = groups*width
        reads = {key: ctx.primal(key) for key, _ in ctx.call.inputs.items()}
        reads["dy"] = output_grads["y"]
        # Shared adjoint: reduce dY * V and differentiate the signed-root sigmoid.
        shared = groups*(2*width-1+6)
        work = {"state": 6*size, "kv": 5*size + rows*width*(2*streams-1),
                "q_weight": 3*size, "k_weight": streams*width}
        if not any(k.name == "q_weight" for k in requested):
            work["k_weight"] = 3*size
        grads = {}
        for key in requested:
            cost = work[key.name]
            grads[key] = ctx.grad(key, "MemoryGateGrad", reads, MathWork(cost+shared), {"target": key.name})
            shared = 0
        return grads
