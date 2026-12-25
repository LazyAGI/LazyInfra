"""Table lookups and grouped n-gram embeddings."""
from math import prod

from ...common.contracts import InputError
from ..graph import GradMap, MathWork, OpSchema, Port
from .common import derived, discrete, input_tensor, require, result
from .registry import BuiltinOp
from .tensor import segment


class EmbeddingOp(BuiltinOp):
    signature = OpSchema((Port("table"), discrete("ids")), (Port("y"),),
                         {"indices": "tuple", "repeats": "count"})

    def infer(self, specs, attrs):
        table, ids = specs["table"], specs["ids"]
        total, width = table.shape
        refs = prod(ids.shape)
        rows = attrs.get("indices")
        if rows is not None:
            require(len(rows) == refs and all(type(i) is int and 0 <= i < total for i in rows),
                    "Embedding.ids", len(rows), refs)
        return result({"y": derived((refs, width), table)}, refs=refs, width=width,
                      unique=len(set(rows)) if rows is not None else None, table_rows=total)

    def work(self, domain, attrs):
        return MathWork(counts={"lookup": domain["refs"], "read_elements": domain["refs"]*domain["width"]})

    def vjp(self, ctx, output_grads, requested):
        domain = ctx.call.domain
        work = MathWork(counts={"scatter": domain["refs"]*domain["width"], "references": domain["refs"]})
        return GradMap({k: ctx.grad(k, "EmbeddingGrad", {"dy": output_grads["y"], "ids": ctx.primal("ids")},
                                   work, {"sparse": True}, static_output=True) for k in requested})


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


def engram_lookup(builder, table, rows, tokens, nonempty):
    """Read the selected table rows and sum the references for each token."""
    ids = input_tensor(builder, "engram_ids", (len(rows),))
    values = builder.apply("Embedding", {"table": table, "ids": ids}, {"indices": rows})["y"]
    return segment(builder, values, "ngram", tokens, len(rows), nonempty)
