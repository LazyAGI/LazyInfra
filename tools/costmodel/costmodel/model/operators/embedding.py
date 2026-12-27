"""Table lookups and grouped n-gram embeddings."""
from ...common.contracts import InputError
from ..graph import MathWork
from .registry import OpDef


class EmbeddingOp(OpDef):

    def work(self, domain, attrs):
        return MathWork(counts={"lookup": domain["refs"], "read_elements": domain["refs"]*domain["width"]})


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
