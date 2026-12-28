"""Built-in definitions and the shared, versioned operator registry."""
from .activation import SwiGLUOp
from .attention import CausalSDPAOp, DenseAttentionOp, IndexOp, RotaryTableOp, SparseAttentionOp
from .embedding import EmbeddingOp
from .linear import GroupedMatmulOp, LinearOp
from .loss import LossOp
from .moe import CombineOp, CompactCombineOp, CompactDispatchOp, DispatchOp, RouterOp, SoftmaxRouterOp
from .normalization import RMSNormOp
from .registry import MissingOperation, OpDef, OpRegistry
from .residual import AddOp, MixOp
from .tensor import AtenOp, CopyOp, ExtendedAtenOp, ReduceOp, SegmentOp, ViewOp

__all__ = ["MissingOperation", "OpDef", "OpRegistry", "default_registry"]

# Additive built-ins only participate in a D03 snapshot when referenced.
IR_OPERATORS = {
    ("CompactDispatch", 1): CompactDispatchOp, ("CompactCombine", 1): CompactCombineOp,
    ("SoftmaxRouter", 1): SoftmaxRouterOp, ("RotaryTable", 1): RotaryTableOp,
    ("DenseAttention", 1): DenseAttentionOp, ("CausalSDPA", 1): CausalSDPAOp,
}


def default_registry(*, extended_aten=False):
    definitions = {
        **{"aten." + name: AtenOp() for name in AtenOp.supported},
        "Linear": LinearOp(), "Add": AddOp(), "Reduce": ReduceOp(), "Loss": LossOp(),
        "RMSNorm": RMSNormOp(), "View": ViewOp(), "Copy": CopyOp(), "Embedding": EmbeddingOp(),
        "Router": RouterOp(), "Dispatch": DispatchOp(), "Combine": CombineOp(),
        **{key: op() for key, op in IR_OPERATORS.items()},
        "GroupedMatmul": GroupedMatmulOp(), "SparseAttention": SparseAttentionOp(),
        "SwiGLU": SwiGLUOp(), "Segment": SegmentOp(), "Mix": MixOp(), "Index": IndexOp(),
    }
    if extended_aten:
        definitions.update({"aten." + name: ExtendedAtenOp() for name in ExtendedAtenOp.supported})
    return OpRegistry(definitions)
