"""Built-in definitions and the shared, versioned operator registry."""
from .activation import SwiGLUOp
from .attention import IndexOp, SparseAttentionOp
from .embedding import EmbeddingOp
from .linear import GroupedMatmulOp, LinearOp
from .loss import LossOp
from .moe import CombineOp, DispatchOp, RouterOp
from .normalization import RMSNormOp
from .registry import MissingOperation, OpDef, OpRegistry
from .residual import AddOp, MixOp
from .tensor import AtenOp, CopyOp, ReduceOp, SegmentOp, ViewOp

__all__ = ["MissingOperation", "OpDef", "OpRegistry", "default_registry"]


def default_registry():
    return OpRegistry({
        **{"aten." + name: AtenOp() for name in AtenOp.supported},
        "Linear": LinearOp(), "Add": AddOp(), "Reduce": ReduceOp(), "Loss": LossOp(),
        "RMSNorm": RMSNormOp(), "View": ViewOp(), "Copy": CopyOp(), "Embedding": EmbeddingOp(),
        "Router": RouterOp(), "Dispatch": DispatchOp(), "Combine": CombineOp(),
        "GroupedMatmul": GroupedMatmulOp(), "SparseAttention": SparseAttentionOp(),
        "SwiGLU": SwiGLUOp(), "Segment": SegmentOp(), "Mix": MixOp(), "Index": IndexOp(),
    })
