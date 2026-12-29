"""Built-in definitions and the shared, versioned operator registry."""
from .activation import GELUOp, SwiGLUOp
from .attention import (CausalSDPAOp, ChannelPoolOp, DenseAttentionOp, IndexOp,
                        PackedAttentionOp, RotaryTableOp, SparseAttentionOp, SparseAttentionWithSinkOp)
from .embedding import EmbeddingOp, MemoryGateOp
from .linear import GroupedMatmulOp, LinearOp
from .loss import LossOp
from .moe import (CombineOp, CompactCombineOp, CompactDispatchOp, DispatchOp, RouteScaleOp,
                  RouteSumOp, RouterOp, SoftmaxRouterOp)
from .normalization import RMSNormOp
from .registry import MissingOperation, OpDef, OpRegistry
from .residual import AddOp, MixOp, StreamCollapseOp, StreamExpandOp, StreamFactorsOp
from .tensor import AtenOp, CopyOp, ExtendedAtenOp, ReduceOp, SegmentOp, SegmentWithMarkersOp, ViewOp

__all__ = ["MissingOperation", "OpDef", "OpRegistry", "default_registry"]

# Additive built-ins only participate in a D03 snapshot when referenced.
IR_OPERATORS = {
    ("SegmentWithMarkers", 1): SegmentWithMarkersOp,
    ("ChannelPool", 1): ChannelPoolOp,
    ("MemoryGate", 1): MemoryGateOp,
    ("SparseAttentionWithSink", 1): SparseAttentionWithSinkOp,
    ("RouteScale", 1): RouteScaleOp, ("RouteSum", 1): RouteSumOp,
    ("PackedAttention", 1): PackedAttentionOp, ("GELU", 1): GELUOp,
    ("StreamFactors", 1): StreamFactorsOp, ("StreamCollapse", 1): StreamCollapseOp,
    ("StreamExpand", 1): StreamExpandOp,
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
