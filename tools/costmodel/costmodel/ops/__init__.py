"""Native rules and Python overrides share one registry and the same schema."""

from functools import cache

from costmodel.native import (
    Access,
    BackwardContext,
    Component,
    InferContext,
    LocalTensorSpec,
    LogicalResult,
    Op,
    PartitionContext,
    PartitionResult,
    Phase,
    Schema,
    TensorSpec,
    Transfer,
    View,
    WorkloadContext,
    components,
    operators,
    register_op,
    schema,
)


@cache
def __getattr__(name):
    """Create the subclass entry point only for an explicitly imported rule."""
    if name not in operators():
        raise AttributeError(name)

    def init(self):
        Op.__init__(self, name)

    return type(name, (Op,), {"__init__": init, "_op_init": init})


Linear = __getattr__("Linear")


__all__ = [
    "Access",
    "BackwardContext",
    "Component",
    "InferContext",
    "Linear",
    "LocalTensorSpec",
    "LogicalResult",
    "Op",
    "PartitionContext",
    "PartitionResult",
    "Phase",
    "Schema",
    "TensorSpec",
    "Transfer",
    "View",
    "WorkloadContext",
    "components",
    "operators",
    "register_op",
    "schema",
]
