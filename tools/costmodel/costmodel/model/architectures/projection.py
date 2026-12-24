"""Projection stacks composed from shared graph operations."""
from ..graph import Module, ParameterRef, TensorSpec


class ProjectionModel(Module):
    """Declared two-dimensional projections, optional RMSNorm and shared weights."""
    __snapshot_module__ = "costmodel.model"

    def __init__(self, model):
        super().__init__("projection")
        self.model = model

    def build(self, b, inputs):
        m = inputs["update"].tokens
        dtype = b.metadata["dtype"]
        shape = (m, self.model.get("width", 3))
        x = b.source("X", TensorSpec(shape, dtype, self.model.get("dx", True)))
        for i, layer in enumerate(self.model["layers"]):
            with b.module(f"projection.{i}"):
                transpose = layer.get("transpose", False)
                k, n = x.spec.shape[1], layer["width"]
                name = layer.get("weight", f"W{i}")
                ref = b.store.declare(ParameterRef(name, (n, k) if transpose else (k, n), dtype,
                                                   layer.get("frozen", False), layer.get("group", "default")))
                w = b.store.read(ref, b.metadata["version"])
                x = b.apply("Linear", {"x": x, "w": w}, {"transpose_w": transpose},
                            precision=layer.get("precision"))["y"]
                if layer.get("norm"):
                    gamma = b.store.declare(ParameterRef(f"gamma{i}", (n,), dtype,
                                                         layer.get("freeze_norm", False)))
                    scale = b.store.read(gamma, b.metadata["version"])
                    x = b.apply("RMSNorm", {"x": x, "gamma": scale},
                                {"epsilon": layer.get("epsilon", 1e-6)})["y"]
        return {"y": x}
