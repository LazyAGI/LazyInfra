"""Public preparation boundary for logical analysis of each frozen attempt."""
from collections.abc import Mapping
from dataclasses import replace
from functools import partial

from ..common.contracts import InputError, digest
from .builder import GradBuilder, GraphBuilder
from .flash import FlashModel
from .graph import MissingOperation, Module, ParameterRef, TensorSpec
from .ops import default_registry
from .update import UpdateBuilder


class ProjectionModel(Module):
    """Declared two-dimensional projections, optional RMSNorm and shared weights."""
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
                x = b.apply("Linear", {"x": x, "w": w}, {"transpose_w": transpose})["y"]
                if layer.get("norm"):
                    gamma = b.store.declare(ParameterRef(f"gamma{i}", (n,), dtype,
                                                         layer.get("freeze_norm", False)))
                    scale = b.store.read(gamma, b.metadata["version"])
                    x = b.apply("RMSNorm", {"x": x, "gamma": scale},
                                {"epsilon": layer.get("epsilon", 1e-6)})["y"]
        return {"y": x}


class ModelAnalyzer:
    def __init__(self, registry=None):
        self.registry = registry or default_registry()

    def analyze(self, task, workload):
        spec = task.get("model", {})
        if isinstance(spec, str):
            spec = {"kind": spec}
        if isinstance(spec, Module):
            module, spec = spec, {}
        elif isinstance(spec, Mapping):
            kind = spec.get("kind")
            if kind == "F5":
                spec = dict(spec, width=3, dx=True, layers=(
                    {"weight": "W", "width": 5, "transpose": True},))
                module = ProjectionModel(spec)
            elif kind == "projection" and spec.get("layers"):
                module = ProjectionModel(spec)
            elif kind == "flash":
                module = FlashModel(spec, workload)
            else:
                module = None
        else:
            raise InputError("model", "model")
        dtype = task.get("precision", "BF16")
        if isinstance(dtype, Mapping):
            dtype = dtype.get("storage", dtype.get("parameter", "BF16"))
        graphs = {}
        for s, sequence in enumerate(workload.sequences):
            version = 0
            for t, update in enumerate(sequence.updates):
                b = GraphBuilder(self.registry)
                b.store.initialize = partial(UpdateBuilder.initialize,
                                             optimizer=task.get("optimizer", "elementwise"))
                b.metadata.update({
                    "sequence": s, "attempt": t, "version": version, "dtype": dtype, "source": workload.source,
                    "tokens": update.tokens, "denominator": update.denominator,
                    "supervised": sum(weight > 0 for p in update.packs for _, _, weight in p.labels),
                    "local_denominators": tuple(p.denominator for p in update.packs),
                    "input_key": digest((update.positions, update.packs)),
                })
                for tensor in spec.get("tensors", task.get("tensors", ())):
                    b.store.declare(tensor)
                if module is None:
                    b.pending("missing_operations", "model", "module and gradient declarations")
                else:
                    try:
                        outputs = module.build(b, {"update": update, "workload": workload})
                        if not b.gaps:
                            self._training(b, outputs, update, task)
                    except MissingOperation as exc:
                        b.pending("missing_operations", exc.location, exc.key)
                graphs[s, t] = b.freeze()
                version = b.metadata.get("published", version)
        first = graphs.pop((0, 0))
        extra_gaps = tuple(replace(gap, location=f"sequence[{s}].update[{t}].{gap.location}")
                           for (s, t), graph in graphs.items() for gap in graph.gaps)
        return replace(first, attempts=graphs, gaps=first.gaps + extra_gaps)

    @staticmethod
    def _training(b, outputs, update, task):
        if outputs.get("loss") is not None:
            loss = outputs["loss"]
        else:
            y = outputs["y"]
            u = b.metadata["supervised"]
            rows = y.spec.shape[0]
            if rows != u:
                if rows != update.tokens:
                    raise InputError("supervised_rows", "loss", rows, u)
                mapping = b.source("supervised", TensorSpec((u,), "int32", False))
                y = b.apply("Segment", {"x": y, "map": mapping},
                            {"rows": u, "references": u, "kind": "supervised"})["y"]
            labels = b.source("labels", TensorSpec((u,), "int32", False))
            weights = b.source("weights", TensorSpec((u,), "FP32", False))
            loss_kind = task.get("loss", "cross_entropy")
            if isinstance(loss_kind, Mapping):
                loss_kind = loss_kind.get("kind", "cross_entropy")
            with b.module("loss"):
                loss = b.apply("Loss", {"x": y, "labels": labels, "weights": weights},
                               {"kind": loss_kind})["loss"]
        GradBuilder().build(b, loss)
        if not b.gaps:
            UpdateBuilder().build(b, update, task.get("optimizer", "elementwise"), b.metadata["version"])
