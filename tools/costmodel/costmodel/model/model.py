"""Public preparation boundary for logical analysis of each frozen attempt."""
from collections.abc import Mapping
from dataclasses import replace
from functools import partial

from ..common.contracts import InputError, digest
from .architectures import FlashModel, ProjectionModel
from .builder import GradBuilder, GraphBuilder
from .graph import Module
from .operators import MissingOperation, default_registry
from .operators.common import input_tensor
from .operators.optimizer import UpdateBuilder
from .operators.tensor import segment
from .precision import BITS, PrecisionCompiler, validate_policy, validate_ports


def precision_target(graph, node):
    """A VJP uses the selector of its forward call and its own operand ports."""
    phase = graph.metadata.get("precision_gradients", {}).get(node.id, node.phase)
    if node.forward is not None:
        node = graph.calls[node.forward.index]
    if phase == "update":
        phase = "optimizer"
    role = graph.metadata.get("precision_roles", {}).get(node.id)
    return node, phase, f"{node.module}.{node.op}", role


def _precision_calls(graph):
    instances = graph.metadata.get("precision_instances", {})
    local = {key: {} for key in instances}
    for node in graph.calls:
        if node.phase == "source":
            continue
        origin, phase, name, role = precision_target(graph, node)
        ports = set()
        for key, ref in node.inputs.items():
            if ref is None or hasattr(ref, "spec") and ref.spec.dtype.lower() in BITS:
                ports.update((key.name, str(key)))
        yield name, phase, ports
        if role:
            yield role, phase, ports
        if origin.id in local:
            local[origin.id].setdefault(phase, set()).update(ports)
    for key, directions in instances.items():
        _, _, name, role = precision_target(graph, graph.calls[key.index])
        validate_ports(role or name, directions, [local[key]])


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
        precision = spec.get("precision_policy", task.get("precision_policy"))
        if precision is not None:
            PrecisionCompiler(precision)
        graphs = {}
        for s, sequence in enumerate(workload.sequences):
            version = 0
            for t, update in enumerate(sequence.updates):
                b = GraphBuilder(self.registry)
                if precision:
                    b.metadata["precision_policy"] = precision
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
        attempts = (first, *graphs.values())
        if (precision or any(g.metadata.get("precision_instances") for g in attempts)) and not (
                first.gaps or extra_gaps):
            validate_policy(precision or {}, (call for g in attempts for call in _precision_calls(g)))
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
                mapping = input_tensor(b, "supervised", (u,))
                y = segment(b, y, "supervised", u, u, mapping=mapping)
            labels = input_tensor(b, "labels", (u,))
            weights = input_tensor(b, "weights", (u,), "FP32")
            loss_kind = task.get("loss", "cross_entropy")
            if isinstance(loss_kind, Mapping):
                loss_kind = loss_kind.get("kind", "cross_entropy")
            with b.module("loss"):
                loss = b.apply("Loss", {"x": y, "labels": labels, "weights": weights},
                               {"kind": loss_kind})["loss"]
        GradBuilder().build(b, loss)
        if not b.gaps:
            UpdateBuilder().build(b, update, task.get("optimizer", "elementwise"), b.metadata["version"])
