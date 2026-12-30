"""Autograd operates on bound port tables and phase metadata. No numerical differentiation."""

from __future__ import annotations

from dataclasses import dataclass

from frozendict import deepfreeze, frozendict

from .contracts import FLOAT, EnumValue, Spec, ports, require
from .model import bind_forward, flatten, infer_node


@dataclass(frozen=True)
class GradientTargets:
    targets: tuple[str, ...] | None = None
    inputs: tuple[str, ...] = ()
    freeze: tuple[str, ...] = ()
    stop: tuple[str, ...] = ()

    def __post_init__(self):
        for key, values in vars(self).items():
            if key == "targets" and values is None:
                continue
            require(
                isinstance(values, (list, tuple)) and all(isinstance(v, str) for v in values),
                f"{key} expects a sequence of names",
            )
            object.__setattr__(self, key, tuple(values))

    @classmethod
    def from_training(cls, training):
        return cls(
            training.get("targets"),
            training.get("inputs", ()),
            training.get("freeze", ()),
            training.get("stop", ()),
        )


@dataclass(frozen=True)
class ModelIR:
    """A joint TrainingGraph. Gradients refer to forward value or parameter IDs."""

    forward: frozendict
    goals: GradientTargets
    seeds: tuple[str, ...]
    backward: frozendict

    def portable(self):
        return self.forward | {
            "autograd": {"goals": vars(self.goals).copy(), "seeds": self.seeds, "nodes": self.backward}
        }


def _phases(node, op, need, dy):
    # A boundary's transpose depends on the eventual layout. Keep the logical edge.
    if op.reverse:
        return {"Backward": {"reads": ("dY",), "writes": ("dX",), "forward_reads": ()}}
    refs = node["inputs"] | node["params"] | node["outputs"] | node["aux"]
    phases = {}
    for phase in op.backward(need, dy):
        reads = [a.ref for a in ports(phase.reads) if a.when and a.count]
        writes = [a.ref for a in ports(phase.writes) if a.when and a.count]
        for dest, view in phase.aliases.items():
            reads.append(view["source"])
            writes.append(dest)
        phases[phase.name] = {
            "reads": reads,
            "writes": writes,
            "forward_reads": tuple(refs[k] for k in reads if k not in dy),
        }
    return phases


def _restore_op(model, node):
    # A persisted forward graph has specs, not live Python Op instances.
    values = model["values"]
    xs = [
        Spec(tuple(values[v]["shape"]), values[v]["dtype"]) if v else None
        for v in node["inputs"].values()
    ]
    return infer_node(node["path"], node, xs)


def differentiate(model, goals, *, kernels=None):
    """Compute logical dependencies once, before any mesh or placement is selected."""
    require(model["schema"] == "flow.model.2", "invalid model IR")
    if "autograd" in model:
        # Rebind a serialized graph from its source tables, including old forward-only files.
        model = {k: v for k, v in model.items() if k != "autograd"}
    outputs = model["outputs"]
    targets = goals.targets
    frozen = set(goals.freeze)
    stop = set(goals.stop)
    params = model["parameters"]
    require(stop <= model["values"].keys(), "unknown stop-gradient value")
    require(frozen <= params.keys(), "unknown frozen parameter")
    if targets is None:
        targets = [
            k
            for k, v in outputs.items()
            if any(model["values"][i]["dtype"] in FLOAT for i in flatten(v))
        ]
    require(set(targets) <= outputs.keys(), "unknown gradient target")
    seeds = list(dict.fromkeys(i for k in targets for i in flatten(outputs[k])))
    for key in seeds:
        require(model["values"][key]["dtype"] in FLOAT, "gradient seed must be floating point")
    trainable = params.keys() - frozen
    active = set(trainable)
    for k in goals.inputs:
        require(
            "@" + k in model["inputs"] and model["values"]["@" + k]["dtype"] in FLOAT,
            "invalid gradient input",
        )
        active.add("@" + k)
    for node in model["nodes"].values():
        sources = node["inputs"] | node["params"]
        for out, keys in node["grad_routes"].items():
            if any(sources[k] in active and sources[k] not in stop for k in keys):
                active.add(node["outputs"][out])
    required = set(seeds) & (active - stop)
    backward = {}
    for name, node in reversed(model["nodes"].items()):
        dys = ["d" + k for k, v in node["outputs"].items() if v in required]
        candidates = {k for dy in dys for k in node["grad_routes"][dy[1:]]}
        need = []
        for k, v in (node["inputs"] | node["params"]).items():
            if k in candidates and v in active and v not in stop:
                need.append(k)
                required.add(v)
        phases = {}
        if need:
            op = kernels[name] if kernels is not None else _restore_op(model, node)
            phases = _phases(node, op, tuple(need), tuple(dys))
        backward[name] = {"need": need, "dy": dys, "phases": phases}
    # Bare DSL identifiers are str subclasses. Persist their validated spelling.
    forward = deepfreeze(model, custom_converters={EnumValue: str})
    return ModelIR(forward, goals, tuple(s for s in seeds if s in required), deepfreeze(backward))


def trace(source, inputs, *, symbols=None, arguments=None, goals=GradientTargets()) -> ModelIR:
    model, kernels = bind_forward(source, inputs, symbols=symbols, arguments=arguments)
    return differentiate(model, goals, kernels=kernels)
