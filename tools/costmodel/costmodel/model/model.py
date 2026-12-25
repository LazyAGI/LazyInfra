"""Public preparation boundary for logical analysis of each frozen attempt."""
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from inspect import getsource
from types import SimpleNamespace

from ..common.contracts import Failure, InputError, Record, digest, snapshot_module
from .builder import GradBuilder, GraphBuilder
from .graph import Extent, Module, TrainingGraph
from .operators import MissingOperation, OpDef, default_registry
from .operators.common import input_tensor
from .operators.optimizer import UpdateBuilder
from .operators.registry import resolve_at
from .operators.tensor import segment
from .precision import BITS, PrecisionCompiler, validate_policy, validate_ports
from .workload import CountedUpdate, access, packed_counts, wave_shapes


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
        ports = {label for key, ref in node.inputs.items()
                 if ref is None or hasattr(ref, "spec") and ref.spec.dtype.lower() in BITS
                 for label in (key.name, str(key))}
        yield name, phase, ports
        if role:
            yield role, phase, ports
        if origin.id in local:
            local[origin.id].setdefault(phase, set()).update(ports)
    for key, directions in instances.items():
        _, _, name, role = precision_target(graph, graph.calls[key.index])
        validate_ports(role or name, directions, [local[key]])


@lru_cache(None)
def _revision(definition):
    try:
        return digest(getsource(definition))
    except (OSError, TypeError):
        return digest((definition.__module__, definition.__qualname__))


def _operations(graph, registry):
    operations = {}
    for i, node in enumerate(graph.calls):
        if node.id.index != i or any(graph.values[v.value_id] != v or v.value_id.node.index >= i
                                     for _, v in node.inputs.items() if v is not None):
            raise InputError("reference", node.module)
        if node.phase != "forward":
            continue
        op = resolve_at(registry, node.key, node.module)
        vjp = getattr(type(op), "vjp", None)
        if node.requested and (not callable(vjp) or vjp is OpDef.vjp):
            raise MissingOperation(node.key, f"{node.module}.{node.op}.{node.requested[0]}")
        if node.key not in operations:
            methods = (type(op).infer, type(op).work, type(op).replay_rule, vjp)
            operations[node.key] = (snapshot_module(type(op)), type(op).__qualname__,
                                    op.capabilities, tuple(_revision(f) for f in methods if f))
    return operations


@dataclass(frozen=True)
class ModelBundle(Record):
    structure: Mapping
    graph: TrainingGraph
    manifest: Mapping
    coverage: Mapping
    schema: str = "ModelBundle.v1"

    def __post_init__(self):
        super().__post_init__()
        if self.schema != "ModelBundle.v1" or self.graph.schema != "D02.v1":
            raise InputError("version", "bundle")
        if (self.graph.attempts or self.graph.gaps or self.manifest["graph"] != self.graph.fingerprint
                or self.manifest["source_version"] != self.coverage["source_version"]
                or self.manifest["structure"] != digest((self.structure, self.coverage))):
            raise InputError("digest_mismatch", "bundle")

    def validate(self, registry):
        if self.manifest["operations"] != _operations(self.graph, registry):
            raise InputError("version", "bundle.operations")

    @property
    def fingerprint(self):
        return digest((self.schema, self.structure, self.manifest, self.coverage))


def _bind(value, bindings):
    if isinstance(value, Extent):
        if not value.args:
            return bindings[value.name]
        a, b = _bind(value.args, bindings)
        return {"mul": a*b, "add": a+b, "sub": a-b}[value.name]
    if isinstance(value, tuple):
        return tuple(_bind(v, bindings) for v in value)
    return value


class ModelAnalyzer:
    def __init__(self, registry=None):
        self.registry = registry or default_registry()

    def extract(self, model, loss, tensors):
        """Trace global shapes and gradients without an update, sample, or optimizer."""
        spec = dict(model) if isinstance(model, Mapping) else {"kind": model}
        groups = spec.pop("compositions", ())
        if isinstance(model, Module):
            module = model
            spec = {"module": snapshot_module(type(module)), "class": type(module).__qualname__}
        else:
            from .architectures import declared

            module = declared(spec)
            if isinstance(module, Failure):
                return module
            tensors = spec.pop("tensors", tensors)
        if isinstance(loss, Mapping) and set(loss) - {"kind"}:
            raise InputError("structure", "loss")
        version = spec.get("source_version", _revision(type(module)))
        if not isinstance(version, str) or not version:
            raise InputError("source_version", "model")
        b = GraphBuilder(self.registry)
        tokens, supervised = Extent("tokens"), Extent("supervised")
        b.metadata.update(dtype="parameter", version=0, supervised=supervised)
        for tensor in tensors:
            b.store.declare(tensor)
        outputs = module.build(b, {"update": SimpleNamespace(tokens=tokens)})
        for group in groups:
            b.composition(**group)
        if not b.gaps:
            objective = outputs.get("loss")
            if objective is None:
                y = outputs["y"]
                if y.spec.shape[0] != supervised:
                    if y.spec.shape[0] != tokens:
                        raise InputError("supervised_rows", "loss", y.spec.shape[0], tokens)
                    b.metadata["optional_selection"] = len(b.calls)
                    mapping = input_tensor(b, "supervised", (supervised,))
                    y = segment(b, y, "supervised", supervised, supervised, mapping=mapping)
                labels = input_tensor(b, "labels", (supervised,))
                weights = input_tensor(b, "weights", (supervised,), "FP32")
                kind = loss.get("kind", "cross_entropy") if isinstance(loss, Mapping) else loss
                with b.module("loss"):
                    objective = b.apply("Loss", {"x": y, "labels": labels, "weights": weights},
                                        {"kind": kind})["loss"]
            b.metadata["objective"] = objective.value_id
            GradBuilder().build(b, objective)
        if b.gaps:
            return Failure("PENDING", "missing_semantics", b.gaps[0].location, causes=b.gaps)
        for (name, _), value in b.store.versions.items():
            if not value.spec.parameter.frozen and value.value_id not in b.gradients:
                return Failure("PENDING", "missing_semantics", name, required="parameter gradient")
        if hasattr(module, "regions"):
            module.regions(b)
        graph = b.freeze()
        structure = dict(model=spec, loss=loss, symbols={"tokens": ">=1", "supervised": "0..tokens"})
        coverage = dict(mode="static", source=type(module).__qualname__, source_version=version,
                        modules=tuple(dict.fromkeys(n.module for n in graph.calls)))
        manifest = dict(graph=graph.fingerprint, operations=_operations(graph, self.registry),
                        structure=digest((structure, coverage)), source_version=version)
        return ModelBundle(structure, graph, manifest, coverage)

    @staticmethod
    def _instantiate(b, template, overrides):
        """Re-infer graph work and derivatives using only the saved calls and registered primitives."""
        values = {}
        meta = template.metadata
        nodes = {}
        bindings = b.metadata
        optional = meta.get("optional_selection") if bindings["supervised"] == bindings["tokens"] else None
        for node in template.calls:
            if meta["objective"] in values or node.phase == "backward":
                break
            if node.id.index == optional:
                continue
            if optional is not None and node.id.index == optional + 1:
                values[node.outputs["y"].value_id] = values[node.inputs["x"].value_id]
                continue
            with b.module(node.module):
                if node.phase == "source":
                    ref = node.outputs["value"]
                    spec = ref.spec
                    dtype = bindings["dtype"] if spec.dtype == "parameter" else spec.dtype
                    if spec.parameter:
                        owner = b.store.declare(replace(spec.parameter, dtype=dtype))
                        value = b.store.read(owner, bindings["version"])
                    else:
                        spec = replace(spec, shape=_bind(spec.shape, bindings), dtype=dtype)
                        value = b.source(node.attrs["name"], spec, node.op)
                    values[ref.value_id] = value
                else:
                    inputs = ((k, values[v.value_id] if v else None) for k, v in node.inputs.items())
                    attrs = {k: _bind(v, bindings) for k, v in node.attrs.items()}
                    role = meta.get("precision_roles", {}).get(node.id)
                    intent = meta.get("precision_instances", {}).get(node.id)
                    outputs = b.apply(node.key, inputs, attrs, role=role.rsplit(".", 1)[1] if role else None,
                                      precision=overrides.get(f"{node.module}.{node.op}", intent))
                    nodes[node.id.index] = b.calls[-1].id.index
                    values.update((ref.value_id, outputs[key]) for key, ref in node.outputs.items())
        for path, group in meta.get("compositions", {}).items():
            # Parameter initialization inserts nodes. Bind all ports through the value map.
            ports = {kind: {k: values[v].value_id for k, v in group[kind].items()}
                     for kind in ("inputs", "outputs", "parameters")}
            b.metadata.setdefault("compositions", {})[path] = dict(
                ports, nodes=tuple(nodes[i] for i in group["nodes"]),
                effects=tuple(nodes[i] for i in group["effects"]))
        GradBuilder().build(b, values[meta["objective"]])

    def bind(self, bundle, task, workload):
        bundle.validate(self.registry)
        if isinstance(workload.sequences[0].updates[0], CountedUpdate):
            return self._counted(bundle.graph, task, workload)
        dtype = task.get("precision", "BF16")
        if isinstance(dtype, Mapping):
            dtype = dtype.get("storage", dtype.get("parameter", "BF16"))
        precision = task.get("precision_policy")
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
                template = bundle.graph
                for layer in template.routers:
                    if layer in update.routes:
                        b.metadata[f"route.{layer}"] = update.routes[layer].histogram
                    else:
                        b.pending("missing_routes", f"layer.{layer}")
                if "sources" in template.metadata:
                    access(b, workload, update, template.metadata["sources"], template.metadata["structure"])
                    patches = [p for pack in update.packs for p in pack.images]
                    if patches and not bundle.structure["model"].get("vision_enabled"):
                        b.pending("missing_operations", "vision")
                    sizes = [p.grid[0]*p.grid[1] for p in patches]
                    b.metadata.update(patches=sum(sizes), merged=sum(len(p.merge) for p in patches),
                                      vision_pairs=sum(n*n for n in sizes))
                if not b.gaps:
                    self._instantiate(b, template, task.get("precision_overrides", {}))
                if not b.gaps:
                    UpdateBuilder().build(b, update, task["optimizer"], version)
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

    def _counted(self, template, task, workload):
        from .placement import place

        training = task["placement"]
        update = workload.sequences[0].updates[0]
        shapes = tuple(wave_shapes(workload, training))
        indexes = {shape: i for i, shape in enumerate(dict.fromkeys(shapes))}
        counts = [packed_counts(shape, workload, training, template, task["policy"]) for shape in indexes]
        replicas = training["world_size"] // training["pp"]
        algorithm = task["optimizer"]
        if algorithm == "muon":
            algorithm = dict(kind=algorithm, iterations=task["policy"]["muon_steps"])
        graphs = []
        for bindings in counts:
            b = GraphBuilder(self.registry)
            b.metadata.update(bindings, sequence=0, attempt=0, version=0, dtype="BF16", replicas=replicas)
            self._instantiate(b, template, {})
            UpdateBuilder().build(b, update, algorithm if algorithm != "adamw" else "elementwise")
            place(b, task, template, counts)
            graphs.append(b.freeze())
        waves = tuple(indexes[shape] for shape in shapes)
        total = sum(graphs[i].effective_flops * replicas + graphs[i].metadata.get("group_flops", 0)
                    for i in waves)
        tokens = sum(shape[0] for shape in shapes) * replicas
        meta = dict(graphs[0].metadata, waves=waves, variants=tuple(graphs[1:]), global_tokens=tokens,
                    effective_tokens=update.tokens, effective_flops=total)
        return replace(graphs[0], metadata=meta)
