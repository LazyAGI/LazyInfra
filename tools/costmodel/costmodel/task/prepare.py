"""Task-level entry point. The frozen result is reusable across candidates."""
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from operator import attrgetter
import re

from ..common.contracts import Failure, InputError, Record, Snapshot, digest, freeze, readiness, snapshot_module
from ..hardware.hardware import HardwareModel, MachineSpec
from ..hardware.performance import PerformanceModel
from ..model.graph import TrainingGraph
from ..model.model import ModelAnalyzer, ModelBundle
from ..model.operators import OpRegistry, default_registry
from ..model.workload import CountedUpdate, WorkloadBuilder, _training
from .catalog import RuleCatalog


_ELAPSED = re.compile(
    r"(?:train(?:ing)?)?(?:"
    r"(?:baseline(?:time|timing|duration)?|elapsed|(?:train(?:ing)?|rank|step|stage|phase|wall|iteration)"
    r"(?:clock|wall)?(?:times?|timings?|durations?|elapsed|latency))(?:ns|us|ms|s|sec|seconds)?"
    r"|(?:duration|wall|step|rank|train|stage|phase|iteration)(?:ns|us|ms|sec|seconds))"
)


def _timing_key(key, path):
    if not isinstance(key, str) or (path == "budget" and key == "wall_ns"):
        return False
    name = re.sub("[^a-z0-9]", "", key.lower())
    if name in {"time", "times", "timing", "timings", "latency"}:
        return re.search(r"\.(step|stage|phase|train|rank|wall)s?(\[|$)", path, re.I)
    return (name in {"acceptance", "coverage", "curves", "duration"} or _ELAPSED.fullmatch(name)
            or key.lower().endswith(("_ms", "_us", "_seconds")))


def reject_timings(value, path="input"):
    """Only microbenchmark observations belong to a prediction request."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            location = f"{path}.{key}"
            if _timing_key(key, path):
                raise InputError("training_time", location)
            reject_timings(child, location)
    elif isinstance(value, str) and _timing_key(value, path) and re.search(
            r"\.(columns?|headers?|metrics?|field|name|key)(\[|$)", path, re.I):
        raise InputError("training_time", path)
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            reject_timings(child, f"{path}[{i}]")


def _operation_manifest(registry):
    return freeze({key: (snapshot_module(type(op)), type(op).__qualname__, op.capabilities)
                   for key, op in registry.definitions.items()})


def compatible_catalog(catalog, registry, calls=()):
    """Resolve aliases before both region binding and native partitioning."""
    families = {key: op.capabilities if op.rule_family else id(op)
                for key, op in registry.definitions.items()}

    def inherited(index):
        shared = {}
        for key in families.keys() & index.keys():
            shared.setdefault(families[key], set()).add(index[key])
        result = dict(index)
        for key, family in families.items():
            if key in index or family not in shared:
                continue
            choices = shared[family]
            if len(choices) == 1:
                result[key], = choices
            elif any(node.key == key for node in calls):
                raise InputError("conflict", "catalog.alias", key)
        return result

    return replace(catalog, layout_index=inherited(catalog.layout_index),
                   kernel_index=inherited(catalog.kernel_index))


# Native mesh, layout, recovery, communication and replay controls. Counted
# workloads have their own schema and bind the normalized placement to the graph.
_NATIVE_TRAINING = frozenset("""
    P D C T F U E J b M N R K G SP layers virtual cuts domains TP_domains U_domains
    mapping shard_order expert_order expert_map experts tables heads kv_heads output_groups
    vocab intermediate tails cp cp_factors kv_mode kv_inverse kv_source positions pattern shift
    waves peaks visible work_terms route_key random_key residents layouts implementations locked
    policies policy algorithms gradients requests patterns formats line expert_rows wait_for
    schedule pipeline submit_after sequence attempt pools inflight terminals
""".split())


def split_model(task):
    """Move legacy precision directives to the binding side of the API."""
    model = task.pop("model")
    if not isinstance(model, Mapping):
        return model
    spec = dict(model)
    if "precision_policy" in spec:
        task["precision_policy"] = spec.pop("precision_policy")
    if spec.get("kind") == "projection":
        layers = [dict(layer) for layer in spec.get("layers", ())]
        for i, layer in enumerate(layers):
            if "precision" in layer:
                task.setdefault("precision_overrides", {})[f"projection.{i}.Linear"] = layer.pop("precision")
        spec["layers"] = layers
    return spec


@dataclass(frozen=True)
class PreparedTask(Record):
    snapshot: Snapshot
    graph: TrainingGraph
    machine: MachineSpec
    catalog: RuleCatalog
    performance: PerformanceModel
    operations: Mapping
    gaps: tuple
    schema: str = "D03.v1"

    status = property(readiness)
    workload = property(attrgetter("snapshot.workload"))
    task = property(attrgetter("snapshot.task"))
    keys = property(attrgetter("snapshot.keys"))
    work = property(attrgetter("graph.work"))

    def device_count(self, training=None):
        """Only a placed graph can represent several physical ranks per simulated rank."""
        devices = len(self.machine.devices)
        placement = self.task.get("placement")
        meta = self.graph.metadata
        if "placement" not in meta:
            if "placement" in self.task:
                raise InputError("placement", "task.placement", placement, "placed graph")
            extra = set(training or ()) - _NATIVE_TRAINING
            if extra:
                raise InputError("unknown", "training", sorted(extra))
            if training and training.get("cp", "ring") not in ("ring", "ulysses", "gather", "hierarchical"):
                raise InputError("degree", "training.cp", training["cp"], "use C for mesh width")
            return devices
        if not placement or training is not None and digest(training) != digest(placement):
            raise InputError("conflict", "training", training, placement)
        pp, world = placement.get("pp"), placement.get("world_size")
        replicas = meta.get("replicas", 1)
        expanded = placement.get("expand_replicas", False)
        if (any(type(i) is not int or i < 1 for i in (pp, world, replicas)) or
                type(expanded) is not bool or world != pp * replicas or
                devices != (world if expanded else pp)):
            raise InputError("placement", "world_size", world, (pp, replicas, devices, expanded))
        return world

    @property
    def fingerprint(self):
        return digest((self.schema, self.snapshot, self.graph.fingerprint, self.machine,
                       self.catalog, self.performance, self.operations, self.gaps))

    @property
    def reference_peaks(self):
        reference = self.snapshot.conditions.get("reference_precision")
        return freeze({uid: d.get("peaks", {}).get(reference) for uid, d in self.machine.devices.items()})

    def require_registry(self, registry):
        if self.operations != _operation_manifest(registry):
            return Failure("REJECTED", "version", "operations", work=self.graph.work)
        return registry


@dataclass(frozen=True)
class CostModel:
    registry: OpRegistry = field(default_factory=default_registry)

    @staticmethod
    def _checked(location, operation, *inputs):
        try:
            reject_timings(inputs)
            return operation(*inputs)
        except InputError as error:
            return error.failure
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
            return Failure("INVALID_INPUT", "schema", location, actual=str(error))

    def extract(self, model, *, loss="cross_entropy", tensors=()):
        return self._checked("model", ModelAnalyzer(self.registry).extract, model, loss, tensors)

    def prepare(self, task, hardware, catalogs):
        """Input errors terminate the request. Gaps retain graph, bounds and locations."""
        return self._checked("prepare", self._prepare, task, hardware, catalogs)

    def _prepare(self, task, hardware, catalogs):
        task = dict(task)
        model = split_model(task)
        bundle = model if isinstance(model, ModelBundle) else self.extract(
            model, loss=task.get("loss", "cross_entropy"), tensors=task.pop("tensors", ()))
        if isinstance(bundle, Failure):
            return bundle
        task["model"] = bundle.structure["model"]
        if freeze(task.setdefault("loss", bundle.structure["loss"])) != bundle.structure["loss"]:
            raise InputError("loss", "task.loss")

        load = task.pop("load")
        conditions = dict(task.pop("conditions", {}))
        constraints = task.pop("constraints", {})
        source = task.pop("source", "synthetic")
        workload = WorkloadBuilder.freeze(load, bundle.graph.routers)
        if isinstance(workload.sequences[0].updates[0], CountedUpdate):
            placement = task["placement"]
            data = {k: v for k, v in placement.items() if k not in ("dp", "wave_count", "gpus_per_node")}
            if "packed" in data:
                data["packed"] = {k: list(v) if isinstance(v, tuple) else v for k, v in data["packed"].items()}
            validated, packing = _training(data)
            validated["gpus_per_node"] = task.get("hardware", {}).get("gpus_per_node", 8)
            if digest((validated, packing)) != digest((placement, workload.sparse["packing"])):
                raise InputError("conflict", "task.placement")
        machine = HardwareModel.build(hardware)
        rules = RuleCatalog.build(catalogs.get("rules", catalogs))
        rules = compatible_catalog(rules, self.registry, bundle.graph.calls)
        performance = PerformanceModel.build(catalogs.get("performance", {"version": "empty"}))
        operations = _operation_manifest(self.registry)
        existing = conditions.get("calibration")
        if existing is not None and existing != performance.version:
            raise InputError("version", "conditions.calibration", existing, performance.version)
        conditions["calibration"] = performance.version
        conditions["service_digest"] = performance.fingerprint
        sources = (source, workload.source, performance.source, rules.source,
                   *(v.get("source", "synthetic") for v in machine.meta.values()))
        if "synthetic" in sources:
            source = "synthetic"

        hardware_key = {"devices": tuple(machine.devices), "machine": machine.version}
        implementation = {"version": rules.version, "rules": rules.fingerprint,
                          "operations": digest(operations)}
        snapshot = Snapshot(task, workload, hardware_key, implementation, conditions, source, constraints)
        graph = ModelAnalyzer(self.registry).bind(bundle, snapshot.task, workload)
        if any("region" in rule for rule in rules.rules.values()):
            from ..planning.templates import bind_regions
            graph = bind_regions(graph, task, rules)
        implementation.update(graph=graph.fingerprint, bundle=bundle.fingerprint)
        snapshot = replace(snapshot, implementation=implementation)
        gaps = (*graph.gaps, *machine.gaps)
        return PreparedTask(snapshot, graph, machine, rules, performance, operations, gaps)
