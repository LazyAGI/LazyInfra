"""Task-level entry point. The frozen result is reusable across candidates."""
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from operator import attrgetter
import re

from ..common.contracts import (Failure, Incompatible, InputError, FrozenRecord, Snapshot, digest, freeze,
                                readiness, require, snapshot_module, validate)
from ..hardware.hardware import HardwareModel, MachineSpec
from ..hardware.performance import PerformanceModel
from ..model.graph import Graph, TrainingGraph
from ..model.model import (ModelAnalyzer, contribution_plan, missing_buffer_evidence,
                           port_layouts, row_sources, symbolic_rows, tile_axes, validate_storage)
from ..model.operators import IR_OPERATORS, OpRegistry, default_registry
from ..model.workload import CountedUpdate, WorkloadBuilder, _training
from .catalog import RuleCatalog


_ELAPSED = re.compile(
    r"(?:train(?:ing)?)?(?:"
    r"(?:baseline(?:time|timing|duration)?|elapsed|(?:train(?:ing)?|rank|step|stage|phase|wall|iteration)"
    r"(?:clock|wall)?(?:times?|timings?|durations?|elapsed|latency))(?:ns|us|ms|s|sec|seconds)?"
    r"|(?:duration|wall|step|rank|train|stage|phase|iteration)(?:ns|us|ms|sec|seconds))"
)


def _timing_key(key, path):
    if not isinstance(key, str) or key == "wall_ns" and re.fullmatch(r"(?:input(?:\[\d+\])?\.)?budget", path):
        return False
    name = re.sub("[^a-z0-9]", "", key.lower())
    if re.fullmatch(r"(?:times?|timings?|latency)(?:ns|us|ms|s|sec|seconds)?", name):
        if re.search(r"\.(step|stage|phase|train(?:ing)?|iteration|rank|wall)s?(\[|$)", path, re.I):
            return True
    return (name in {"acceptance", "coverage", "curves", "duration"} or _ELAPSED.fullmatch(name)
            or key.lower().endswith(("_ms", "_us", "_seconds")))


def reject_timings(value, path="input"):
    """Only microbenchmark observations belong to a prediction request."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            location = f"{path}.{key}"
            validate(not _timing_key(key, path), "training_time", location)
            reject_timings(child, location)
    elif isinstance(value, str) and _timing_key(value, path) and re.search(
            r"\.(columns?|headers?|metrics?|field|name|key)(\[|$)", path, re.I):
        raise InputError("training_time", path)
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            reject_timings(child, f"{path}[{i}]")


def _operation_manifest(registry, required):
    # Preserve the original registry signature for saved tasks. Always pin custom definitions.
    return freeze({key: (snapshot_module(type(op)), type(op).__qualname__, op.capabilities)
                   for key, op in registry.definitions.items()
                   if key in required or type(op) is not IR_OPERATORS.get(key)})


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
            if key in index:
                continue
            choices = shared.get(family, ())
            if len(choices) == 1:
                result[key], = choices
            elif choices and any(node.key == key for node in calls):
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
    recording row_block route_blocks implementation_options
""".split())


def split_model(task):
    """Move legacy precision directives to the binding side of the API."""
    model = task.pop("model")
    if not isinstance(model, Mapping):
        return model
    spec = dict(model)
    if "precision_policy" in spec:
        policy = spec.pop("precision_policy")
        validate(digest(task.setdefault("precision_policy", policy)) == digest(policy),
                 "conflict", "task.precision_policy")
    if spec.get("kind") == "projection" and "layers" in spec:
        layers = spec["layers"] = [dict(layer) for layer in spec["layers"]]
        overrides = dict(task.get("precision_overrides", {}))
        for i, layer in enumerate(layers):
            if "precision" in layer:
                key, policy = f"projection.{i}.Linear", layer.pop("precision")
                validate(digest(overrides.setdefault(key, policy)) == digest(policy),
                         "conflict", "task.precision_overrides." + key)
        if overrides:
            task["precision_overrides"] = overrides
    return spec


_PREPARED_SCHEMA = "D03.v2"


def require_bindings(graph):
    """Bound graphs from before D03.v2 lost row provenance during substitution."""
    for attempt in (graph, *graph.attempts.values()):
        meta = attempt.metadata
        try:
            validate_storage(attempt)
        except InputError as error:
            raise Incompatible("version", error.failure.location, required="prepare") from error
        if meta.get("buffers") or meta.get("mutations"):
            if not any(g.reason == "row_state" for g in attempt.gaps):
                require("state_slots" in meta, "version", "graph.state_slots", required="prepare")
            missing = missing_buffer_evidence(attempt)
            require(not missing, "version", missing, required="recapture")
        if "placement" in meta and "waves" not in meta:
            require(not symbolic_rows(attempt), "version", "graph.shape", required="prepare")
            require(digest(meta.get("tile_axes", {})) == digest(tile_axes(attempt)),
                    "version", "graph.tile_axes", required="prepare")
            if attempt.gaps or "tensors" not in meta:
                continue
            expected = {vid: (0, "tokens") for vid, _ in row_sources(attempt)}
            require(digest(meta.get("row_inputs", {})) == digest(expected),
                    "version", "graph.row_inputs", required="prepare")
        if not attempt.gaps and "input_key" in meta and "placement" not in meta:
            require("row_axes" in meta, "version", "graph.row_axes", required="prepare")
            if meta.get("mutations") or meta.get("invocation_ports"):
                require(meta.get("invocation_ports", {}) == contribution_plan(attempt)[3],
                        "version", "graph.invocation_ports", required="prepare")
            if "tensors" in meta:
                require(meta.get("port_layouts", {}) == port_layouts(attempt.calls, meta["row_axes"]),
                        "version", "graph.port_layouts", required="prepare")


class PreparedTask(FrozenRecord):
    snapshot: Snapshot
    graph: Graph
    machine: MachineSpec
    catalog: RuleCatalog
    performance: PerformanceModel
    operations: Mapping
    gaps: tuple
    # Only prepare() attests to the current bindings. Missing fields in old
    # serialized tasks must never acquire a newer schema from class defaults.
    schema: str = "D03.v1"
    logical_graph: TrainingGraph = None

    status = property(readiness)
    workload = property(attrgetter("snapshot.workload"))
    task = property(attrgetter("snapshot.task"))
    keys = property(attrgetter("snapshot.keys"))
    work = property(attrgetter("graph.work"))

    def require_current(self):
        require(self.schema == _PREPARED_SCHEMA, "version", "prepared.schema", self.schema, "prepare")
        require_bindings(self.graph)

    def layouts(self, graph, training):
        """Resolve supplied per-instance layouts before rule propagation."""
        self.require_current()
        meta = graph.metadata
        if "placement" not in meta:
            return training, {}
        expanded = training.get("expand_replicas")
        pp = training["pp"]
        replicas = len(self.machine.devices)//pp
        layers = meta.get("partitions", ())
        config = dict(P=pp,M=training.get("wave_count",1),D=training.get("dp",replicas) if expanded else 1,
                      E=training.get("ep",1) if expanded else 1,C=training.get("cp",1) if expanded else 1,
                      virtual=training.get("vpp",1),hardware=self.task["hardware"],training=training,
                      mapping=training.get("mapping",tuple(range(len(self.machine.devices)))))
        if "row_block" in training and not graph.gaps:
            from ..planning.layout import row_layouts
            config["layouts"] = row_layouts(graph, training["row_block"])
            experts = {l["layer"]:l["route"]["experts"] for l in layers if l["route"]}
            config.update(layers=len(layers) or pp, row_block=training["row_block"], experts=experts)
        return config, meta["placement"]

    def device_count(self, training=None):
        """Only a placed graph can represent several physical ranks per simulated rank."""
        self.require_current()
        devices = len(self.machine.devices)
        placement = self.task.get("placement")
        meta = self.graph.metadata
        if "placement" not in meta:
            validate("placement" not in self.task, "placement", "task.placement", placement, "placed graph")
            extra = set(training or ()) - _NATIVE_TRAINING
            validate(not extra, "unknown", "training", sorted(extra))
            cp = (training or {}).get("cp", "ring")
            validate(cp in ("ring", "ulysses", "gather", "hierarchical"), "degree", "training.cp", cp, "use C for mesh width")
            return devices
        if training is not None:
            from ..planning.schedule import canonical_policy, constrain
            required = (placement or {}).get("schedule",{})
            actual = canonical_policy(training.get("schedule", {}))
            expected = dict(placement, schedule=constrain(required, actual, machine=self.machine))
            validate(digest(dict(training,schedule=actual))==digest(expected),"conflict","training",training,placement)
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
        try:
            self.require_current()
        except Incompatible as error:
            return replace(error.failure, work=self.work)
        if self.operations != _operation_manifest(registry, self.operations):
            return Failure("REJECTED", "version", "operations", work=self.graph.work)
        return registry


@dataclass(frozen=True)
class CostModel:
    registry: OpRegistry = field(default_factory=default_registry)

    def _registry(self, prepared, *dependencies):
        failure = next((item for item in (prepared, *dependencies) if isinstance(item, Failure)), None)
        return failure or prepared.require_registry(self.registry)

    @staticmethod
    def _checked(location, operation, *inputs, reason="schema", work=None):
        try:
            reject_timings(inputs)
            return operation(*inputs)
        except InputError as error:
            return error.failure if work is None else replace(error.failure, work=work)
        except (LookupError, TypeError, ValueError, AttributeError, StopIteration) as error:
            return Failure("INVALID_INPUT", reason, location, actual=str(error), work=work)

    def extract(self, model, *, loss="cross_entropy", tensors=()):
        return self._checked("model", ModelAnalyzer(self.registry).extract, model, loss, tensors)

    def load(self, model, *, loss=None, tensors=()):
        return self._checked("model", ModelAnalyzer(self.registry).load, model, loss, tensors)

    def trace(self, model, *, loss=None, tensors=()):
        return self._checked("trace", ModelAnalyzer(self.registry).trace, model, loss, tensors)

    def prepare(self, task, hardware, catalogs):
        """Input errors terminate the request. Gaps retain graph, bounds and locations."""
        return self._checked("prepare", self._prepare, task, hardware, catalogs)

    def _prepare(self, task, hardware, catalogs):
        task = dict(task)
        model = split_model(task)
        bundle = self.load(model, loss=task.get("loss"), tensors=task.pop("tensors", ()))
        if isinstance(bundle, Failure):
            return bundle
        logical_graph = bundle.graph.logical_graph
        task["model"] = bundle.structure["model"]
        loss = bundle.structure["loss"]
        validate(digest(task.setdefault("loss", loss)) == digest(loss), "loss", "task.loss")

        load = task.pop("load")
        conditions = dict(task.pop("conditions", {}))
        constraints = task.pop("constraints", {})
        source = task.pop("source", "synthetic")
        workload = WorkloadBuilder.freeze(load, bundle.graph.routers)
        if isinstance(workload.sequences[0].updates[0], CountedUpdate):
            from ..planning.schedule import canonical_policy
            placement = task["placement"]
            data = {k: v for k, v in placement.items() if k not in ("dp", "wave_count", "gpus_per_node")}
            if "packed" in data:
                data["packed"] = {k: list(v) if isinstance(v, tuple) else v for k, v in data["packed"].items()}
            validated, packing = _training(data, task.get("hardware", {}))
            validate(digest((validated,packing))==digest((placement,workload.sparse["packing"])),
                     "conflict","task.placement")
            if "schedule" in placement:
                task["placement"] = dict(placement, schedule=canonical_policy(placement["schedule"]))
        machine = HardwareModel.build(hardware)
        rules = RuleCatalog.build(catalogs.get("rules", catalogs))
        rules = compatible_catalog(rules, self.registry, bundle.graph.calls)
        performance = PerformanceModel.build(catalogs.get("performance", {"version": "empty"}))
        operations = _operation_manifest(self.registry, bundle.manifest["operations"])
        existing = conditions.get("calibration")
        validate(existing in (None,performance.version), "version", "conditions.calibration", existing, performance.version)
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
        from ..planning.bindings import bind_execution
        graph = bind_execution(ModelAnalyzer(self.registry), bundle, snapshot.task, workload)
        if any("region" in rule for rule in rules.rules.values()):
            from ..model.placement import bind_regions
            graph = bind_regions(graph, task, rules)
        implementation.update(graph=graph.fingerprint, bundle=bundle.fingerprint)
        if prior := bundle.prior_parameters():
            implementation["prior_parameters"] = prior
        snapshot = replace(snapshot, implementation=implementation)
        gaps = (*graph.gaps, *machine.gaps)
        return PreparedTask(snapshot, graph, machine, rules, performance, operations, gaps, schema=_PREPARED_SCHEMA,
                            logical_graph=logical_graph)
