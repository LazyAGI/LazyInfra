"""Task-level entry point. The frozen result is reusable across candidates."""
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from ..common.contracts import Failure, InputError, Record, Snapshot, digest, freeze, snapshot_module
from ..hardware.hardware import HardwareModel, MachineSpec
from ..hardware.performance import PerformanceModel
from ..model.graph import Module, TrainingGraph
from ..model.model import ModelAnalyzer
from ..model.operators import OpRegistry, default_registry
from ..model.workload import Workload, WorkloadBuilder
from .catalog import RuleCatalog


def _operation_manifest(registry):
    return freeze({key: (snapshot_module(type(op)), type(op).__qualname__)
                   for key, op in registry.definitions.items()})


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

    @property
    def status(self):
        return "PENDING" if self.gaps else "READY"

    @property
    def workload(self):
        return self.snapshot.workload

    @property
    def task(self):
        return self.snapshot.task

    @property
    def keys(self):
        return self.snapshot.keys

    @property
    def work(self):
        return self.graph.work

    @property
    def fingerprint(self):
        return digest(self)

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

    def prepare(self, task, hardware, catalogs):
        """Input errors terminate the request. Gaps retain graph, bounds and locations."""
        try:
            return self._prepare(task, hardware, catalogs)
        except InputError as error:
            return error.failure
        except (KeyError, TypeError, ValueError, IndexError) as error:
            return Failure("INVALID_INPUT", "schema", "prepare", actual=str(error))

    def _prepare(self, task, hardware, catalogs):
        task = dict(task)
        load = task.pop("load")
        conditions = dict(task.pop("conditions", {}))
        constraints = task.pop("constraints", {})
        source = task.pop("source", "synthetic")
        workload = load if isinstance(load, Workload) else WorkloadBuilder.freeze(load)
        machine = HardwareModel.build(hardware)
        rules = RuleCatalog.build(catalogs.get("rules", catalogs))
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

        # Live Modules build the graph once. Bind their frozen semantics to the
        # comparison via the graph digest, never a memory address or mutable object.
        model = task.get("model")
        module = isinstance(model, Module)
        if module:
            task["model"] = {"module": snapshot_module(type(model)), "class": type(model).__qualname__}
        hardware_key = {"devices": tuple(machine.devices), "machine": machine.version}
        implementation = {"version": rules.version, "rules": rules.fingerprint,
                          "operations": digest(operations)}
        snapshot = Snapshot(task, workload, hardware_key, implementation, conditions, source, constraints)
        analysis = dict(snapshot.task)
        if module:
            analysis["model"] = model
        graph = ModelAnalyzer(self.registry).analyze(analysis, workload)
        graph_key = digest(graph)
        if module:
            snapshot = replace(snapshot, task=dict(snapshot.task, model=dict(task["model"], graph=graph_key)))
        snapshot = replace(snapshot, implementation=dict(implementation, graph=graph_key))
        gaps = (*graph.gaps, *machine.gaps)
        return PreparedTask(snapshot, graph, machine, rules, performance, operations, gaps)
