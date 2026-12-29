"""Lower one repeat of a regular data-parallel mesh, with full-team traffic."""
import gc
from math import gcd
import threading

from ..common.contracts import Failure
from .executable import PlanCompiler
from .schedule import SchedulePlanner


class RepeatCompiler(PlanCompiler):
    def _partition(self, graph, training, supplied):
        width = training["C"]
        self.layout.devices = tuple(self.prepared.machine.devices)[:width]
        config = dict(training, D=1, E=gcd(training["E"], width), mapping=tuple(range(width)))
        return super()._partition(graph, config, supplied)


def compile_repeat(prepared, training, registry=None):
    # Most objects produced while lowering one replica survive until bind.
    # Scanning the growing DAG after a few hundred new objects repeatedly
    # traverses the same live edges. Batch collections by a logical pass.
    baseline = gc.get_threshold()
    batch = min(65536, len(prepared.graph.calls) * training.get("cp", 1))
    if (not gc.isenabled() or not baseline[0] or batch <= baseline[0]
            or threading.active_count() != 1 or threading.current_thread() is not threading.main_thread()):
        return _compile(prepared, training, registry)
    try:
        gc.set_threshold(batch, *baseline[1:])
        return _compile(prepared, training, registry)
    finally:
        gc.set_threshold(*baseline)


def _compile(prepared, training, registry):
    compiler = RepeatCompiler(prepared, registry=registry)
    base = compiler.lower(prepared.graph, training)
    if isinstance(base, Failure):
        return base
    planner = SchedulePlanner(prepared.machine, reserve=prepared.snapshot.constraints["reserve_bytes"],
                              performance=prepared.performance)
    schedule = planner.initial(base)
    if isinstance(schedule, Failure):
        return schedule
    return compiler.bind(base, schedule)
