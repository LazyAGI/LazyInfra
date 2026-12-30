"""Lower one repeat of a regular data-parallel mesh, with full-team traffic."""
import gc
from contextlib import contextmanager
from math import gcd
import threading

from ..common.contracts import Failure
from .executable import PlanCompiler
from .schedule import SchedulePlanner


def _template_width(meta, cp, node):
    """Keep neighbor edges explicit. Collective groups expand at bind time."""
    if cp == 1 or cp == meta["replicas"]:
        return cp
    for variant in (meta, *(graph.metadata for graph in meta.get("variants", ()))):
        for moves in variant["transfers"].values():
            for move in moves:
                if "collective" not in move or move["domain"] == "host":
                    continue
                if move["collective"] == "p2p":
                    return cp
                period = move["group_size"] * move["stride"]
                if node % period and (period % node or node % move["stride"]):
                    return cp
        for _, volumes in variant.get("host_inputs", {}).values():
            for wave in volumes:
                # A completely empty lane has no DMA submission in the plan.
                if any(wave) and not all(any(wave[i::cp]) for i in range(cp)):
                    return cp
    return 1


class RepeatCompiler(PlanCompiler):
    def _partition(self, graph, training, supplied):
        width = _template_width(graph.metadata, training["C"], training["training"]["gpus_per_node"])
        self.layout.devices = tuple(self.prepared.machine.devices)[:width]
        config = dict(training, D=1, C=width, E=gcd(training["E"], width), mapping=tuple(range(width)))
        return super()._partition(graph, config, supplied)


def compile_repeat(prepared, training, registry=None):
    with batch_collections(len(prepared.graph.calls) * training.get("cp", 1)):
        return _compile(prepared, training, registry)


@contextmanager
def batch_collections(entries):
    # Most objects produced while lowering one replica survive until bind.
    # Scanning the growing DAG after a few hundred new objects repeatedly
    # traverses the same live edges. Batch collections by a logical pass.
    baseline = gc.get_threshold()
    batch = min(65536, entries)
    if (not gc.isenabled() or not baseline[0] or batch <= baseline[0]
            or threading.active_count() != 1 or threading.current_thread() is not threading.main_thread()):
        yield
        return
    try:
        gc.set_threshold(batch, *baseline[1:])
        yield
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
