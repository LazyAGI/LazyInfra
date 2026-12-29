"""Simulation entry points and process budgets for the native executor."""
from collections.abc import Mapping
from dataclasses import replace
import os
import resource
import sys
from time import monotonic, perf_counter_ns

from ..common.contracts import Failure, count, freeze
from ..common.deadline import HARD_SECONDS, bounded
from ..model.workload import Sequence
from ..planning.columns import COMPACT_BYTES
# Register snapshot record types even when replaying before the first run.
from . import arbiter as arbiter, event_kernel as event_kernel, memory as memory, runtime_binding as runtime_binding
from .run_record import Limits, ReplaySequence


class Simulator:
    """The factory is reusable. No queue, address or mutable cursor crosses runs."""
    def __init__(self, machine=None, performance=None, *, pools=None, slots=None,
                 capacity=None, loads=None, initial_cache=None, catalog=None, domains=None, compact=False,
                 reserve_bytes=0):
        self.reserve_bytes = count(reserve_bytes)
        if type(compact) is not bool:
            raise TypeError("compact must be boolean")
        self.compact = compact
        self.machine = machine
        self.performance = performance
        settings = dict(pools=pools, slots=slots, capacity=capacity, loads=loads,
                        initial_cache=initial_cache, catalog=catalog, domains=domains)
        for name, table in settings.items():
            if name in ("loads", "initial_cache", "domains") and table is not None and not isinstance(table, Mapping):
                raise TypeError(f"{name} must be a mapping")
            setattr(self, name, freeze(table or {}))

    def run(self, plan, sequence=None, *, stop_at=None, recording=None):
        return self.run_many(plan, (sequence,), stop_at=stop_at, recording=recording)[0]

    @bounded
    def run_many(self, plan, sequences, *, stop_at=None, recording=None):
        started = perf_counter_ns()
        from .native_run import simulate
        return simulate(self, plan, list(sequences), stop_at, started, recording=recording)

    @staticmethod
    def _sequence(sequence):
        if sequence is None:
            sequence = ReplaySequence()
        elif isinstance(sequence, Sequence):
            sequence = ReplaySequence(tuple(dict(overflow=u.overflow, routes=u.routes,
                                                 tokens=u.tokens) for u in sequence.updates),
                                      weight=sequence.weight, pressure=sequence.pressure,
                                      prefix=sequence.prefix)
        elif isinstance(sequence, Mapping):
            sequence = ReplaySequence(**sequence)
        elif not isinstance(sequence, ReplaySequence):
            raise TypeError("invalid replay sequence")
        if isinstance(sequence.limits, Mapping):
            sequence = replace(sequence, limits=Limits(**sequence.limits))
        return sequence


def _peak_rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _current_rss():
    """Only needed when an earlier process peak already exceeds the limit."""
    if sys.platform == "linux":
        with open("/proc/self/statm", "rb") as source:
            return int(source.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    if sys.platform == "darwin":
        import ctypes
        # sys/proc_info.h: PROC_PIDTASKINFO (4), struct proc_taskinfo starts
        # with virtual and resident byte counts, followed by 80 bytes of stats.
        info = (ctypes.c_uint64 * 12)()
        size = ctypes.sizeof(info)
        read = ctypes.CDLL(None).proc_pidinfo(os.getpid(), 4, ctypes.c_uint64(0), info, size)
        if read == size:
            return info[1]
    return None


class RunBudget:
    """Pause one sequence while other members of the batch are running."""
    wall_seconds = HARD_SECONDS
    rss_bytes = COMPACT_BYTES

    def __init__(self):
        self.started_at = monotonic()
        self.initial_rss_peak = _peak_rss()

    def failure(self):
        rss = _peak_rss()
        if rss > self.rss_bytes and rss == self.initial_rss_peak:
            # A historical high-water mark never decays. Enforce absolute
            # residency instead, retaining the stricter peak on read failure.
            try:
                current = _current_rss()
            except (OSError, ImportError, AttributeError, IndexError, ValueError):
                current = None
            if current and current > 0:
                rss = current
        if rss > self.rss_bytes or self.active_seconds() > self.wall_seconds:
            return Failure("PENDING", "simulation_budget", "run", required=(self.wall_seconds, self.rss_bytes))

    def prepared(self, batched):
        self.batched = batched
        self.expired = self.failure() is not None
        self.elapsed = self.active_seconds()
        return self

    def active_seconds(self):
        return monotonic() - self.started_at

    def resume(self):
        if self.batched:
            # A higher peak during the gap belongs to another sequence. A
            # retained live allocation still counts on the next RSS check.
            self.initial_rss_peak = _peak_rss()
            self.started_at = monotonic() - self.elapsed
        return self.expired, self.wall_seconds, self.rss_bytes, self.initial_rss_peak, self.elapsed
