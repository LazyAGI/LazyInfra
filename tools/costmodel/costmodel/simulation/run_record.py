"""Run-local event journal, finite replay inputs and detached snapshots."""
from collections import Counter, defaultdict
from functools import cached_property
from graphlib import CycleError, TopologicalSorter
from dataclasses import field, replace
from typing import Optional

from ..common.contracts import Failure, Fields, FrozenRecord, SignalId, record_digest


def signal_owner(signal, default=None):
    """Recover the producing execution of either a typed output or a completion token."""
    if isinstance(signal, SignalId):
        return signal.execution
    if isinstance(signal, tuple) and signal and signal[0] == "finished":
        return signal[1]
    return default


def activity_tags(template, part):
    if part in ("save", "restore", "wait", "record", "launch", "tail"):
        return (part,)
    tags = template.attrs.get("activity", template.attrs.get("runtime", {}).get("activity"))
    if tags:
        return tuple(tags)
    if template.kind in ("collective", "p2p", "communication", "exchange"):
        return ("comm",)
    if template.kind in ("copy", "H2D", "D2H") or template.attrs.get("protocol") in ("H2D", "D2H"):
        return ("copy",)
    if template.kind == "control":
        return ()
    return ("compute",)


class ActivityMeter:
    """Sweep per-rank activity edges, distinguishing fused work from independent events."""
    def __init__(self):
        self.active = defaultdict(Counter)
        self.partition = Counter()
        self.last = self.crossed = self.fused = 0

    def change(self, now, event, before=(), after=()):
        elapsed = now - self.last
        if elapsed:
            self.last = now
            labels = tuple(sorted(tag for tag, entries in self.active.items() if entries))
            if labels:
                self.partition[labels] += elapsed
            if "comm" in labels and "compute" in labels:
                comm, compute = self.active["comm"].keys(), self.active["compute"].keys()
                self.crossed += elapsed if len(comm | compute) > 1 else 0
                self.fused += elapsed if comm & compute else 0
        for tag in before:
            entries = self.active[tag]
            entries[event] -= 1
            if not entries[event]:
                del entries[event]
        for tag in after:
            self.active[tag][event] += 1


class Limits(FrozenRecord):
    events: Optional[int] = None
    resident: Optional[int] = None
    host_bytes: Optional[int] = None
    time: Optional[int] = None


class ReplaySequence(FrozenRecord):
    """One period of per-attempt bindings and an explicit repetition count."""
    updates: tuple = field(default_factory=lambda: ({},))
    cycles: int = 1
    index: int = 0
    weight: int = 1
    pressure: bool = False
    prefix: int = 0
    limits: Limits = field(default_factory=Limits)
    cancel_ns: Optional[int] = None
    drain: bool = True

    def __post_init__(self):
        super().__post_init__()
        if not self.updates or not self.cycles or not self.weight:
            raise ValueError("empty sequence")


class Change(FrozenRecord):
    time_ns: int
    ordinal: int
    kind: str
    instance: object
    detail: object


class Boundary(FrozenRecord):
    time_ns: int
    cycle: int
    attempt: int
    terminals: object
    state: object


class RunRecord(FrozenRecord):
    plan: str
    sequence: int
    source: str
    changes: tuple
    index: object
    boundaries: tuple
    signals: object
    peaks: object
    stats: object
    time_ns: int
    failure: object = None
    schema: str = "D08.v1"

    @cached_property
    def fingerprint(self):
        from ..common.contracts import AllocationId, ExecutionId, InstructionId, StorageId, journal_digest
        from ..hardware.performance import ServiceProfile
        from .memory import Block, Segment

        shared = AllocationId, ExecutionId, InstructionId, SignalId, StorageId, ServiceProfile, Block, Segment
        events = journal_digest(self.changes, shared)
        signals = journal_digest(tuple(self.signals.items()), shared)
        return record_digest(replace(self, changes=events, signals=signals))

    @property
    def status(self):
        return self.failure.status if self.failure else "COMPLETE"

    @property
    def endpoints(self):
        return tuple(b.time_ns for b in self.boundaries)

    def inspect(self, instance):
        return tuple(self.changes[i] for i in self.index[instance])

    def select(self, kind, instance=None):
        rows = self.changes if instance is None else self.inspect(instance)
        return tuple(row for row in rows if row.kind == kind)


class StopRun(Exception):
    def __init__(self, failure):
        super().__init__(failure.reason)
        self.failure = failure


class TraceRecorder:
    def __init__(self, plan, sequence, source):
        self.plan = plan
        self.sequence = sequence
        self.source = source
        self.changes = []
        self.index = {}
        self.signals = {}
        self.boundaries = []
        self.bytes = 0

    def record(self, time_ns, kind, instance=None, **detail):
        change = Change(time_ns, len(self.changes), kind, instance, Fields(detail))
        self.changes.append(change)
        if instance is not None:
            self.index.setdefault(instance, []).append(change.ordinal)
        if kind == "publish":
            self.signals[detail["signal"]] = time_ns
        return change

    def seal(self, time_ns, peaks, stats, failure=None):
        return RunRecord(self.plan, self.sequence, self.source, self.changes, self.index,
                         self.boundaries, self.signals, peaks, stats, time_ns, failure)


class WaitAnalyzer:
    """An open release path prevents proving a deadlock, even with a local cycle."""
    @staticmethod
    def analyze(edges):
        graph = {k: tuple(dict.fromkeys(v)) for k, v in edges.items()}
        # An actual missing producer has precedence over any disconnected cycle.
        for task, parents in graph.items():
            if not parents:
                return Failure("PENDING", "unresolved", str(task), actual=graph, causes=(task,))
            for parent in parents:
                if not graph.get(parent):
                    return Failure("PENDING", "unresolved", str(parent), actual=graph, causes=(task, parent))
        try:
            TopologicalSorter(graph).prepare()
        except CycleError as exc:
            # graphlib reports producer-to-consumer edges; waits point backwards.
            cycle = tuple(reversed(exc.args[1]))
            return Failure("REJECTED", "deadlock", str(cycle[0]), actual=graph, causes=cycle)
        return Failure("PENDING", "unresolved", "run", actual=graph)

    @staticmethod
    def transition(initial, transitions, key):
        chain = []
        state = initial
        while state in transitions:
            if state in chain:
                raise StopRun(Failure("REJECTED", "control_no_progress", str(key),
                                      actual=state, causes=(*chain, state)))
            chain.append(state)
            state = transitions[state]
        return state
