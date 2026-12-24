"""Run-local event journal, finite replay inputs and detached snapshots."""
from dataclasses import dataclass, field

from ..common.contracts import Failure, Record, count, digest


@dataclass(frozen=True)
class Limits(Record):
    events: object = None
    resident: object = None
    host_bytes: object = None
    time: object = None

    def __post_init__(self):
        for name, limit in vars(self).items():
            if limit is not None:
                count(limit, name)


@dataclass(frozen=True)
class ReplaySequence(Record):
    """One period of per-attempt bindings and an explicit repetition count."""
    updates: tuple = field(default_factory=lambda: ({},))
    cycles: int = 1
    index: int = 0
    weight: int = 1
    pressure: bool = False
    prefix: int = 0
    limits: Limits = field(default_factory=Limits)
    cancel_ns: object = None
    drain: bool = True

    def __post_init__(self):
        super().__post_init__()
        if not self.updates or not self.cycles or not self.weight:
            raise ValueError("empty sequence")
        if self.cancel_ns is not None:
            count(self.cancel_ns, "cancel_ns")


@dataclass(frozen=True)
class Change(Record):
    time_ns: int
    ordinal: int
    kind: str
    instance: object
    detail: object


@dataclass(frozen=True)
class Boundary(Record):
    time_ns: int
    cycle: int
    attempt: int
    terminals: object
    state: object


@dataclass(frozen=True)
class RunRecord(Record):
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

    @property
    def fingerprint(self):
        return digest(self)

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
        change = Change(time_ns, len(self.changes), kind, instance, detail)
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
        # Traverse iteratively so a long blocked stream cannot overflow Python's stack.
        closed = set()
        cycle = ()
        for start in graph:
            if start in closed:
                continue
            path = []
            stack = [(start, False)]
            current = {}
            while stack:
                key, leave = stack.pop()
                if leave:
                    closed.add(key)
                    current.pop(key)
                    path.pop()
                elif key in current:
                    cycle = cycle or (*path[current[key]:], key)
                elif key not in closed:
                    if not graph.get(key):
                        return Failure("PENDING", "unresolved", str(key), actual=graph,
                                       causes=(*path, key))
                    current[key] = len(path)
                    path.append(key)
                    stack.append((key, True))
                    stack.extend((p, False) for p in reversed(graph[key]))
        if cycle:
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
