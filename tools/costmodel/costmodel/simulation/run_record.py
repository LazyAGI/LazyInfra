"""Run-local event journal, finite replay inputs and detached snapshots."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from functools import cached_property
from dataclasses import field, replace
from typing import Optional

from ..common.contracts import Failure, FrozenRecord, SignalId, record_digest, uint64


def signal_owner(signal, default=None):
    """Recover the producing execution of either a typed output or a completion token."""
    if isinstance(signal, SignalId):
        return signal.execution
    if isinstance(signal, tuple) and len(signal) >= 2 and signal[0] == "finished":
        return signal[1]
    return default


def activity_tags(template, part):
    if part in ("save", "restore", "wait", "record", "launch", "tail"):
        return (part,)
    tags = template.attrs.get("activity", template.attrs.get("runtime", {}).get("activity"))
    if tags:
        return (tags,) if isinstance(tags, str) else tuple(tags)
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
                fused = not comm.isdisjoint(compute)
                if not fused or len(comm) > 1 or len(compute) > 1:
                    self.crossed += elapsed
                if fused:
                    self.fused += elapsed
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

    def check(self):
        if (not isinstance(self.limits, Limits) or type(self.drain) is not bool or type(self.pressure) is not bool
                or not isinstance(self.updates, tuple) or not uint64(self.cycles * len(self.updates))
                or not uint64(self.index) or self.prefix >= len(self.updates) or self.prefix and not self.pressure):
            return Failure("INVALID_INPUT", "sequence", str(self.index), actual=self.prefix,
                           required="finite replay with valid limits, flags and pressure prefix")
        for i, update in enumerate(self.updates):
            if (not isinstance(update, Mapping) or type(update.get("overflow", False)) is not bool
                    or any(k in update and not isinstance(update[k], Mapping) for k in ("bindings", "timers"))):
                return Failure("INVALID_INPUT", "sequence", f"{self.index}.updates[{i}]",
                               required="mapping with boolean overflow and named bindings and timers")
        return None


def template_bytes(plan, sequence):
    """D08 host_bytes charges the logical template, regardless of physical paging."""
    from ..planning.archive import BLOCK, _wire

    request = plan, replace(sequence, limits=Limits())
    return sum(map(len, _wire(request, BLOCK)))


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
        if hasattr(self.changes, "select"):
            return self.changes.select(kind, instance)
        rows = self.changes if instance is None else self.inspect(instance)
        return tuple(row for row in rows if row.kind == kind)


class StopRun(Exception):
    def __init__(self, failure):
        super().__init__(failure.reason)
        self.failure = failure
