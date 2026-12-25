"""Run-local ns clock, exact stage progress and one-shot signal fan-out."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from heapq import heappop, heappush
from math import ceil
from operator import attrgetter

from ..common.contracts import Due, Record, count, freeze, sort_key
from ..common.units import ratio


@dataclass(frozen=True)
class EventBatch(Record):
    time_ns: int
    notices: tuple


class EventQueue:
    """One revision per (execution, stage), including timers. The heap can contain stale entries."""

    def __init__(self, on_stale=None):
        self.time_ns = 0
        self._heap = []
        self._revisions = {}
        self._pending = {}
        self.on_stale = on_stale

    def schedule(self, execution, time_ns, stage=0):
        if count(time_ns, "time_ns") < self.time_ns:
            raise ValueError("notification in the past")
        key = execution, stage
        revision = self._revisions.get(key, 0) + 1
        due = Due(execution, revision, time_ns, stage)
        self._revisions[key] = revision
        self._pending[key] = due
        heappush(self._heap, (time_ns, sort_key(key), revision, due))
        return due

    def cancel(self, execution, stage=0):
        return self._pending.pop((execution, stage), None)

    def pending(self, execution, stage=0):
        return self._pending.get((execution, stage))

    def nextBatch(self):
        notices = []
        while self._heap and (not notices or self._heap[0][0] == self.time_ns):
            time_ns, _, _, due = heappop(self._heap)
            key = due.execution, due.stage
            if self._pending.get(key) != due:
                if self.on_stale:
                    self.on_stale(due)
                continue
            self.time_ns = time_ns
            del self._pending[key]
            notices.append(due)
        return EventBatch(self.time_ns, notices) if notices else None


@dataclass(frozen=True)
class Wakeups(Record):
    published: tuple
    ports: tuple


class DependencyTracker:
    """Bindings are port specific. A signal may retire multiple allocation uses."""

    def __init__(self):
        self.published = set()
        self.waiting = defaultdict(dict)
        self._subscribers = defaultdict(list)
        self._callbacks = defaultdict(list)

    def register(self, key, dependencies):
        """Register every input port at once. Return True if already ready."""
        if key in self.waiting:
            raise ValueError("already registered")
        for port, signal in dependencies.items():
            if signal not in self.published:
                self.waiting[key][port] = signal
                self._subscribers[signal].append((key, port))
        return key not in self.waiting

    def on_signal(self, signal, callback):
        if signal in self.published:
            callback(signal)
        else:
            self._callbacks[signal].append(callback)

    def publish(self, signals):
        fresh = sorted(set(signals).difference(self.published), key=sort_key)
        self.published.update(fresh)
        for signal in fresh:
            for callback in self._callbacks.pop(signal, ()):
                callback(signal)
        ports = []
        for signal in fresh:
            for key, port in sorted(self._subscribers.pop(signal, ()), key=sort_key):
                del self.waiting[key][port]
                ports.append((key, port, signal))
                if not self.waiting[key]:
                    del self.waiting[key]
        return Wakeups(fresh, ports)


@dataclass
class Stage:
    """One launch with one progress ratio. Synthetic rates or a calibrated profile."""
    duration: object
    demands: dict = field(default_factory=dict)
    weight: object = 1
    cap: object = 1
    shared_cap: object = 1
    domain: object = None
    profile: object = None
    priority: int = 0
    channels: int = 1
    boundaries: tuple = ()
    grid: bool = False
    signals: tuple = ()
    owner: object = None
    continuing: bool = False
    remaining: Fraction = field(init=False)
    speed: Fraction = field(default=Fraction(0), init=False)
    rates: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        if self.profile is not None:
            if self.profile.failure or self.profile.body != self.duration:
                raise ValueError("launch requires an applicable service body")
            self.demands = self.profile.rates or {}
            self.weight, self.cap = self.profile.weight, self.profile.cap
        self.duration = self.remaining = ratio(self.duration)
        self.weight, self.cap, self.shared_cap = map(ratio, (self.weight, self.cap, self.shared_cap))
        self.demands = freeze({k: ratio(v) for k, v in self.demands.items()})
        if self.duration < 0 or any(v < 0 for v in self.demands.values()):
            raise ValueError("negative duration or demand")
        if not self.duration and any(self.demands.values()):
            raise ValueError("zero-time event consumes continuous resources")
        if self.weight <= 0 or not 0 <= self.cap <= 1 or not 0 <= self.shared_cap <= 1:
            raise ValueError("invalid weight or cap")

    @property
    def remaining_work(self):
        return {name: self.remaining * rate for name, rate in self.demands.items()}

    @property
    def can_pause(self):
        return bool(self.remaining and not self.grid and self.duration - self.remaining in self.boundaries)


@dataclass(frozen=True)
class IntervalProgress(Record):
    key: object
    start_ns: int
    end_ns: int
    speed: object
    rates: object
    consumed: object
    remaining_ns: object
    remaining_work: object


@dataclass(frozen=True)
class Completions(Record):
    finished: tuple
    intervals: tuple


class ProgressEngine:
    def __init__(self):
        self.time_ns = 0
        self.flush = None
        self.isolated = set()
        self.deferred = {}

    def _interval(self, key, stage, t, start, before):
        start, before = self.deferred.pop(key, (start, before))
        progress = before - stage.remaining
        work = {r: progress * rate for r, rate in stage.rates.items()}
        actual = {r: stage.speed * rate for r, rate in stage.rates.items()}
        return IntervalProgress(key, start, t, stage.speed, actual, work, stage.remaining, stage.remaining_work)

    def _isolation(self, active, rates):
        # End a coalesced interval before any peer joins, including a peer that
        # does not slow this stage. The clock still advances at every boundary.
        counts = Counter(r for row in rates.demands.values() for r, v in row.items() if v)
        self.isolated = {k for k, row in rates.demands.items() if all(counts[r] == 1 for r in row)}
        for k in tuple(self.deferred):
            stage = active[k]
            if k not in self.isolated or stage.speed != rates.speeds[k] or stage.rates != rates.demands[k]:
                self.flush(self._interval(k, stage, self.time_ns, *self.deferred[k]))

    def advance(self, t, active):
        if count(t, "time_ns") < self.time_ns:
            raise ValueError("clock reversal")
        elapsed = t - self.time_ns
        finished = []
        intervals = []
        for key in sorted(active, key=sort_key):
            stage = active[key]
            before = stage.remaining
            progress = min(before, elapsed * stage.speed)
            stage.remaining -= progress
            if not stage.remaining:
                finished.append(key)
            if elapsed:
                if stage.remaining and key in self.isolated:
                    self.deferred.setdefault(key, (self.time_ns, before))
                else:
                    intervals.append(self._interval(key, stage, t, self.time_ns, before))
        self.time_ns = t
        return Completions(finished, intervals)

    def estimate(self, active, rates, queue):
        """Called once after same-time settling. Preserve unaffected due revisions."""
        changed = []
        if self.flush:
            self._isolation(active, rates)
        for key in sorted(active, key=sort_key):
            stage = active[key]
            speed, demands = rates.speeds[key], rates.demands[key]
            if stage.speed == speed and stage.rates == demands and queue.pending(key):
                continue
            stage.speed, stage.rates = speed, demands
            if not speed:
                queue.cancel(key)
                continue
            eta = self.time_ns + ceil(stage.remaining / speed)
            changed.append(queue.schedule(key, eta))
        return tuple(changed)


class EventKernel:
    """One clock shared across ranks. The caller supplies readiness and terminal policy."""

    def __init__(self, arbiter, on_stale=None):
        self.arbiter = arbiter
        self.queue = EventQueue(on_stale)
        self.progress = ProgressEngine()
        self.tracker = DependencyTracker()
        self.active = {}
        self.paused = {}
        self.switching = {}

    now = property(attrgetter("progress.time_ns"))

    def start(self, key, stage):
        if key not in self.arbiter.held or key in self.active or key in self.paused:
            raise ValueError("missing or duplicate admission")
        self.active[key] = stage

    def pause(self, key, save_ns, restore_ns, saved=()):
        """At a declared boundary, charge the switch before yielding the execution lease."""
        stage = self.active[key]
        grids = self.arbiter.held[key][0].launches
        if not stage.can_pause or key in self.switching or any(g.grid_peak is not None for g in grids):
            return False
        count(save_ns)
        count(restore_ns)
        self.queue.cancel(key)
        self.paused[key] = (stage, restore_ns)
        self.switching[key] = "save"
        self.active[key] = Stage(save_ns, signals=saved)
        return True

    def restore(self, key):
        """Reacquire the yielded slots first. The original memory remains allocated."""
        if key not in self.paused or key not in self.arbiter.held or key in self.active:
            raise ValueError("invalid restore")
        self.switching[key] = "restore"
        self.active[key] = Stage(self.paused[key][1])

    def complete(self, finished, timers=()):
        signals = list(timers)
        for key in finished:
            stage = self.active.pop(key)
            signals.extend(stage.signals)
            if self.switching.pop(key, None) == "restore":
                self.active[key] = self.paused.pop(key)[0]
            elif not stage.continuing:
                self.arbiter.release(key)
        return self.tracker.publish(signals)

    def advance(self):
        """Settle [now, batch.time_ns), then release and publish the entire batch."""
        batch = self.queue.nextBatch()
        if batch is None:
            return None
        completed = self.progress.advance(batch.time_ns, self.active)
        timers = [d.execution for d in batch.notices if d.execution not in self.active or d.stage]
        wakeups = self.complete(completed.finished, timers)
        return batch, completed, wakeups

    def reestimate(self):
        if any(not s.remaining for s in self.active.values()):
            raise ValueError("settle zero-time stages first")
        rates = self.arbiter.rebalance(self.active)
        if rates.failure:
            return rates.failure
        return self.progress.estimate(self.active, rates, self.queue)
