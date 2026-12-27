"""Run-local ns clock, exact stage progress and one-shot signal fan-out."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from heapq import heappop, heappush
from math import ceil
from operator import attrgetter

from ..common.contracts import Due, FrozenRecord, count, freeze, sort_key
from ..common.units import ratio


@dataclass(frozen=True)
class EventBatch:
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
        order = ((1,execution),(1,stage)) if isinstance(execution,int) else tuple(map(sort_key,key))
        heappush(self._heap, (time_ns, order, revision, due))
        return due

    def cancel(self, execution, stage=0):
        return self._pending.pop((execution, stage), None)

    def pending(self, execution, stage=0):
        return self._pending.get((execution, stage))

    def next_time(self):
        while self._heap:
            time, _, _, due = self._heap[0]
            if self._pending.get((due.execution,due.stage)) is due:
                return time
            heappop(self._heap)
            if self.on_stale:
                self.on_stale(due)

    def nextBatch(self):
        notices = []
        while self._heap and (not notices or self._heap[0][0] == self.time_ns):
            time_ns, _, _, due = heappop(self._heap)
            key = due.execution, due.stage
            if self._pending.get(key) is not due:
                if self.on_stale:
                    self.on_stale(due)
                continue
            self.time_ns = time_ns
            del self._pending[key]
            notices.append(due)
        return EventBatch(self.time_ns, tuple(notices)) if notices else None


@dataclass(frozen=True)
class Wakeups:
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
        fresh = (signals if len(signals) == 1 and signals[0] not in self.published
                 else sorted(set(signals).difference(self.published), key=sort_key))
        self.published.update(fresh)
        for signal in fresh:
            for callback in self._callbacks.pop(signal, ()):
                callback(signal)
        ports = []
        for signal in fresh:
            subscribers = self._subscribers.pop(signal, ())
            if len(subscribers)>1:
                subscribers.sort(key=None if isinstance(signal,int) else sort_key)
            for key, port in subscribers:
                del self.waiting[key][port]
                ports.append((key, port, signal))
                if not self.waiting[key]:
                    del self.waiting[key]
        return Wakeups(tuple(fresh),tuple(ports))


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


class IntervalProgress(FrozenRecord):
    key: object
    start_ns: int
    end_ns: int
    speed: object
    rates: object
    consumed: object
    remaining_ns: object
    remaining_work: object


@dataclass(frozen=True)
class Completions:
    finished: tuple
    intervals: tuple


class ProgressEngine:
    def __init__(self):
        self.time_ns = 0
        self.flush = None
        self.summary = False

    def settle(self, key, stage, time, done=False):
        """Integrate once at a speed change, journal boundary or valid due."""
        origin = stage.origin
        if origin == time:
            return
        before = stage.remaining
        stage.remaining = 0 if done else max(0, before - (time-origin)*stage.speed)
        stage.origin = time
        if self.summary:
            return
        work = {r:(before-stage.remaining)*v for r,v in stage.rates.items()}
        actual = {r:stage.speed*v for r,v in stage.rates.items()}
        return IntervalProgress(key,origin,time,stage.speed,actual,work,stage.remaining,stage.remaining_work)

    def advance(self, t, active, notices=None):
        if count(t, "time_ns") < self.time_ns:
            raise ValueError("clock reversal")
        due = dict.fromkeys(d.execution for d in notices or () if not d.stage and d.execution in active)
        selected = due if self.flush or self.summary else sorted(active, key=sort_key)
        finished, intervals = [], []
        for key in selected:
            stage = active[key]
            interval = self.settle(key, stage, t, key in due)
            if interval:
                intervals.append(interval)
            if not stage.remaining:
                finished.append(key)
        self.time_ns = t
        return Completions(tuple(finished),tuple(intervals))

    def price(self, key, stage, speed, demands, queue):
        if stage.speed == speed and stage.rates == demands and queue.pending(key):
            return
        if stage.speed and stage.origin != self.time_ns:
            interval = self.settle(key, stage, self.time_ns)
            if interval:
                self.flush(interval)
        stage.origin = self.time_ns
        stage.speed, stage.rates = speed, demands
        if not speed:
            queue.cancel(key)
            return
        left = stage.remaining if speed==1 else stage.remaining / speed
        return queue.schedule(key,self.time_ns+ceil(left))

    def estimate(self, active, rates, queue):
        return self.reprice(active, rates.speeds, queue, rates.demands)

    def reprice(self, active, speeds, queue, demands=None):
        """Journal speed changes in execution order, independent of component traversal."""
        notices = []
        for key in speeds if self.summary else sorted(speeds, key=sort_key):
            stage = active[key]
            rates = stage.demands if demands is None else demands[key]
            notice = self.price(key, stage, speeds[key], rates, queue)
            if notice and not self.summary:
                notices.append(notice)
        return tuple(notices)


class EventKernel:
    """One clock shared across ranks. The caller supplies readiness and terminal policy."""

    def __init__(self, arbiter, on_stale=None):
        self.arbiter = arbiter
        self.queue = EventQueue(on_stale)
        self.progress = ProgressEngine()
        self.tracker = DependencyTracker()
        self.active = {}
        self.instant = set()
        self.paused = {}
        self.switching = {}
        self.local_rates = False
        self.users = defaultdict(set)
        self.dirty = set()
        self.load = Counter()

    now = property(attrgetter("progress.time_ns"))


    def prepare(self, stage):
        """Static independent clients can be priced by saturated component."""
        if not self.local_rates:
            return
        if (stage.domain is not None or stage.owner is not None or stage.cap!=1 or stage.boundaries
                or any(not self.arbiter.capacity.get(k) for k in stage.demands)):
            self.local_rates = False
            return
        stage.shares = {k:v/self.arbiter.capacity[k] for k,v in stage.demands.items()}
        stage.relative = stage.weight / max(stage.shares.values(),default=1)
        stage.shares = {k:v.numerator if v.denominator == 1 else v for k,v in stage.shares.items()}
        stage.demands = {k:v.numerator if v.denominator == 1 else v for k,v in stage.demands.items()}

    def touch(self, key, join):
        stage = self.active[key]
        if join:
            self.dirty.add(key)
        for port,amount in stage.demands.items():
            members = self.users[port]
            (members.add if join else members.remove)(key)
            before = self.load[port]
            after = self.load[port] = before + amount if join else before - amount
            if (after if join else before)>self.arbiter.capacity[port]:
                self.dirty.update(members)

    def rebalance(self):
        """Only reprice connected components whose membership changed."""
        speeds = {}
        while self.dirty:
            root = self.dirty.pop()
            if root not in self.active:
                continue
            component, constrained = {root}, {}
            pending = [root]
            while pending:
                for port in self.active[pending.pop()].demands:
                    if port not in constrained and self.load[port] > self.arbiter.capacity[port]:
                        constrained[port] = None
                        pending.extend(self.users[port] - component)
                        component.update(self.users[port])
            if not constrained:
                speeds[root] = 1
                continue
            self.dirty.difference_update(component)
            # Number saturated ports by fan-in and rows by demand. Isomorphic
            # rank groups reuse exact shares without sharing simulation state.
            ports = sorted(constrained, key=lambda p: len(self.users[p]), reverse=True)
            labels = {p:j for j,p in enumerate(ports)}
            def signature(key):
                stage = self.active[key]
                use = tuple(sorted((labels[p],v) for p,v in stage.shares.items() if p in labels))
                return use, stage.relative
            rows = sorted(((signature(k), k) for k in component), key=lambda pair: pair[0])
            shapes, keys = zip(*rows)
            speeds.update(zip(keys, self.arbiter.shared_rates(shapes)))
        return self.progress.reprice(self.active, speeds, self.queue) if speeds else ()

    def start(self, key, stage):
        if key not in self.arbiter.held or key in self.active or key in self.paused:
            raise ValueError("missing or duplicate admission")
        self.active[key] = stage
        if not stage.remaining:
            self.instant.add(key)
        if not hasattr(stage,"shares"):
            self.prepare(stage)
        if self.local_rates:
            if self.progress.summary and not stage.demands:
                if stage.remaining:
                    self.progress.price(key,stage,1,stage.demands,self.queue)
            else:
                self.touch(key,True)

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
        if not save_ns:
            self.instant.add(key)
        return True

    def restore(self, key):
        """Reacquire the yielded slots first. The original memory remains allocated."""
        if key not in self.paused or key not in self.arbiter.held or key in self.active:
            raise ValueError("invalid restore")
        self.switching[key] = "restore"
        self.active[key] = Stage(self.paused[key][1])
        if not self.active[key].duration:
            self.instant.add(key)

    def complete(self, finished, timers=()):
        signals = list(timers)
        for key in finished:
            self.instant.discard(key)
            if self.local_rates and self.active[key].demands:
                self.touch(key,False)
            stage = self.active.pop(key)
            signals.extend(stage.signals)
            if self.switching.pop(key, None) == "restore":
                self.active[key] = self.paused.pop(key)[0]
            elif not stage.continuing:
                self.arbiter.release(key)
        return self.tracker.publish(signals) if signals else Wakeups((),())

    def advance(self):
        """Settle [now, batch.time_ns), then release and publish the entire batch."""
        batch = self.queue.nextBatch()
        if batch is None:
            return None
        completed = self.progress.advance(batch.time_ns,self.active,batch.notices)
        self.arbiter.now = self.now
        timers = [d.execution for d in batch.notices if d.execution not in self.active or d.stage]
        wakeups = self.complete(completed.finished, timers)
        return batch, completed, wakeups

    def reestimate(self):
        if self.local_rates:
            return self.rebalance()
        if any(not s.remaining for s in self.active.values()):
            raise ValueError("settle zero-time stages first")
        rates = self.arbiter.rebalance(self.active)
        if rates.failure:
            return rates.failure
        return self.progress.estimate(self.active, rates, self.queue)
