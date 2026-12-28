"""Periodic boundary equivalence and exact timed-window accounting."""
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from fractions import Fraction
from statistics import median

from ..common.contracts import AllocationId, ExecutionId, Failure, FrozenRecord, check, digest, sort_key
from ..common.units import NS_PER_SECOND, ratio
from ..simulation.memory import Block, MemorySnapshot
from ..simulation.native_records import is_native


def normalize_boundary(boundary, period):
    """Project a settled simulation boundary onto state affecting future execution.

    Segment ids are order-preserving relative addresses per physical pool.
    Match live allocations by relative address and current vs stale generation.
    A persistent block can survive arbitrarily many temporary allocations.
    """
    state = boundary.state
    index = boundary.cycle * period + boundary.attempt
    segments = {}
    live = {}
    for location, snapshot in state.get("pools", {}).items():
        ids = set(snapshot.segments)
        for key in snapshot.blocks:
            ids.add(key.segment)
            live[location, key.pool, key.segment, key.block] = key.generation
        segments[location] = {key: n for n, key in enumerate(sorted(ids))}

    def project(value, field=""):
        if isinstance(value, ExecutionId):
            return (value.sequence, value.cycle - boundary.cycle, value.attempt,
                    value.microbatch, value.instruction)
        if isinstance(value, AllocationId):
            loc = (value.device, value.domain)
            current = live.get((loc, value.pool, value.segment, value.block))
            return (loc, value.pool, segments.get(loc, {}).get(value.segment, value.segment),
                    value.block, value.generation - current if current is not None else value.generation)
        if isinstance(value, MemorySnapshot):
            location = value.device, value.domain
            layout = tuple((segments[location][k], v.pool, v.size, v.free)
                           for k, v in value.segments.items())
            return (layout, project(value.blocks), project(value.delayed), value.outside,
                    value.pinned, project(value.pools))
        if is_dataclass(value):
            parts = []
            for f in fields(value):
                item = getattr(value, f.name)
                if isinstance(value, Block) and f.name == "storage" and isinstance(item, tuple):
                    item = (0 if value.owner else item[0] - index, *item[1:])
                parts.append((f.name, project(item, f.name)))
            return type(value).__name__, tuple(parts)
        if isinstance(value, Mapping):
            pairs = []
            for k, v in value.items():
                if k in ("trace_id", "reclaimed_events"):
                    continue
                key = k - index if field == "queues" and isinstance(k, int) else project(k)
                pairs.append((key, project(v, k)))
            return tuple(sorted(pairs, key=lambda pair: sort_key(pair[0])))
        if isinstance(value, tuple):
            if len(value) == 3 and value[0] == "timer":
                return ("timer", value[1] - index, project(value[2]))
            items = tuple(map(project, value))
            return tuple(sorted(items, key=sort_key)) if field == "active" else items
        if type(value) is int:
            if field in ("start_ns", "host_ns", "ready_ns", "queued_ns", "time_ns", "due_ns"):
                return value - boundary.time_ns
            if field in ("update_number", "parameter_version", "signal_number"):
                return value - index
        return value

    try:
        return boundary.attempt, project(state)
    finally:
        # Release the recursive closure and its boundary before the next sample.
        del project


class Window(FrozenRecord):
    start_ns: int
    end_ns: int
    first_cycle: int
    cycles: int
    attempts: int
    cold_ns: int
    periods: tuple
    states: tuple
    discarded: int


class WindowTracker:
    def __init__(self, period=1, stable_cycles=3, timed_cycles=3, cycle_cap=30,
                 spread=Fraction(1, 100), mode="steady"):
        check(mode in ("steady", "drain"), "window mode must be steady or drain")
        self.mode = mode
        counts = period, stable_cycles, timed_cycles, cycle_cap
        check(all(type(v) is int and v > 0 for v in counts), "cycle counts must be positive integers")
        self.period, self.stable, self.timed = period, stable_cycles, timed_cycles
        self.cap, self.spread = cycle_cap, ratio(spread)
        check(self.spread >= 0, "negative spread")
        self.cold = self.count = self.last = self.discarded = 0
        self.states = []
        self.ends = [0]
        self.periods = []
        self.first = self.result = None

    def observe(self, b):
        if self.result:
            return self.result
        if (b.cycle, b.attempt) != divmod(self.count, self.period) or b.time_ns < self.last:
            self.result = Failure("PENDING", "partial_cycle", str(self.count))
            return self.result
        self.count += 1
        self.last = b.time_ns
        if self.count == 1:
            self.cold = self.last
        if self.count % self.period:
            return None
        self.periods.append(Fraction(self.last - self.ends[-1], self.period))
        self.ends.append(self.last)
        self.states.append(digest(normalize_boundary(b, self.period)))
        recent = self.periods[-self.stable:]
        n = len(self.periods)
        center = median(recent) if n >= self.stable else 0
        stable = (center > 0 and max(recent) - min(recent) <= self.spread * center and
                  len(set(self.states[-self.stable:])) == 1)
        if self.first is not None and (not stable or self.states[-1] != self.states[self.first-1]):
            self.first = None
            self.discarded += 1
        if self.first is None and stable:
            self.first = n
        if self.first is not None and n == self.first + self.timed:
            self.result = Window(self.ends[self.first], self.last, self.first, self.timed,
                                 self.timed*self.period, self.cold, self.periods, self.states,
                                 self.discarded)
        elif n >= self.cap:
            self.result = Failure("PENDING", "unstable", "cycles", actual=n, required=self.cap,
                                  causes=(tuple(self.states), tuple(self.periods)))
        return self.result

    def select(self, record):
        if record.failure:
            return record.failure
        if self.mode == "drain":
            if len(record.boundaries) != self.period:
                return Failure("PENDING", "partial_cycle", str(record.sequence))
            duration = record.time_ns
            return Window(0, duration, 0, 1, self.period, record.boundaries[0].time_ns,
                          (Fraction(duration, self.period),), (), 0)
        for boundary in record.boundaries:
            if self.observe(boundary):
                return self.result
        return Failure("PENDING", "partial_cycle", str(record.sequence), actual=self.count, required=self.period)


class Step(FrozenRecord):
    cycle: int
    attempt: int
    start_ns: int
    end_ns: int
    ranks: object
    last: tuple
    outcome: str


def steps(record):
    """The end of an attempt is independent of a later drain or early submit."""
    starts = dict(record.stats.get("first_starts", {}))
    if is_native(record):
        facts = record.changes.facts
        starts = {**facts["first"], **starts}
        outcomes = facts["outcomes"]
    else:
        outcomes = {}
        for c in record.changes:
            if c.kind == "update":
                outcomes[c.detail["number"]] = "skip" if c.detail.get("overflow") else "publish"
            if c.kind == "start":
                eid = c.instance
                starts.setdefault((eid.cycle, eid.attempt, eid.instruction.rank), c.time_ns)
    result = []
    origin = 0
    for n, b in enumerate(record.boundaries):
        times = {}
        actions = set()
        for signal, t in b.terminals.items():
            rank = signal.instruction.rank
            times[rank] = max(times.get(rank, 0), t)
            if signal.result in ("skip", "publish"):
                actions.add(signal.result)
        if not times or max(times.values()) != b.time_ns:
            return Failure("PENDING", "terminals", str(n))
        if len(actions) > 1 or (actions and n in outcomes and outcomes[n] not in actions):
            return Failure("REJECTED", "inconsistent_update", str(n), actual=tuple(sorted(actions)))
        ranks = {r: (starts.get((b.cycle, b.attempt, r), origin), t, b.time_ns - t)
                 for r, t in times.items()}
        last = tuple(sorted(r for r, t in times.items() if t == b.time_ns))
        result.append(Step(b.cycle, b.attempt, origin, b.time_ns, ranks, last,
                           next(iter(actions), outcomes.get(n, "publish"))))
        origin = b.time_ns
    return tuple(result)


def divided(n, d):
    return Fraction(n, d) if n is not None and d and d > 0 else None


class Metrics(FrozenRecord):
    duration_ns: int
    attempts: int
    tokens: object
    effective_flops: object
    step_ns: object
    tgs: object
    mfu: object


def metrics(rows, devices, peaks):
    """Rows are (weight, elapsed_ns, attempts, tokens, FLOP) for timed windows."""
    rows = tuple(rows)
    def total(i):
        if all(r[i] is not None for r in rows):
            return sum(r[0] * r[i] for r in rows)
    elapsed, attempts, tokens, flops = map(total, range(1, 5))
    peak = None
    if peaks and len(peaks) == devices and all(p and p > 0 for p in peaks):
        peak = sum(peaks)
    valid = elapsed > 0 and attempts > 0
    return Metrics(elapsed, attempts, tokens, flops,
                   divided(elapsed, attempts) if valid else None,
                   divided(tokens * NS_PER_SECOND, devices * elapsed) if valid and tokens is not None else None,
                   divided(flops, elapsed * peak) if valid and peak else None)
