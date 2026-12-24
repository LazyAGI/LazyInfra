"""Atomic discrete admission and continuous allocation."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction

from ..common.contracts import Failure, Record, count, sort_key
from ..common.units import ratio
from ..hardware.performance import weighted_rates


@dataclass(frozen=True)
class Member(Record):
    key: object
    priority: object = 0
    queued_ns: int = 0
    rank: int = 0


@dataclass(frozen=True)
class Launch(Record):
    """Unissued part of a wave-timed kernel, or one indivisible grid."""
    device: object
    residency: object
    first: int
    remaining: int
    calibrated: tuple = ()
    grid_peak: object = None
    cooperative: bool = False

    def candidates(self):
        if self.residency.failure:
            return self.residency.failure
        if not self.remaining:
            return Failure("REJECTED", "empty_launch", str(self.device))
        full = min(self.remaining, self.residency.wave_capacity)
        if self.cooperative and self.remaining > full:
            return Failure("REJECTED", "cooperative", str(self.device), work=self.remaining)
        if self.grid_peak is not None:
            if self.grid_peak > full or self.grid_peak <= 0 or self.cooperative and self.grid_peak != full:
                return Failure("REJECTED", "grid_peak", str(self.device), actual=self.grid_peak)
            return (self.grid_peak,)
        if self.cooperative:
            return (full,)
        return (full,) + tuple(sorted({n for n in self.calibrated if 0 < n < full}, reverse=True))


@dataclass(frozen=True)
class Request(Record):
    key: object
    members: tuple = ()
    slots: object = field(default_factory=dict)
    memory: tuple = ()
    prefetch: bool = False
    launch: object = None
    phase: int = 0
    thread: int = 0
    ordinal: int = 0
    priorities: bool = True

    def order(self):
        members = self.members or (Member(self.key),)
        priority = min(m.priority for m in members) if self.priorities else 0
        return (self.prefetch, -priority, max(m.queued_ns for m in members),
                min(m.rank for m in members), tuple(sorted(sort_key(m.key) for m in members)),
                self.phase, self.thread, self.ordinal, sort_key(self.key))


@dataclass(frozen=True)
class Admission(Record):
    key: object
    status: str
    reason: object = None
    holders: tuple = ()
    allocations: tuple = ()
    placement: tuple = ()
    first: int = 0
    issued: int = 0
    detail: object = None


@dataclass(frozen=True)
class Rates(Record):
    speeds: object
    demands: object
    weights: object
    combinations: object
    failure: object = None

    @property
    def first_step(self):
        # Until the first freeze all ratios share the same speed / weight.
        delta = min((speed / self.weights[k] for k, speed in self.speeds.items()), default=0)
        return {k: w * delta for k, w in self.weights.items()}


class ResourceArbiter:
    def __init__(self, slots=None, capacity=None, machine=None, memory=None,
                 performance=None, loads=None):
        self.free = {k: count(v) for k, v in (slots or {}).items()}
        self.capacity = {k: ratio(v) for k, v in (capacity or {}).items()}
        if any(v < 0 for v in self.capacity.values()):
            raise ValueError("negative capacity")
        self.machine = machine
        self.memory = memory
        self.performance = performance
        self.loads = loads or {}
        self.held = {}
        self.sm = {}

    def _place(self, launch):
        choices = launch.candidates()
        if isinstance(choices, Failure):
            return choices
        dev = launch.device
        if self.machine is None or dev not in self.machine.devices:
            return Failure("PENDING", "device", str(dev))
        device = self.machine.devices[dev]
        if dev not in self.sm:
            self.sm[dev] = [Counter() for _ in range(device["sm_count"])]
        usage = launch.residency.usage
        available = []
        for used in self.sm[dev]:
            available.append(min((device["sm_limits"][r] - used[r]) // amount
                                 for r, amount in usage.items() if amount))
        size = next((n for n in choices if n <= sum(available)), 0)
        placement = []
        while len(placement) < size:
            for sm, n in enumerate(available):
                if n > 0:
                    available[sm] -= 1
                    placement.append(sm)
                    if len(placement) == size:
                        break
        return tuple(placement)

    def _blocked(self, req, resource, owners):
        return Admission(req.key, "FALLBACK" if req.prefetch else "WAIT", resource,
                         tuple(sorted(owners, key=sort_key)))

    def _admit(self, req, now):
        if req.key in self.held:
            raise ValueError("duplicate owner")
        for resource in sorted(req.slots, key=sort_key):
            amount = count(req.slots[resource])
            if not amount:
                continue
            if resource not in self.free:
                return Admission(req.key, "FALLBACK" if req.prefetch else "PENDING", resource)
            if amount > self.free[resource]:
                owners = [k for k, (other, _) in self.held.items() if other.slots.get(resource)]
                return self._blocked(req, resource, owners)
        placement = ()
        first = issued = 0
        if req.launch:
            placement = self._place(req.launch)
            if isinstance(placement, Failure):
                status = "FALLBACK" if req.prefetch else placement.status
                return Admission(req.key, status, placement.reason, detail=placement)
            if not placement:
                owners = [k for k, (o, _) in self.held.items()
                          if o.launch and o.launch.device == req.launch.device]
                return self._blocked(req, "residency", owners)
            first = req.launch.first
            issued = req.launch.remaining if req.launch.grid_peak is not None else len(placement)
        trial = None
        allocations = ()
        if req.memory:
            if self.memory is None:
                return Admission(req.key, "FALLBACK" if req.prefetch else "PENDING", "memory")
            trial = self.memory.reserve_group(req.memory, prefetch=req.prefetch, time_ns=now,
                                              active=tuple(self.held) + (req.key,),
                                              commit_slots=lambda: self._hold(req, placement))
            if trial.status != "START":
                return Admission(req.key, trial.status, trial.reason, trial.holders, detail=trial)
            allocations = trial.allocations
        else:
            self._hold(req, placement)
        return Admission(req.key, "START", allocations=allocations, placement=placement,
                         first=first, issued=issued, detail=trial)

    def _hold(self, req, placement):
        for resource, amount in req.slots.items():
            if amount:
                self.free[resource] -= amount
        for sm in placement:
            self.sm[req.launch.device][sm].update(req.launch.residency.usage)
        self.held[req.key] = (req, placement)

    def admit(self, requests, time_ns=0):
        ordered = sorted(requests, key=Request.order)
        if len({r.key for r in ordered}) != len(ordered):
            raise ValueError("resolve duplicate prefetch / demand before admission")
        decisions = []
        for req in ordered:
            result = self._admit(req, time_ns)
            decisions.append(result)
            if result.status in ("FAILED", "REJECTED", "PENDING"):
                break
        return tuple(decisions)

    def release(self, key):
        """Return discrete resources. Storage is retired separately by last-use signals."""
        req, placement = self.held.pop(key)
        for resource, amount in req.slots.items():
            if amount:
                self.free[resource] += amount
        for sm in placement:
            self.sm[req.launch.device][sm].subtract(req.launch.residency.usage)

    def rebalance(self, active):
        """Recompute from launch records. Never compound previous co-run corrections."""
        keys = sorted(active, key=sort_key)
        groups = defaultdict(list)
        consumers = defaultdict(list)
        demands, weights, caps, combinations = {}, {}, {}, {}
        for key in keys:
            stage = active[key]
            demands[key], weights[key], caps[key] = stage.demands, stage.weight, stage.cap
            if stage.domain is not None:
                groups[stage.domain].append(key)
            for resource, demand in stage.demands.items():
                if demand:
                    consumers[resource].append(key)
        # Shared measured stages need an explicit, common calibration domain.
        # Synthetic request tables can instead declare weights and caps directly.
        for resource in sorted(consumers, key=sort_key):
            members = consumers[resource]
            if len(members) < 2 or not any(active[k].profile is not None for k in members):
                continue
            domains = {active[k].domain for k in members}
            if None in domains or len(domains) != 1:
                failure = Failure("PENDING", "uncovered_combo", str(resource),
                                  work={k: demands[k] for k in members})
                return Rates({}, {}, {}, {}, failure)
        for domain, members in groups.items():
            if len(members) < 2:
                continue
            stages = [active[k] for k in members]
            if any(s.profile is not None for s in stages):
                if self.performance is None or any(s.profile is None for s in stages) or domain not in self.loads:
                    failure = Failure("PENDING", "uncovered_combo", str(domain), work=members)
                    return Rates({}, {}, {}, {}, failure)
                combo = self.performance.concurrent([s.profile for s in stages], domain,
                        [s.priority for s in stages], [s.channels for s in stages], self.loads[domain])
                if combo.failure:
                    return Rates({}, {}, {}, {}, combo.failure)
                for k, profile in zip(members, combo.profiles):
                    demands[k], weights[k], caps[k] = profile.rates, profile.weight, profile.cap
                    combinations[k] = profile.combination
            else:
                for k in members:
                    caps[k] = min(caps[k], active[k].shared_cap)
        missing = {r for d in demands.values() for r in d if r not in self.capacity}
        if missing:
            failure = Failure("PENDING", "capacity", str(sorted(missing, key=sort_key)), work=demands)
            return Rates({}, {}, {}, {}, failure)
        speeds = weighted_rates([demands[k] for k in keys], self.capacity,
                                [Fraction(weights[k]) for k in keys], [Fraction(caps[k]) for k in keys])
        return Rates(dict(zip(keys, speeds)), demands, weights, combinations)
