"""Atomic discrete admission and continuous allocation."""
from collections import Counter, defaultdict
from copy import copy
from functools import lru_cache
from itertools import islice
from dataclasses import field, replace
from fractions import Fraction

from ..common.contracts import Failure, FrozenRecord, count, sort_key
from ..common.units import ratio
from ..hardware.hardware import round_robin
from ..hardware.performance import weighted_rates


class Member(FrozenRecord):
    key: object
    priority: object = 0
    queued_ns: int = 0
    rank: int = 0


class Launch(FrozenRecord):
    """Unissued part of a wave-timed kernel, or one indivisible grid."""
    device: object
    residency: object
    first: int
    remaining: int
    calibrated: tuple = ()
    grid_peak: object = None
    cooperative: bool = False
    sm_count: object = None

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


class Request(FrozenRecord):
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

    @property
    def launches(self):
        if isinstance(self.launch, Launch):
            return (self.launch,)
        return self.launch or ()

    def order(self):
        members = self.members or (Member(self.key),)
        priority = min(m.priority for m in members) if self.priorities else 0
        return (self.prefetch, -priority, max(m.queued_ns for m in members),
                min(m.rank for m in members), tuple(sorted(sort_key(m.key) for m in members)),
                self.phase, self.thread, self.ordinal, sort_key(self.key))


class Admission(FrozenRecord):
    key: object
    status: str
    reason: object = None
    holders: tuple = ()
    allocations: tuple = ()
    placement: tuple = ()
    first: int = 0
    issued: int = 0
    detail: object = None
    placements: tuple = ()


class Rates(FrozenRecord):
    speeds: object
    demands: object
    weights: object
    combinations: object
    failure: object = None


class ResourceArbiter:
    def __init__(self, slots=None, capacity=None, machine=None, memory=None,
                 performance=None, loads=None):
        self.free = {k: count(v) for k, v in (slots or {}).items()}
        self.limits = self.free.copy()
        self.capacity = {k: ratio(v) for k, v in (capacity or {}).items()}
        if any(v < 0 for v in self.capacity.values()):
            raise ValueError("negative capacity")
        self.machine = machine
        self.memory = memory
        self.performance = performance
        self.loads = loads or {}
        self.held = {}
        self.owners = defaultdict(set)
        self.sm = {}
        self.occupied = Counter()
        self.sm_time = Counter()
        self.now = 0
        self.released = set()

    def shadow(self, reserve):
        """Admission sandbox. _place and reserve_group copy touched rows and pools."""
        trial = copy(self)
        trial.free, trial.held = self.free.copy(), self.held.copy()
        trial.owners = defaultdict(set, {k:v.copy() for k,v in self.owners.items()})
        trial.sm = {dev:[row.copy() if isinstance(row,Counter) else row for row in rows]
                    for dev,rows in self.sm.items()}
        trial.occupied, trial.sm_time = self.occupied.copy(), self.sm_time.copy()
        trial.released = set()
        trial.memory = copy(self.memory)
        trial.memory.domains = {}
        for loc, pool in self.memory.domains.items():
            clone = trial.memory.domains[loc] = copy(pool)
            clone.on_change = None
            clone.state = pool.state.copy()
            if loc[1] == "device" and self.machine:
                physical = tuple(self.machine.devices.values())[loc[0]].get("memory")
                if physical is not None:
                    clone.capacity = min(pool.capacity, physical - reserve)
        return trial

    def _place(self, launch, staged):
        choices = launch.candidates()
        if isinstance(choices, Failure):
            return choices
        dev = launch.device
        if self.machine is None or dev not in self.machine.devices:
            return Failure("PENDING", "device", str(dev))
        device = self.machine.devices[dev]
        usage = launch.residency.usage
        if dev not in staged:
            staged[dev] = (self.sm[dev].copy() if dev in self.sm
                           else [Counter() for _ in range(device["sm_count"])])
        if usage is device["sm_limits"]:
            available = [i for i, used in enumerate(staged[dev]) if not used.get("blocks")]
            size = next((n for n in choices if n <= len(available)), 0)
            for sm in available[:size]:
                staged[dev][sm] = usage
            return tuple(available[:size])
        available = [min((device["sm_limits"][r] - used[r]) // amount for r, amount in usage.items() if amount)
                     for used in staged[dev][:launch.sm_count]]
        capacity = sum(available)
        size = next((n for n in choices if n <= capacity), 0)
        placement = tuple(islice(round_robin(available), size))
        for sm, blocks in Counter(placement).items():
            row = staged[dev][sm] = staged[dev][sm].copy()
            row.update({k: blocks * v for k, v in usage.items()})
        return placement

    def _blocked(self, req, resource, owners, detail=None):
        return Admission(req.key, "WAIT", resource, tuple(sorted(owners, key=sort_key)), detail=detail)

    def _admit(self, req, now):
        if req.key in self.held:
            raise ValueError("duplicate owner")
        for resource, amount in req.slots.items():
            if not count(amount):
                continue
            if resource not in self.free:
                return Admission(req.key, "PENDING", resource)
            if amount > self.limits[resource]:
                return Admission(req.key, "REJECTED",
                                 "unplaceable", detail=(resource, amount, self.limits[resource]))
            if amount > self.free[resource]:
                return self._blocked(req, resource, self.owners[resource])
        staged, placements = {}, []
        for grid in req.launches:
            positions = self._place(grid, staged)
            if isinstance(positions, Failure):
                return Admission(req.key, positions.status, positions.reason, detail=positions)
            if not positions:
                owners = self.owners["grid",grid.device]
                if not owners:
                    return Admission(req.key, "REJECTED",
                                     "unplaceable", detail=grid.device)
                return self._blocked(req, "residency", owners, grid.device)
            issued = grid.remaining if grid.grid_peak is not None else len(positions)
            placements.append((grid.device, grid.first, positions, issued))
        placements = tuple(placements)
        trial = None
        if req.memory:
            if self.memory is None:
                return Admission(req.key, "PENDING", "memory")
            trial = self.memory.reserve_group(req.memory, prefetch=req.prefetch, time_ns=now,
                                              active=(req.key,) if self.memory.summary else (*self.held, req.key),
                                              commit_slots=lambda: self._hold(req, placements, staged))
            if trial.status != "START":
                return Admission(req.key, trial.status, trial.reason, trial.holders, detail=trial)
        else:
            self._hold(req, placements, staged)
        _, first, placement, issued = placements[0] if placements else (None, 0, (), 0)
        return Admission(req.key, "START", allocations=trial.allocations if trial else (),
                         placement=placement, first=first, issued=issued, detail=trial, placements=placements)

    def _hold(self, req, placements, staged):
        for resource, amount in req.slots.items():
            if amount:
                self.free[resource] -= amount
                self.owners[resource].add(req.key)
        for launch in req.launches:
            self.owners["grid", launch.device].add(req.key)
        self.sm.update(staged)
        for dev in staged:
            self.meter(dev)
        self.held[req.key] = (req, placements)

    def admit(self, requests, time_ns=0):
        if not isinstance(requests, (tuple, list)) or len(requests) > 1:
            requests = sorted(requests, key=Request.order)
            if len({r.key for r in requests}) != len(requests):
                raise ValueError("resolve duplicate prefetch / demand before admission")
        decisions = []
        for req in requests:
            result = self._admit(req, time_ns)
            if req.prefetch and result.status not in ("START", "FALLBACK"):
                result = replace(result, status="FALLBACK")
            decisions.append(result)
            if result.status in ("FAILED", "REJECTED", "PENDING"):
                break
        return tuple(decisions)

    def lease(self, key, owner):
        req, placements = self.held[key]
        for resource in (*req.slots, *(("grid", g.device) for g in req.launches)):
            users = self.owners[resource]
            if key in users:
                users.remove(key)
                users.add(owner)
        self.held[owner] = req, placements
        self.held[key] = Request(key), ()

    def meter(self, dev):
        # Integrate busy SM counts only when a placement changes.
        busy = sum(bool(row.get("blocks")) for row in self.sm[dev])
        self.sm_time[dev] += self.now * (self.occupied[dev] - busy)
        self.occupied[dev] = busy

    def release(self, key):
        """Return discrete resources. Storage is retired separately by last-use signals."""
        req, placement = self.held.pop(key)
        for resource, amount in req.slots.items():
            if amount:
                self.free[resource] += amount
                self.owners[resource].remove(key)
                self.released.add(resource)
        for launch, (dev, _, positions, _) in zip(req.launches, placement):
            self.owners["grid",dev].discard(key)
            self.released.add(("grid",dev))
            for sm in positions:
                if self.sm[dev][sm] is launch.residency.usage:
                    self.sm[dev][sm] = Counter()
                else:
                    self.sm[dev][sm].subtract(launch.residency.usage)
            self.meter(dev)


    @staticmethod
    @lru_cache(4096)
    def shared_rates(shapes):
        pattern, weights = zip(*shapes)
        demand = tuple(map(dict,pattern))
        capacity = {k:1 for row in demand for k in row}
        return weighted_rates(demand, capacity, weights, (Fraction(1),)*len(weights))

    def rebalance(self, active):
        """Recompute from launch records. Never compound previous co-run corrections."""
        def pending(reason, location, work):
            return Rates({}, {}, {}, {}, Failure("PENDING", reason, str(location), work=work))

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
            profiles = [active[k].profile for k in members if active[k].profile is not None]
            if len(members) < 2 or not profiles:
                continue
            if self.performance and self.performance.mode != "strict" and all(
                    p.source in ("theory", "isolated") for p in profiles):
                continue
            domains = {active[k].domain for k in members}
            if None in domains or len(domains) != 1:
                return pending("uncovered_combo", resource, {k: demands[k] for k in members})
        for domain, members in groups.items():
            if len(members) < 2:
                continue
            stages = [active[k] for k in members]
            if any(s.profile is not None for s in stages):
                if self.performance is None or any(s.profile is None for s in stages) or domain not in self.loads:
                    return pending("uncovered_combo", domain, members)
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
            return pending("capacity", sorted(missing, key=sort_key), demands)
        # Stage speed is a fraction of solo rate. Normalize by the largest
        # solo resource fraction to share a common link in bytes, not fractions.
        shares = Counter(stage.owner for stage in active.values() if stage.owner is not None)
        for k in keys:
            if active[k].owner is not None:
                weights[k] /= shares[active[k].owner]
            saturation = max((v / self.capacity[r] for r, v in demands[k].items()
                              if self.capacity[r]), default=0)
            if saturation and k not in combinations:
                weights[k] /= saturation
        speeds = weighted_rates([demands[k] for k in keys], self.capacity,
                                [Fraction(weights[k]) for k in keys], [Fraction(caps[k]) for k in keys])
        return Rates(dict(zip(keys, speeds)), demands, weights, combinations)
