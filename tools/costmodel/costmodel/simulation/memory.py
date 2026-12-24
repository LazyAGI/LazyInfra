"""Transactional per-domain allocation and generation-checked storage lifetimes."""
from dataclasses import dataclass, field, replace

from ..common.contracts import AllocationId, Record, count, sort_key


def _align(size, unit):
    return (size + unit - 1) // unit * unit


@dataclass(frozen=True)
class PoolPolicy(Record):
    align: int = 1
    split: int = 1
    growth: int = 1
    minimum: int = 1
    quota: object = None
    blocking: bool = False
    return_empty: bool = False
    transferable: bool = False
    pinned: bool = False
    ideal: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not min(self.align, self.split, self.growth, self.minimum):
            raise ValueError("pool units must be positive")
        if self.quota is not None:
            count(self.quota, "quota")


@dataclass(frozen=True)
class MemoryRequest(Record):
    size: int
    device: int = 0
    domain: str = "device"
    pool: str = "default"
    ordinal: int = 0
    storage: object = None
    kind: str = "data"
    accesses: tuple = ()
    owner: bool = True
    capture: object = None
    outside: bool = False

    @property
    def location(self):
        return self.device, self.domain, self.pool, self.ordinal


@dataclass(frozen=True)
class Reservation(Record):
    status: str
    allocations: tuple = ()
    reason: object = None
    location: tuple = ()
    holders: tuple = ()
    returns: tuple = ()
    required: object = None
    actual: object = None

    def resolve(self, release_possible):
        """Only a wait-graph owner can rule out or confirm all future releases."""
        if self.status != "WAIT" or release_possible is True:
            return self
        return replace(self, status="PENDING" if release_possible is None else "FAILED")


@dataclass(frozen=True)
class Block(Record):
    allocation: AllocationId
    requested: int
    size: int
    storage: object
    kind: str
    accesses: tuple
    owner: bool
    capture: object
    outside: bool


@dataclass(frozen=True)
class Segment(Record):
    pool: str
    size: int
    free: tuple

    @property
    def empty(self):
        return self.free == ((0, self.size),)


@dataclass
class _State:
    segments: dict = field(default_factory=dict)
    blocks: dict = field(default_factory=dict)
    next_segment: int = 0
    generation: int = 0

    def copy(self):
        # Immutable segments and blocks are shared until changed by the trial.
        return replace(self, segments=self.segments.copy(), blocks=self.blocks.copy())


@dataclass(frozen=True)
class MemorySnapshot(Record):
    time_ns: int
    device: int
    domain: str
    reserved: int
    in_use: int
    requested: int
    outside: int
    total: int
    pinned: int
    maximum: int
    pools: object
    segments: object
    blocks: object
    delayed: tuple
    active: tuple
    generation: int


class MemoryPool:
    """One physical quota, shared by all named subpools in this device/NUMA domain."""

    def __init__(self, capacity, device=0, domain="device", pools=None, fixed=0, pinned=None,
                 fixed_pinned=0, on_change=None):
        self.capacity = count(capacity, "physical")
        self.device = count(device, "device")
        self.domain = domain
        self.pools = dict(pools or {"default": PoolPolicy()})
        self.fixed = count(fixed, "outside fixed")
        self.pinned = count(pinned, "pinned") if pinned is not None else None
        self.fixed_pinned = count(fixed_pinned, "fixed pinned")
        if self.fixed_pinned > self.fixed or self.fixed > self.capacity:
            raise ValueError("fixed allocations exceed capacity")
        if self.fixed_pinned or any(p.pinned for p in self.pools.values()):
            if self.pinned is None or self.fixed_pinned > self.pinned:
                raise ValueError("pinned quota missing or exhausted")
        self.on_change = on_change
        self.state = _State()
        self.peak = self.pinned_peak = self.live_peak = self.peak_snapshot = None
        self._record(0, ())

    @property
    def location(self):
        return self.device, self.domain

    @property
    def blocks(self):
        return self.state.blocks

    def _totals(self, state):
        reserved = sum(s.size for s in state.segments.values())
        outside = self.fixed + sum(b.size for b in state.blocks.values() if b.outside)
        pinned = self.fixed_pinned + sum(s.size for s in state.segments.values() if self.pools[s.pool].pinned)
        pinned += sum(b.size for a, b in state.blocks.items() if b.outside and self.pools[a.pool].pinned)
        return reserved, outside, pinned

    def snapshot(self, time_ns=0, active=(), state=None):
        state = state or self.state
        reserved, outside, pinned = self._totals(state)
        live = [b for b in state.blocks.values() if not b.outside]
        pools = {}
        for name in sorted(self.pools):
            pieces = [s for s in state.segments.values() if s.pool == name]
            free = [size for s in pieces for _, size in s.free]
            pools[name] = dict(reserved=sum(s.size for s in pieces), free=sum(free),
                               in_use=sum(b.size for b in live if b.allocation.pool == name),
                               maximum=max(free, default=0))
        delayed = sorted((a for a, b in state.blocks.items() if not b.owner), key=sort_key)
        return MemorySnapshot(time_ns, self.device, self.domain, reserved, sum(b.size for b in live),
                              sum(b.requested for b in live), outside, reserved + outside, pinned,
                              max(p["maximum"] for p in pools.values()), pools, state.segments, state.blocks,
                              delayed, sorted(active, key=sort_key), state.generation)

    def _record(self, time_ns, active):
        snap = self.snapshot(time_ns, active)
        if self.peak is None or snap.total > self.peak:
            self.peak, self.peak_snapshot = snap.total, snap
        self.pinned_peak = max(self.pinned_peak or 0, snap.pinned)
        self.live_peak = max(self.live_peak or 0, snap.in_use + snap.outside)
        if self.on_change:
            self.on_change(snap)

    def _pressure(self, state, request, growth):
        policy = self.pools[request.pool]
        reserved, outside, pinned = self._totals(state)
        if policy.pinned and pinned + growth > self.pinned:
            return "pinned"
        if policy.quota is not None and not request.outside:
            current = sum(s.size for s in state.segments.values() if s.pool == request.pool)
            if current + growth > policy.quota:
                return "quota"
        if reserved + outside + growth > self.capacity:
            return "physical"
        return None

    def _grow(self, state, request, size, returns):
        name = request.pool
        policy = self.pools[name]
        growth = size if policy.ideal or request.outside else _align(max(size, policy.minimum), policy.growth)
        # Try a fresh segment before evicting cached segments. Never move live blocks.
        candidates = sorted((s.pool != name, s.pool, i) for i, s in state.segments.items()
                            if s.empty and self.pools[s.pool].return_empty
                            and (s.pool == name or self.pools[s.pool].transferable))
        pressure = self._pressure(state, request, growth)
        for _, pool, i in candidates:
            if not pressure:
                break
            del state.segments[i]
            returns.append((self.device, self.domain, pool, i))
            pressure = self._pressure(state, request, growth)
        if pressure:
            available = sum(n for s in state.segments.values() if s.pool == name for _, n in s.free)
            if not request.outside and available >= size:
                pressure = "fragmentation"
            return pressure, growth
        return None, growth

    def _holders(self, pressure, request):
        if pressure in ("quota", "fragmentation"):
            return sorted((a for a, b in self.blocks.items()
                           if a.pool == request.pool and not b.outside), key=sort_key)
        if pressure == "pinned":
            return sorted((a for a in self.blocks if self.pools[a.pool].pinned), key=sort_key)
        return sorted(self.blocks, key=sort_key)

    def _try_reserve(self, state, request, returns):
        policy = self.pools[request.pool]
        if request.storage is not None and any(b.storage == request.storage for b in state.blocks.values()):
            raise ValueError("duplicate live storage; views must retain the existing allocation")
        size = request.size if policy.ideal or request.outside else _align(request.size, policy.align)
        match = None
        if size and not request.outside and not policy.ideal:
            match = min(((n, i, offset) for i, seg in state.segments.items() if seg.pool == request.pool
                         for offset, n in seg.free if n >= size), default=None)
        if match is None:
            pressure, growth = self._grow(state, request, size, returns) if size else (None, 0)
            if pressure:
                return Reservation("WAIT" if policy.blocking else "FAILED", reason=pressure,
                                   location=request.location, required=growth,
                                   holders=self._holders(pressure, request),
                                   actual=self.snapshot(state=state))
            segment = state.next_segment
            state.next_segment += 1
            offset = 0
            if not request.outside:
                state.segments[segment] = Segment(request.pool, growth, ((0, growth),))
        else:
            growth, segment, offset = match
        if not request.outside:
            seg = state.segments[segment]
            spaces = list(seg.free)
            spaces.remove((offset, growth))
            if growth - size >= policy.split:
                spaces.append((offset + size, growth - size))
            else:
                size = growth
            state.segments[segment] = replace(seg, free=sorted(spaces))
        state.generation += 1
        aid = AllocationId(self.device, self.domain, request.pool, segment, offset, state.generation)
        block = Block(aid, request.size, size, request.storage, request.kind,
                      sorted(set(request.accesses), key=sort_key), request.owner,
                      request.capture, request.outside)
        state.blocks[aid] = block
        return aid

    def reserve(self, request, **options):
        return MemorySystem([self]).reserve_group([request], **options)

    def retain(self, aid, accesses, time_ns=0, active=()):
        block = self.blocks.get(aid)
        if not block:
            return False
        uses = sorted(set(block.accesses).union(accesses), key=sort_key)
        self.blocks[aid] = replace(block, accesses=uses)
        self._record(time_ns, active)
        return True

    def release(self, aid, time_ns=0, active=(), *, access=None, capture=None):
        """Drop one last-use token, a capture, or the owner. Return True only on reclamation."""
        block = self.blocks.get(aid)
        if not block:
            return False
        if access is not None:
            if access not in block.accesses:
                return False
            block = replace(block, accesses=tuple(x for x in block.accesses if x != access))
        elif capture is not None:
            if block.capture != capture:
                return False
            block = replace(block, capture=None)
        else:
            block = replace(block, owner=False)
        if block.owner or block.accesses or block.capture is not None:
            self.blocks[aid] = block
            self._record(time_ns, active)
            return False
        del self.blocks[aid]
        if not block.outside:
            seg = self.state.segments[aid.segment]
            if self.pools[aid.pool].ideal or not block.size:
                del self.state.segments[aid.segment]
            else:
                free = []
                for start, size in sorted((*seg.free, (aid.block, block.size))):
                    if free and sum(free[-1]) == start:
                        begin, n = free.pop()
                        free.append((begin, n + size))
                    else:
                        free.append((start, size))
                self.state.segments[aid.segment] = replace(seg, free=free)
        self._record(time_ns, active)
        return True

    def trim(self, pool, time_ns=0, active=()):
        """Explicit owner-authorized return, independent of automatic transfer policy."""
        empty = [i for i, s in self.state.segments.items() if s.pool == pool and s.empty]
        for i in empty:
            del self.state.segments[i]
        if empty:
            self._record(time_ns, active)
        return tuple(sorted(empty))


class MemorySystem:
    def __init__(self, pools=(), on_trial=None):
        self.domains = {}
        for pool in pools:
            if pool.location in self.domains:
                raise ValueError("duplicate physical domain")
            self.domains[pool.location] = pool
        self.on_trial = on_trial

    def pool(self, aid):
        return self.domains[aid.device, aid.domain]

    def reserve_group(self, requests, *, prefetch=False, time_ns=0, active=(), commit_slots=None):
        ordered = sorted(requests, key=lambda r: r.location)
        if len({r.location for r in ordered}) != len(ordered):
            raise ValueError("duplicate memory ordinal in a single pool")
        trials = {}
        allocations, returns = [], []
        for req in ordered:
            domain = req.device, req.domain
            pool = self.domains.get(domain)
            if pool is None or req.pool not in pool.pools:
                result = Reservation("PENDING", reason="pool", location=req.location)
                break
            if domain not in trials:
                trials[domain] = pool.state.copy()
            aid = pool._try_reserve(trials[domain], req, returns)
            if isinstance(aid, Reservation):
                result = replace(aid, actual=replace(aid.actual, time_ns=time_ns, active=active))
                break
            allocations.append(aid)
        else:
            result = Reservation("START", allocations, returns=returns)
        if result.status != "START" and prefetch:
            result = replace(result, status="FALLBACK")
        if self.on_trial:
            trial = [self.domains[k].snapshot(time_ns, active, state) for k, state in trials.items()]
            self.on_trial(time_ns, tuple(ordered), result, trial, tuple(returns))
        if result.status == "START":
            # Publish only after the entire discrete and memory transaction is visible.
            if commit_slots:
                commit_slots()
            for k, state in trials.items():
                self.domains[k].state = state
            for k in trials:
                self.domains[k]._record(time_ns, active)
        return result
