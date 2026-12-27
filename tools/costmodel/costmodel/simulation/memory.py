"""Transactional per-domain allocation and generation-checked storage lifetimes."""
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import chain
from numbers import Real
from operator import attrgetter
from types import MappingProxyType
from typing import Optional

from ..common.contracts import AllocationId, Fields, FrozenMap, FrozenRecord, check, count, sort_key
from ..common.encoding import align


class PoolPolicy(FrozenRecord):
    align: int = 1
    split: int = 1
    growth: int = 1
    minimum: int = 1
    quota: Optional[int] = None
    blocking: bool = False
    return_empty: bool = False
    transferable: bool = False
    pinned: bool = False
    ideal: bool = False

    def __post_init__(self):
        super().__post_init__()
        check(min(self.align, self.split, self.growth, self.minimum), "pool units must be positive")


class MemoryRequest(FrozenRecord):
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

    location = property(attrgetter("device", "domain", "pool", "ordinal"))


class Reservation(FrozenRecord):
    status: str
    allocations: tuple = ()
    reason: object = None
    location: tuple = ()
    holders: tuple = ()
    returns: tuple = ()
    required: object = None
    actual: object = None


class Block(FrozenRecord):
    allocation: AllocationId
    requested: int
    size: int
    storage: object
    kind: str
    accesses: tuple
    owner: bool
    capture: object
    outside: bool


class Segment(FrozenRecord):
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
    live_bytes: int = 0
    live_ids: set = field(default_factory=set)
    next_segment: int = 0
    generation: int = 0

    def copy(self):
        # Immutable segments and blocks are shared until changed by the trial.
        return replace(self, segments=self.segments.copy(), blocks=self.blocks.copy(), live_ids=self.live_ids.copy())


@lru_cache(maxsize=1024)
def _block_page(device, domain, pool, number):
    # Reuse the immutable address across snapshots without retaining any blocks.
    return device, domain, pool, number


def _page(key):
    # Segment ranges preserve the prefix order of AllocationId and integer ids.
    if isinstance(key, AllocationId):
        return _block_page(key.device, key.domain, key.pool, key.segment // 16)
    return key // 16


class _Table(FrozenMap):
    """A detached index of immutable pages. Lookups never walk prior snapshots."""
    __slots__ = ("_size",)

    def __init__(self, pages, size):
        object.__setattr__(self, "_data", Fields._from_pages(pages))
        object.__setattr__(self, "_size", size)

    @classmethod
    def capture(cls, source, previous):
        # Pickle and deepcopy materialize the logical mapping without its pages.
        if not isinstance(previous, cls):
            previous = None
        pages = {}
        for key in sorted(source, key=sort_key):
            pages.setdefault(_page(key), {})[key] = source[key]
        prior = previous._data if previous is not None else {}
        for page, rows in pages.items():
            old = prior.get(page)
            unchanged = old is not None and len(old) == len(rows) and all(
                old.get(k) is value for k, value in rows.items())
            pages[page] = old if unchanged else MappingProxyType(rows)
        if previous is not None and len(prior) == len(pages) and all(
                prior.get(page) is rows for page, rows in pages.items()):
            return previous
        return cls(pages, len(source))

    def __len__(self):
        return self._size

    def __getitem__(self, key):
        if not isinstance(key, (AllocationId, Real)):
            # Foreign keys can still compare equal under Python's mapping rules.
            return dict(self._rows())[key]
        return self._data[_page(key)][key]

    def __iter__(self):
        return chain.from_iterable(self._data.values())

    def _rows(self):
        return chain.from_iterable(page.items() for page in self._data.values())


class MemorySnapshot(FrozenRecord):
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

    def __post_init__(self):
        super().__post_init__()
        if self.delayed is None and isinstance(self.blocks, _Table):
            # A live capture already records each ownership bit. Decoded and
            # explicitly constructed snapshots preserve their supplied tuple.
            object.__delattr__(self, "delayed")

    def __getattr__(self, name):
        if name == "delayed":
            return tuple(key for key, block in self.blocks._rows() if not block.owner)
        raise AttributeError(name)

    location = property(attrgetter("device", "domain"))

    def retired(self, previous):
        before = previous.get(self.location, set())
        previous[self.location] = set(self.blocks)
        return before - previous[self.location]


class MemoryPool:
    """One physical quota, shared by all named subpools in this device/NUMA domain."""

    _segments = _blocks = None

    def __init__(self, capacity, device=0, domain="device", pools=None, fixed=0, pinned=None,
                 fixed_pinned=0, on_change=None):
        self.capacity = count(capacity, "physical")
        self.device = count(device, "device")
        self.domain = domain
        self.pools = dict(pools or {"default": PoolPolicy()})
        self.fixed = count(fixed, "outside fixed")
        self.pinned = count(pinned, "pinned") if pinned is not None else None
        self.fixed_pinned = count(fixed_pinned, "fixed pinned")
        check(self.fixed_pinned <= self.fixed <= self.capacity, "fixed allocations exceed capacity")
        if self.fixed_pinned or any(p.pinned for p in self.pools.values()):
            check(self.pinned is not None and self.fixed_pinned <= self.pinned, "pinned quota missing or exhausted")
        self.on_change = on_change
        self.summary = False
        self.readers = {}
        self.state = _State()
        self.peak = self.pinned_peak = self.live_peak = self.peak_snapshot = None
        self._record(0, ())

    location = property(attrgetter("device", "domain"))
    blocks = property(attrgetter("state.blocks"))

    def _totals(self, state):
        if self.summary:
            return state.live_bytes, self.fixed, self.fixed_pinned
        reserved = sum(s.size for s in state.segments.values())
        outside = self.fixed + sum(b.size for b in state.blocks.values() if b.outside)
        pinned = self.fixed_pinned + sum(s.size for s in state.segments.values() if self.pools[s.pool].pinned)
        pinned += sum(b.size for a, b in state.blocks.items() if b.outside and self.pools[a.pool].pinned)
        return reserved, outside, pinned

    def snapshot(self, time_ns=0, active=(), state=None):
        state = state or self.state
        reserved, outside, pinned = self._totals(state)
        blocks = state.blocks
        if self.readers:
            blocks = {a:replace(b, accesses=sorted(self.readers[a], key=sort_key)) if a in self.readers else b
                      for a,b in blocks.items()}
        live = [b for b in blocks.values() if not b.outside]
        pools = {}
        for name in sorted(self.pools, key=sort_key):
            pieces = [s for s in state.segments.values() if s.pool == name]
            free = [size for s in pieces for _, size in s.free]
            pools[name] = Fields(dict(reserved=sum(s.size for s in pieces), free=sum(free),
                                      in_use=sum(b.size for b in live if b.allocation.pool == name),
                                      maximum=max(free, default=0)))
        self._segments = _Table.capture(state.segments, self._segments)
        self._blocks = _Table.capture(blocks, self._blocks)
        return MemorySnapshot(time_ns, self.device, self.domain, reserved, sum(b.size for b in live),
                              sum(b.requested for b in live), outside, reserved + outside, pinned,
                              max(p["maximum"] for p in pools.values()), Fields(pools), self._segments, self._blocks,
                              None, sorted(active, key=sort_key), state.generation)

    def _record(self, time_ns, active):
        if self.summary:
            size = self.state.live_bytes
            total = size + self.fixed
            if total > self.peak:
                self.peak = self.live_peak = total
                self.peak_snapshot = MemorySnapshot(
                    time_ns,self.device,self.domain,size,size,size,self.fixed,total,self.fixed_pinned,0,
                    {"default":dict(reserved=size,free=0,in_use=size,maximum=0)}, {}, {}, (),
                    active, self.state.generation)
            return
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
        growth = size if policy.ideal or request.outside else align(max(size, policy.minimum), policy.growth)
        pressure = self._pressure(state, request, growth)
        # Try a fresh segment before evicting cached segments. Never move live blocks.
        if self.summary or not pressure:
            return pressure, growth
        segments = state.segments
        candidates = sorted((s.pool != name, s.pool, i) for i, s in segments.items()
                            if s.empty and self.pools[s.pool].return_empty
                            and (s.pool == name or self.pools[s.pool].transferable))
        for _, pool, i in candidates:
            del segments[i]
            returns.append((self.device, self.domain, pool, i))
            pressure = self._pressure(state, request, growth)
            if not pressure:
                return None, growth
        if not request.outside and sum(n for s in segments.values() if s.pool == name for _, n in s.free) >= size:
            pressure = "fragmentation"
        return pressure, growth

    def _holders(self, pressure, request):
        if pressure in ("quota", "fragmentation"):
            return sorted((a for a, b in self.blocks.items()
                           if a.pool == request.pool and not b.outside), key=sort_key)
        if pressure == "pinned":
            return sorted((a for a in self.blocks if self.pools[a.pool].pinned), key=sort_key)
        return sorted(self.blocks, key=sort_key)

    def _try_reserve(self, state, request, returns):
        policy = self.pools[request.pool]
        ids = state.live_ids if self.summary else (b.storage for b in state.blocks.values())
        if request.storage is not None and request.storage in ids:
            raise ValueError("duplicate live storage; views must retain the existing allocation")
        size = request.size if policy.ideal or request.outside else align(request.size, policy.align)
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
            if not self.summary and not request.outside:
                state.segments[segment] = Segment(request.pool, growth, ((0, growth),))
        else:
            growth, segment, offset = match
        if self.summary:
            state.live_ids.add(request.storage)
            state.live_bytes += size
        elif not request.outside:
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

    def release(self, aid, time_ns=0, active=(), *, access=None, capture=None):
        """Drop one last-use token, a capture, or the owner. Return True only on reclamation."""
        block = self.blocks.get(aid)
        if not block:
            return False
        owner, accesses, captured = block.owner, block.accesses, block.capture
        if access is not None:
            if self.summary and len(accesses) > 1:
                # Keep only the outstanding set between snapshots of a large fan-out.
                if aid not in self.readers:
                    self.readers[aid] = set(accesses)
                self.readers[aid].discard(access)
                if self.readers[aid]:
                    return False
                del self.readers[aid]
                accesses = ()
            elif access not in accesses:
                return False
            else:
                accesses = () if len(accesses) == 1 else tuple(x for x in accesses if x != access)
        elif capture is not None:
            if captured != capture:
                return False
            captured = None
        else:
            owner = False
        if owner or accesses or captured is not None:
            self.blocks[aid] = replace(block, owner=owner, accesses=accesses, capture=captured)
            self._record(time_ns, active)
            return False
        del self.blocks[aid]
        if self.summary:
            self.state.live_ids.discard(block.storage)
            self.state.live_bytes -= block.size
        elif not block.outside:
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
    def __init__(self, pools=()):
        self.domains = {}
        self.summary = False
        for pool in pools:
            if pool.location in self.domains:
                raise ValueError("duplicate physical domain")
            self.domains[pool.location] = pool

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
                return Reservation("FALLBACK" if prefetch else "PENDING", reason="pool", location=req.location)
            if domain not in trials:
                # A single ideal allocation has no eviction or split. Capacity is
                # checked before the first mutation, so no undo copy is needed.
                trials[domain] = pool.state if len(ordered)==1 and pool.summary else pool.state.copy()
            aid = pool._try_reserve(trials[domain], req, returns)
            if isinstance(aid, Reservation):
                return replace(aid, status="FALLBACK" if prefetch else aid.status,
                               actual=replace(aid.actual, time_ns=time_ns, active=active))
            allocations.append(aid)
        result = Reservation("START", allocations, returns=returns)
        # Publish only after the entire discrete and memory transaction is visible.
        if commit_slots:
            commit_slots()
        for k, state in trials.items():
            self.domains[k].state = state
        for k in trials:
            self.domains[k]._record(time_ns, active)
        return result
