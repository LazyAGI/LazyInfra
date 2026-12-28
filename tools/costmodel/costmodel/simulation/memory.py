"""Memory configuration and detached D08 snapshots from the native allocator."""
from operator import attrgetter
from typing import Optional

from ..common.contracts import AllocationId, FrozenRecord, check, uint64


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
        check(all(uint64(n) and n for n in (self.align, self.split, self.growth, self.minimum)),
              "pool units must be positive uint64 values")
        check(self.quota is None or uint64(self.quota), "invalid pool quota")
        flags = self.blocking, self.return_empty, self.transferable, self.pinned, self.ideal
        check(all(type(flag) is bool for flag in flags), "pool flags must be boolean")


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

    location = property(attrgetter("device", "domain"))

    def retired(self, previous):
        before = previous.get(self.location, set())
        previous[self.location] = set(self.blocks)
        return before - previous[self.location]


class PoolConfig:
    """One physical quota, shared by all named subpools in this device/NUMA domain."""

    def __init__(self, capacity, device=0, domain="device", pools=None, fixed=0, pinned=None,
                 fixed_pinned=0):
        check(all(uint64(n) for n in (capacity, device, fixed, fixed_pinned)), "invalid pool dimensions")
        check(pinned is None or uint64(pinned), "invalid pinned quota")
        self.capacity = capacity
        self.device = device
        self.domain = domain
        self.pools = dict(pools or {"default": PoolPolicy()})
        self.fixed = fixed
        self.pinned = pinned
        self.fixed_pinned = fixed_pinned
        check(self.fixed_pinned <= self.fixed <= self.capacity, "fixed allocations exceed capacity")
        if self.fixed_pinned or any(p.pinned for p in self.pools.values()):
            check(self.pinned is not None and self.fixed_pinned <= self.pinned, "pinned quota missing or exhausted")
