"""Memory configuration and detached D08 snapshots from the native allocator."""
from operator import attrgetter
from typing import Optional

from ..common.contracts import AllocationId, FrozenRecord, check, count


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
