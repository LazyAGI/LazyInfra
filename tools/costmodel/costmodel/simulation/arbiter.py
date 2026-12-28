"""Discrete launch and admission records for service preparation and replay."""
from dataclasses import field

from ..common.contracts import Failure, FrozenRecord, check, uint64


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

    def __post_init__(self):
        super().__post_init__()
        check(type(self.cooperative) is bool, "invalid cooperative")
        check(all(uint64(n) and n for n in self.calibrated), "invalid waves")
        for name in ("sm_count", "grid_peak"):
            value = getattr(self, name)
            check(value is None or type(value) is int and 0 < value < 2**64-1, f"invalid {name}")

    def candidates(self):
        if self.residency.failure:
            return self.residency.failure
        if not self.remaining or not self.residency.wave_capacity:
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
