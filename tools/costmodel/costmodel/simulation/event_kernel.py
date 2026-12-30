"""Service stage specifications and interval snapshot records."""
from dataclasses import dataclass, field

from ..common.contracts import FrozenRecord, check, freeze, uint64
from ..common.units import ratio


def channel_count(value):
    check(uint64(value) and value, "invalid channel count")
    return value


@dataclass
class Stage:
    """One launch with one progress ratio. Synthetic rates or a calibrated profile."""
    duration: object
    demands: dict = field(default_factory=dict)
    weight: object = 1
    cap: object = 1
    domain: object = None
    profile: object = None
    channels: int = 1
    packet: bool = False

    def __post_init__(self):
        channel_count(self.channels)
        if self.profile is not None:
            if self.profile.failure or self.profile.body != self.duration:
                raise ValueError("launch requires an applicable service body")
            self.demands = self.profile.rates or {}
            self.weight, self.cap = self.profile.weight, self.profile.cap
        self.duration = ratio(self.duration)
        self.weight, self.cap = ratio(self.weight), ratio(self.cap)
        self.demands = freeze({k: ratio(v) for k, v in self.demands.items()})
        if self.duration < 0 or any(v < 0 for v in self.demands.values()):
            raise ValueError("negative duration or demand")
        if not self.duration and any(self.demands.values()):
            raise ValueError("zero-time event consumes continuous resources")
        if self.weight <= 0 or not 0 <= self.cap <= 1:
            raise ValueError("invalid weight or cap")


class IntervalProgress(FrozenRecord):
    key: object
    start_ns: int
    end_ns: int
    speed: object
    rates: object
    consumed: object
    remaining_ns: object
    remaining_work: object
