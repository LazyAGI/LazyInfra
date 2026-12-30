"""Device and fabric specifications calibrated from independent microbenchmarks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Protocol


@dataclass(frozen=True)
class Device:
    device_id: str
    nvlink_domain: str | None
    available_bytes: int
    sm_count: int
    ops_per_ns: Mapping[str, Fraction]
    hbm_bytes_per_ns: Fraction


@dataclass(frozen=True)
class Link:
    source: str
    destination: str
    resource_id: str  # multiple routes can contend for the same physical link
    bytes_per_ns: Fraction
    latency_ns: Fraction


@dataclass(frozen=True)
class HardwareModel:
    devices: tuple[Device, ...]
    links: tuple[Link, ...]


@dataclass(frozen=True)
class Measurement:
    resource_id: str
    operation: str
    units: int
    elapsed_ns: Fraction


class Calibrator(Protocol):
    def calibrate(
        self, specification: HardwareModel, measurements: Sequence[Measurement]
    ) -> HardwareModel:
        """Fit usable resource limits for the given devices and links."""
        ...
