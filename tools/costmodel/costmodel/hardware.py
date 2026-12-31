"""Device and fabric specifications calibrated from independent microbenchmarks."""

from collections.abc import Sequence
from typing import Protocol

from .native import Device, HardwareModel, Link, Measurement

__all__ = ["Calibrator", "Device", "HardwareModel", "Link", "Measurement"]


class Calibrator(Protocol):
    def calibrate(
        self, specification: HardwareModel, measurements: Sequence[Measurement]
    ) -> HardwareModel:
        """Fit usable resource limits for the given devices and links."""
        ...
