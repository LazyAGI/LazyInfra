"""Device and fabric specifications calibrated from independent microbenchmarks."""

from collections.abc import Sequence

from .native import Device, HardwareModel, Link, Measurement

__all__ = [
    "Calibrator",
    "Device",
    "HardwareCalibrator",
    "HardwareModel",
    "Link",
    "Measurement",
]


class HardwareCalibrator:
    def calibrate(
        self, specification: HardwareModel, measurements: Sequence[Measurement]
    ) -> HardwareModel:
        """Mock calibration keeps the supplied sample and marks its origin."""
        if specification.mock:
            return specification
        return HardwareModel(specification.devices, specification.links, mock=True)


Calibrator = HardwareCalibrator
