"""Device and fabric specifications calibrated from independent microbenchmarks."""

from collections.abc import Iterator, Mapping, Sequence
from contextvars import ContextVar

from . import native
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

# A replacement may delegate to the measured implementation in this request.
_calibration_cache = ContextVar("calibration_cache", default=False)


def _calibrate(specification, measurements, replacement):
    if not isinstance(specification, HardwareModel):
        raise TypeError("specification must be a HardwareModel")
    if not isinstance(measurements, Sequence) or isinstance(
        measurements, (Iterator, Mapping, str, bytes, bytearray)
    ):
        raise TypeError("measurements must be a repeatable sequence of Measurement")
    return native._calibrate(specification, measurements, replacement, _calibration_cache.get())


class _MeasuredCalibrator(HardwareCalibrator):
    def calibrate(
        self, specification: HardwareModel, measurements: Sequence[Measurement]
    ) -> HardwareModel:
        return _calibrate(specification, measurements, None)


def _real_hardware(hardware, specification, measurements, calibrator, *, cache=False):
    if hardware is not None:
        if not isinstance(hardware, HardwareModel):
            raise TypeError("hardware must be a HardwareModel")
        if hardware.mock:
            raise ValueError("real prediction requires non-mock hardware")
        return hardware
    if specification is None:
        raise ValueError("real prediction requires a hardware specification")
    if isinstance(specification, HardwareModel) and specification.mock:
        raise ValueError("real calibration requires a non-mock specification")
    token = _calibration_cache.set(cache)
    try:
        return _calibrate(specification, measurements, calibrator)
    finally:
        _calibration_cache.reset(token)
