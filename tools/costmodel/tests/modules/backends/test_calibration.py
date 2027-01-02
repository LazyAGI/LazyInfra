"""Direct throughput measurements, with zero intercept and no fitting noise."""

import unittest
from fractions import Fraction

from costmodel import native as n
from tests.modules.backends import backend
from tests.modules.scenarios import GEMM, devices


class CalibrationInputInterface(unittest.TestCase):
    def test_measurements_keep_integer_units_and_exact_subnanosecond_times(self):
        units = 2**63 + 1
        sample = n.Measurement("gpu0", GEMM, units, Fraction(1, 7))
        self.assertEqual(sample.units / sample.elapsed_ns, 7 * units)


class CalibrationReferenceBehavior(unittest.TestCase):
    def test_tweaking_a_rate_table_cannot_reprice_the_original_card(self):
        spec = devices()
        original = spec.devices[0]
        rates = original.ops_per_ns
        rates[GEMM] = Fraction(128, 15)
        updated = n.Device(
            original.device_id,
            original.nvlink_domain,
            original.available_bytes,
            original.sm_count,
            rates,
            original.hbm_bytes_per_ns,
        )
        rates.clear()
        self.assertEqual(128 / updated.ops_per_ns[GEMM], 15)
        self.assertEqual(128 / spec.devices[0].ops_per_ns[GEMM], 8)
        self.assertEqual(
            updated.ops_per_ns["CUDA.fp32"], original.ops_per_ns["CUDA.fp32"]
        )


class CalibrationInputBoundary(unittest.TestCase):
    def test_boolean_work_and_inexact_time_are_rejected_by_the_binding(self):
        with self.assertRaises(TypeError):
            n.Measurement("gpu0", GEMM, True, 1)
        with self.assertRaises(TypeError):
            n.Measurement("gpu0", GEMM, 1, 0.1)


class CalibrationCase(unittest.TestCase):
    def setUp(self):
        self.backend = backend("CALIBRATION")
        self.spec = devices()


class CalibrationInterface(CalibrationCase):
    def test_returns_hardware_with_the_same_devices_and_directed_links(self):
        samples = (n.Measurement("gpu1", GEMM, 48, 4),)
        result = self.backend.calibrate(self.spec, samples)
        self.assertIsInstance(result, n.HardwareModel)
        self.assertEqual(len(result.devices), 2)
        self.assertEqual(result.devices[1].ops_per_ns[GEMM], 12)
        self.assertEqual(result.devices[0], self.spec.devices[0])
        for original, card in zip(self.spec.devices, result.devices):
            self.assertEqual(card.device_id, original.device_id)
            self.assertEqual(card.nvlink_domain, original.nvlink_domain)
            self.assertEqual(card.available_bytes, original.available_bytes)
            self.assertEqual(card.sm_count, original.sm_count)
            self.assertEqual(card.hbm_bytes_per_ns, original.hbm_bytes_per_ns)
        self.assertEqual(list(result.links), list(self.spec.links))

    def test_a_later_calibration_preserves_the_first_result_and_specification(self):
        first = self.backend.calibrate(self.spec, [n.Measurement("gpu0", GEMM, 10, 3)])
        second = self.backend.calibrate(self.spec, [n.Measurement("gpu0", GEMM, 30, 3)])
        self.assertEqual(first.devices[0].ops_per_ns[GEMM], Fraction(10, 3))
        self.assertEqual(second.devices[0].ops_per_ns[GEMM], 10)
        self.assertEqual(self.spec, devices())


class CalibrationBehavior(CalibrationCase):
    def test_only_measured_device_and_pipe_change(self):
        samples = [
            n.Measurement("gpu1", GEMM, units, duration)
            for units, duration in ((128, 15), (256, 30))
        ]
        result = self.backend.calibrate(self.spec, samples)
        self.assertEqual(result.devices[1].ops_per_ns[GEMM], Fraction(128, 15))
        self.assertEqual(result.devices[1].ops_per_ns["CUDA.fp32"], 4)
        self.assertEqual(result.devices[1].hbm_bytes_per_ns, 4)
        self.assertEqual(result.devices[0], self.spec.devices[0])

    def test_interleaved_samples_are_grouped_by_device_and_operation(self):
        samples = [
            n.Measurement("gpu1", GEMM, 24, 2),
            n.Measurement("gpu0", GEMM, 16, 2),
            n.Measurement("gpu1", "CUDA.fp32", 6, 2),
            n.Measurement("gpu0", GEMM, 32, 4),
        ]
        for order in (samples, samples[::-1]):
            result = self.backend.calibrate(self.spec, order)
            self.assertEqual(result.devices[0].ops_per_ns, {GEMM: 8, "CUDA.fp32": 4})
            self.assertEqual(result.devices[1].ops_per_ns, {GEMM: 12, "CUDA.fp32": 3})

    def test_repeated_observation_does_not_multiply_the_rate(self):
        sample = n.Measurement("gpu1", GEMM, 20, 7)
        once = self.backend.calibrate(self.spec, [sample])
        repeated = self.backend.calibrate(self.spec, [sample] * 4)
        self.assertEqual(once.devices[1].ops_per_ns[GEMM], Fraction(20, 7))
        self.assertEqual(repeated, once)


class CalibrationBoundary(CalibrationCase):
    def test_empty_sample_set_keeps_nominal_rates(self):
        self.assertEqual(self.backend.calibrate(self.spec, []), self.spec)

    def test_invalid_measurement_cannot_partially_update_the_specification(self):
        for units, elapsed in ((1, 0), (1, -1), (0, 1)):
            with self.subTest(units=units, elapsed=elapsed):
                samples = [
                    n.Measurement("gpu0", GEMM, 8, 1),
                    n.Measurement("gpu1", GEMM, units, elapsed),
                ]
                with self.assertRaises(ValueError):
                    self.backend.calibrate(self.spec, samples)
                self.assertEqual(self.spec, devices())
                retry = self.backend.calibrate(
                    self.spec, [n.Measurement("gpu1", GEMM, 9, 1)]
                )
                self.assertEqual(retry.devices[0].ops_per_ns[GEMM], 16)
                self.assertEqual(retry.devices[1].ops_per_ns[GEMM], 9)

    def test_unknown_device_or_operation_rejects_the_sample(self):
        for device, pipe in (("gpu2", GEMM), ("gpu0", "unknown")):
            sample = n.Measurement(device, pipe, 8, 1)
            with self.subTest(device=device, pipe=pipe), self.assertRaises(ValueError):
                self.backend.calibrate(self.spec, [sample])

    def test_ambiguous_device_or_dangling_link_is_rejected(self):
        card = self.spec.devices[0]
        sample = n.Measurement("gpu0", GEMM, 8, 1)
        for spec in (
            n.HardwareModel([card, card], []),
            n.HardwareModel([card], self.spec.links),
        ):
            with self.subTest(cards=len(spec.devices)), self.assertRaises(ValueError):
                self.backend.calibrate(spec, [sample])

    def test_rate_product_can_exceed_machine_integer_precision(self):
        sample = n.Measurement("gpu0", GEMM, 2**63 + 1, Fraction(1, 7))
        result = self.backend.calibrate(self.spec, [sample])
        self.assertEqual(result.devices[0].ops_per_ns[GEMM], 7 * (2**63 + 1))
