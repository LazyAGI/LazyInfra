import unittest
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

from costmodel import native as n
from costmodel.hardware import HardwareCalibrator, _real_hardware
from tests.modules.scenarios import GEMM, devices


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.spec = devices()
        self.cal = n._cal()

    def test_conflict_order_and_concurrent_retries(self):
        first = n.Measurement("gpu0", GEMM, 16, 2)
        other = n.Measurement("gpu1", GEMM, 32, 5)
        bad = n.Measurement("gpu0", GEMM, 32, 5)
        fixed = n.Measurement("gpu0", GEMM, 32, 4)

        def retry(reverse):
            order = slice(None, None, -1 if reverse else 1)
            with self.assertRaisesRegex(
                ValueError,
                r"measurements\[2\] gpu0 .* conflicts with measurements\[0\]",
            ):
                self.cal.calibrate(self.spec, [first, other, bad][order])
            return self.cal.calibrate(self.spec, [first, other, fixed][order])

        with ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(retry, [True, False] * 8):
                self.assertEqual(result.devices[0].ops_per_ns[GEMM], 8)
                self.assertEqual(result.devices[1].ops_per_ns[GEMM], Fraction(32, 5))
        self.assertEqual(self.spec, devices())

    def test_independent_result_and_mock_origin(self):
        self.assertIsInstance(self.cal, HardwareCalibrator)
        mock = n.HardwareModel(self.spec.devices, self.spec.links, mock=True)
        for spec in (self.spec, mock):
            for samples in ([], (), [n.Measurement("gpu0", GEMM, 32, 2)]):
                result = self.cal.calibrate(specification=spec, measurements=samples)
                self.assertIsNot(result, spec)
                self.assertEqual(result, spec)
        for hardware, spec in ((mock, None), (None, mock)):
            with self.assertRaises(ValueError):
                _real_hardware(hardware, spec, [], None)

    def test_device_specific_operations_and_shared_links(self):
        cards = [
            n.Device("a", None, 0, 1, {GEMM: 4}, 3),
            n.Device("b", "y", 8, 1, {}, 1),
        ]
        rate = Fraction(2**70 + 1, 17)
        links = [n.Link("a", "b", "a", rate, Fraction(i, 3)) for i in (1, 2, 3)]
        spec = n.HardwareModel(cards, links)
        elapsed = Fraction(2**131 + 1, 2**801 + 1)
        sample = n.Measurement("a", GEMM, 2**64 - 1, elapsed)
        result = self.cal.calibrate(spec, [sample])
        r = result.devices[0].ops_per_ns[GEMM]
        self.assertEqual(
            r.numerator * elapsed.numerator,
            sample.units * r.denominator * elapsed.denominator,
        )
        self.assertEqual(list(result.links), links)
        with self.assertRaisesRegex(ValueError, "unknown operation b"):
            self.cal.calibrate(spec, [n.Measurement("b", GEMM, 1, 1)])
        links[-1] = n.Link("a", "b", "a", Fraction(2**70, 17), 1)
        with self.assertRaisesRegex(ValueError, r"links\[2\] inconsistent bandwidth"):
            self.cal.calibrate(n.HardwareModel(cards, links), [])

    def test_invalid_specification_precedes_observations(self):
        card = self.spec.devices[0]
        with self.assertRaisesRegex(ValueError, "missing devices"):
            self.cal.calibrate(n.HardwareModel([], []), [])
        duplicate = n.HardwareModel([card, card], [])
        for samples in ([], [None]):
            with self.assertRaisesRegex(ValueError, r"devices\[1\] .*duplicate.*gpu0"):
                self.cal.calibrate(duplicate, samples)
        for field, invalid in (
            ("device_id", ""),
            ("sm_count", 0),
            ("ops_per_ns", {"": 1}),
            ("ops_per_ns", {GEMM: 0}),
            ("hbm_bytes_per_ns", -1),
        ):
            fields = {
                "device_id": "x",
                "nvlink_domain": None,
                "available_bytes": 0,
                "sm_count": 1,
                "ops_per_ns": {GEMM: 1},
                "hbm_bytes_per_ns": 1,
            }
            fields[field] = invalid
            spec = n.HardwareModel([card, n.Device(**fields)], [])
            error = self.assertRaisesRegex(ValueError, r"devices\[1\]")
            with self.subTest(field=field), error:
                self.cal.calibrate(spec, [])
        for link in (
            n.Link("unknown", "gpu1", "x", 1, 0),
            n.Link("gpu0", "unknown", "x", 1, 0),
            n.Link("gpu0", "gpu1", "", 1, 0),
            n.Link("gpu0", "gpu1", "x", 0, 0),
            n.Link("gpu0", "gpu1", "x", 1, -1),
        ):
            with self.assertRaisesRegex(ValueError, r"links\[0\]"):
                self.cal.calibrate(n.HardwareModel(self.spec.devices, [link]), [])

    def test_replacement_gets_one_snapshot_and_preserves_identity(self):
        sample = n.Measurement("gpu1", GEMM, 48, 4)
        reads = []
        calls = []

        class Samples(Sequence):
            def __len__(self):
                return 1

            def __getitem__(self, index):
                reads.append(index)
                return sample

        class Replacement:
            def calibrate(self, spec, batch):
                result = n._cal().calibrate(spec, batch)
                calls.append((spec, batch, result))
                return result

        actual = _real_hardware(None, self.spec, Samples(), Replacement())
        self.assertEqual(reads, [0])
        self.assertEqual(len(calls), 1)
        spec, batch, result = calls[0]
        self.assertIs(spec, self.spec)
        self.assertIsInstance(batch, tuple)
        self.assertIs(batch[0], sample)
        self.assertIs(actual, result)
        self.assertEqual(actual.devices[1].ops_per_ns[GEMM], 12)
        self.assertEqual(self.spec.devices[1].ops_per_ns[GEMM], 16)

    def test_invalid_replacements_and_unrepeatable_inputs(self):
        valid = n.Measurement("gpu0", GEMM, 4, 1)
        invalid = n.Measurement("gpu0", GEMM, 4, 0)
        calls = []

        class Replacement:
            def calibrate(self, spec, batch):
                calls.append(batch)
                return self.response

        replacement = Replacement()
        for backend in (None, replacement):
            stream = iter([valid, invalid])
            for _ in range(2):
                for samples in (stream, {}, "", b"", bytearray(), set(), [valid, None]):
                    with self.assertRaises(TypeError):
                        _real_hardware(None, self.spec, samples, backend)
                    self.assertIs(
                        _real_hardware(self.spec, None, samples, backend), self.spec
                    )
                with self.assertRaisesRegex(ValueError, r"measurements\[1\]"):
                    _real_hardware(None, self.spec, [valid, invalid], backend)
            self.assertIs(next(stream), valid)
        self.assertFalse(calls)
        for samples, response in (
            ([], self.spec),
            ([], None),
            ([valid], devices()),
            ([], n.HardwareModel(self.spec.devices, [])),
            ([], n.HardwareModel(self.spec.devices, self.spec.links, mock=True)),
        ):
            replacement.response = response
            with self.assertRaises(ValueError):
                _real_hardware(None, self.spec, samples, replacement)
        replacement.response = devices()
        actual = _real_hardware(None, self.spec, (), replacement)
        self.assertIs(actual, replacement.response)

    def test_host_limit_applies_before_copy_and_snapshot(self):
        class Large(Sequence):
            def __len__(self):
                return 8192

            def __getitem__(self, index):
                raise AssertionError("snapshot read before reservation")

        cards = [self.spec.devices[0]] * 8192
        limit, live, pending, _ = n._host_usage()
        quota = n._hold(limit - live - pending - 1024)
        try:
            with self.assertRaises(MemoryError):
                n.HardwareModel(cards, [])
            with self.assertRaises(MemoryError):
                n.Measurement("gpu0", GEMM, 1, Fraction(1, 2**32768))
            with self.assertRaises(MemoryError):
                self.cal.calibrate(self.spec, Large())
        finally:
            del quota
        self.assertEqual(n._host_usage()[1:3], (live, pending))
        self.assertEqual(self.cal.calibrate(self.spec, []), self.spec)
