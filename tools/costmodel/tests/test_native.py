"""CPU-only ABI, ownership and exact arithmetic regression checks."""
import gc
from fractions import Fraction
from math import ceil
import random
import sys
import threading
import time
import unittest

import numpy as np

import _lazyinfra_costmodel as native
from costmodel.common.contracts import Failure, InputError
from costmodel.common.units import ratio
from tests.native import probes


SEED = 4302


def vectors():
    limit = (1 << 63) - 1
    yield 0, (0, -7), (8, 12)
    yield 0.1, "-1.25e-12", Fraction(1, 3)
    yield limit, limit, limit
    yield (limit, limit - 1), (-limit, limit - 2), limit
    yield (-limit - 1, -1), (-1, -limit - 1), -limit - 1
    yield (1, 1 << 300), (1 << 300, 1), (0, 1 << 300)
    # Exact cancellation across a wide duration and a narrow resource rate.
    yield (41 << 70, 97), (97, 1 << 55), 0
    yield (-1 << 100, 37), (1 << 72, 37), -1
    yield (1 << 126, 57), (53, 1 << 62), limit
    yield ((1 << 127)-1, 3), (3, (1 << 127)-1), 0
    rng = random.Random(SEED)
    for index in range(10_000):
        bits = rng.choice((8, 16, 24, 32, 63, 64, 127, 128, 191, 256))

        def pair():
            num = rng.getrandbits(bits)
            return (num if rng.getrandbits(1) else -num, rng.getrandbits(bits) or 1)

        a, b, c = pair(), pair(), pair()
        if index % 5 == 0:
            a = (c[0] * a[1] + rng.choice((-1, 0, 1)), a[1])
        yield a, b, c


def oracle(args):
    a, b, c = (Fraction(*x) if isinstance(x, tuple) else ratio(x) for x in args)
    value = a * b + c
    expected = dict(a=a, b=b, c=c, mul_add=value, diff=a-b, ceil=ceil(a),
                    deadline=c + ceil(value))
    if b:
        expected["quotient"] = a / b
    return {key: (x.numerator, x.denominator) for key, x in expected.items()} | {
        "compare": (a > b) - (a < b)
    }


def handshake(fault):
    gate = probes.Handshake()
    token = probes.Cancellation()

    def respond():
        deadline = time.monotonic() + 6
        while not gate.entered:
            if time.monotonic() > deadline:
                return
            time.sleep(0.0001)
        if fault == "cancel":
            token.cancel()
        gate.acknowledge()

    worker = threading.Thread(target=respond)
    worker.start()
    try:
        result = gate.exercise(native.Column(b"abc", 3), token, fault)
    except RuntimeError as error:
        result = str(error)
    finally:
        worker.join()
    return result, (gate.entered, gate.answered, gate.returned), gate.gil_on_return


class NativeTests(unittest.TestCase):
    def test_exact(self):
        widest = wide_ops = 0
        for index, args in enumerate(vectors()):
            result = probes.calculate(*args)
            stats = result.pop("stats")
            widest = max(widest, stats["max_bits"])
            wide_ops += stats["wide_ops"]
            self.assertEqual(result, oracle(args), (index, args))
        self.assertGreater(widest, 128)
        self.assertGreater(wide_ops, 0)
        with self.assertRaisesRegex(ValueError, "zero denominator"):
            probes.calculate((1, 0), 1, 1)

    def test_immutable_range_and_output_owner(self):
        source = memoryview(bytes(range(16))).cast("I")
        column = native.Column(source, 2, offset=1)
        expected = source.tolist()[1:3]
        source.release()
        self.assertTrue(column.borrowed)
        self.assertEqual((column.copied_bytes, column.copy_ns), (0, 0))
        nested = native.Column(column, 2)
        self.assertTrue(nested.borrowed)
        output = memoryview(nested)
        del nested, column
        gc.collect()
        self.assertTrue(output.readonly)
        self.assertEqual(output.tolist(), expected)
        self.assertEqual(memoryview(native.Column(b"", 0)).tolist(), [])

    def test_normalized_copy(self):
        source = np.arange(12, dtype="uint32")
        other = source.astype(source.dtype.newbyteorder())
        for data in (memoryview(source).toreadonly(), source[::2], other[::-1], other):
            expected = list(data.tolist())
            column = native.Column(data, len(data))
            self.assertFalse(column.borrowed)
            self.assertEqual(column.copied_bytes, data.nbytes)
            self.assertGreaterEqual(column.copy_ns, 0)
            source.fill(31)
            other.fill(37)
            self.assertEqual(memoryview(column).tolist(), expected)
            source[:] = other[:] = np.arange(12)
        unaligned = memoryview(bytes(range(9)))[1:].cast("I")
        self.assertEqual(native.Column(unaligned, 2).copied_bytes, 8)

    def test_invalid_metadata_precedes_reads(self):
        before = native.column_stats()
        for kwargs, reason in (
            (dict(count=1, version=99), "version"),
            (dict(count=-1), "length"),
            (dict(count=3, offset=2), "length"),
            (dict(count=sys.maxsize, offset=1), "length"),
            (dict(count=0, offset=-1), "offset"),
            (dict(count=0, offset=5), "offset"),
        ):
            with self.assertRaises(InputError) as caught:
                native.Column(bytearray(4), **kwargs)
            self.assertEqual(caught.exception.failure.reason, reason)
        for invalid in (np.ones((2, 2), dtype="uint8"), np.ones(4, dtype="float32")):
            with self.assertRaises(InputError):
                native.Column(invalid, 4)
        bad_stride = np.lib.stride_tricks.as_strided(
            np.zeros(1, dtype="uint8"), shape=(3,), strides=(sys.maxsize,))
        with self.assertRaises(InputError) as caught:
            native.Column(bad_stride, 3)
        self.assertEqual(caught.exception.failure.reason, "range")
        self.assertEqual(before, native.column_stats())

    def test_owner_release(self):
        gc.collect()
        before = native.column_stats()
        source = bytes(range(32))
        refs = sys.getrefcount(source)
        for _ in range(10_000):
            borrowed = native.Column(source, 32)
            view = memoryview(borrowed)
            del borrowed, view
        gc.collect()
        self.assertEqual(sys.getrefcount(source), refs)
        self.assertEqual(native.column_stats(), before)

    def test_gil(self):
        gc.collect()
        before = native.column_stats()
        for fault, expected in (
            ("normal", sum(b"abc")),
            ("cancel", Failure("INCOMPLETE", "cancelled", "0", actual=0)),
            ("memory", Failure("INCOMPLETE", "host_memory", "SimulationRun")),
            ("internal", "native probe failure"),
        ):
            result, (entered, answered, returned), gil_on_return = handshake(fault)
            self.assertEqual(result, expected)
            self.assertTrue(gil_on_return)
            self.assertGreater(entered, 0)
            self.assertLessEqual(entered, answered)
            self.assertLessEqual(answered, returned)
            self.assertEqual(native.column_stats(), before)
