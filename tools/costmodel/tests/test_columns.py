"""Regression cases for sealed base and schedule data, independent of solving."""
from array import array
import gc
from unittest import TestCase

import _lazyinfra_costmodel as native
from tests.native import probes


def fields(**data):
    return {key: native.Column(array("Q", values), len(values)) for key, values in data.items()}


def example(n=4):
    zeros = [0] * n
    return fields(rank=zeros, peer=zeros, profile=zeros, persistent=zeros, layer=zeros,
                  wave=zeros, block=zeros, node=zeros, profile_size=[17], profile_duration=[3],
                  profile_demand=[1], reads=zeros, offset=[0]*(n+1), parents=[])


class SealedRowsTests(TestCase):
    def test_empty_and_invalid(self):
        empty = native.seal_base(example(0))
        plan = native.bind_view(empty, fields(order=[], lane=[], tail=[]))
        self.assertEqual(len(plan), 0)
        self.assertEqual(empty.chunk("ends", 0, 1), bytes(4))
        self.assertEqual(empty.chunk("ends", 1, 1), b"")
        with self.assertRaises(IndexError):
            probes.parents(empty, 0)
        with self.assertRaises(ValueError):
            native.seal_base(example() | fields(offset=[0, 0, 2**32, 1, 1], parents=[0]))
        with self.assertRaises(ValueError):
            native.seal_base(example() | fields(profile=[0, 1, 0, 0]))
        with self.assertRaises(ValueError):
            native.seal_base(example() | fields(offset=[0, 0, 2, 2, 2], parents=[0, 0]))

    def test_preserve_read_order_and_sort_delivery(self):
        data = example() | fields(offset=[0, 0, 1, 2, 3], parents=[0, 0, 0],
                                  reads=[0, 1, 1, 0], sort_key=[0, 9, 2, 3])
        base = native.seal_base(data)
        self.assertEqual(probes.readers(base, 0), (1, 2))
        self.assertEqual(probes.parents(base, 3), (0,))
        self.assertEqual(base.layout()["delivery"]["size"], 3)
        self.assertEqual(list(memoryview(base.chunk("out_offset", 0, 5)).cast("I")),
                         list(memoryview(base.column("out_offset"))))
        self.assertEqual(array("I", base.chunk("ends", 0, 5)), array("I", [0, 2, 2, 2, 2]))
        self.assertEqual(array("I", base.chunk("uses", 0, 4)), array("I", [1, 2]))
        self.assertEqual(array("Q", base.chunk("released", 0, 4)), array("Q", [17, 34, 34, 17]))
        sentinel = 2**64-1
        view = native.bind_view(base, fields(order=[0, 1, 2, 3], lane=[0, 0, 1, 1],
                                            tail=[sentinel, 0, sentinel, 2],
                                            gate_offset=[0, 0, 1, 2, 5], gate_parent=[0, 1, 1, 2, 1]))
        self.assertEqual(probes.successors(view, 0), (2, 3, 1))
        self.assertEqual(probes.successors(view, 1), (2, 3))
        self.assertEqual(probes.successors(view, 2), (3,))
        self.assertEqual(view.predecessors(1), (0,))
        self.assertEqual(view.predecessors(3), (0, 1, 2))
        self.assertEqual(view.sync_count(0, False), 2)
        self.assertEqual(view.sync_count(0, True), 4)
        self.assertEqual(view.sync_at(0, True, 2), (3, 0))
        self.assertEqual(probes.sync_cost(view, 3, [1, 2, 3, 4]), [4, 8, 0])
        with self.assertRaises(OverflowError):
            probes.sync_cost(view, 3, [1, sentinel, 3, 4])
        self.assertEqual(array("i", view.chunk("tail", 0, 4)), array("i", [-1, 0, -1, 2]))
        lane = memoryview(view.column("lane"))
        self.assertTrue(native.Column(lane, len(lane)).borrowed)
        del base, view, data
        gc.collect()
        self.assertTrue(lane.readonly)
        self.assertEqual(lane.tolist(), [0, 0, 1, 1])

    def test_promotions_and_wire_ranges(self):
        base = native.seal_base(example() | fields(wave=[0, 255, 256, 32768], layer=[0, 0, 0, 255],
                                                   node=[0, 65535, 65536, 2**32-1],
                                                   rank=[0, 2**32, 0, 1], allowed=[2**64-1, 2, 1, 0],
                                                   group=[2**32-1, 7, 0, 1]))
        for key, width in (("layer", 1), ("wave", 2), ("node", 4), ("rank", 8)):
            self.assertEqual(base.layout()[key]["width"], width)
        self.assertEqual(array("i", base.chunk("group", 0, 4)), array("i", [-1, 7, 0, 1]))
        self.assertEqual(array("Q", base.chunk("allowed", 0, 1))[0], 2**64-1)
        with self.assertRaises(OverflowError):
            base.chunk("rank", 0, 4)
        n = 257
        large = native.seal_base(example(n) | fields(offset=[0, *range(n)], parents=[0]*(n-1),
                                                      reads=[0]+[1]*(n-1)))
        self.assertEqual(large.layout()["read_count"]["width"], 2)
        self.assertEqual(len(probes.readers(large, 0)), n-1)
        # Row 255 is valid, so the missing-tail marker must use a wider input.
        compact = fields(order=range(n), lane=[0]*n)
        compact["tail"] = native.Column(bytes([255])*n, n)
        with self.assertRaisesRegex(ValueError, "sentinel"):
            native.bind_view(large, compact)
        compact["tail"] = native.Column(array("H", [65535])*n, n)
        self.assertEqual(native.bind_view(large, compact).predecessors(255), (0,))

    def test_budget_failure_keeps_base_and_retries(self):
        data = example(1)
        failed = native.seal_base(data, limit=1)
        self.assertEqual((failed.status, failed.reason, failed.location, failed.actual),
                         ("INCOMPLETE", "host_memory", "columns.input", 1))
        self.assertGreater(failed.required, failed.actual)
        base = native.seal_base(data)
        args = fields(order=[0], lane=[0], tail=[2**64-1])
        previous = native.bind_view(base, args)
        failure = native.bind_view(base, args, pending=1_024_000_000)
        self.assertEqual(failure.reason, "host_memory")
        self.assertEqual(previous.predecessors(0), ())
        self.assertEqual(previous.chunk("lane", 0, 1), native.bind_view(base, args).chunk("lane", 0, 1))
        with self.assertRaises(ValueError):
            native.bind_view(base, args | fields(tail=[9]))
        with self.assertRaises(ValueError):
            native.bind_view(base, args | fields(recorded=[1], wait=[0]))
