"""Cross-rank critical paths and dependency failures through the common simulator."""
import unittest

from costmodel.common.contracts import Incompatible
from costmodel.evaluation.exposure import critical_path
from costmodel.hardware.performance import stages
from costmodel.planning.exchange import ordered
from costmodel.planning.ir import DependencyBuilder
from tests.test_traffic import emit, execute, machine


class StageEngineTests(unittest.TestCase):
    def run_graph(self, *, detached=False, payload=8640, prefix=0, rival=25920, compact=False):
        builder = DependencyBuilder()

        def op(name, rank, size, *parents, lane=0):
            work = dict(name=name, flops=0, bytes=size, dtype="bf16")
            specs = stages(rank, (work,), dict(pp=3, world_size=3), dict(gpu="H200")) if size else ()
            return emit(builder, name, lane, None, rank, services=specs, after=parents)

        prior = None
        for i in range(prefix):
            prior = op(f"work{i}", 0, 4320, prior)
        source = op("src", 0, 30240, prior)
        local = op("recv_work", 1, 12960)
        transfer = op("transfer", 1, payload, None if detached else source, lane=1)
        join = op("join", 1, 21600, transfer, local)
        peer = op("peer", 2, rival)
        barrier = op("barrier", 2, 0, None if detached else join, peer)
        op("tail", 2, 8640, barrier)
        return execute(builder, machine=machine(3), compact=compact)

    def test_three_rank_critical_path(self):
        for rival, expected, path in ((25920, 16, ["src", "transfer", "join", "barrier", "tail"]),
                                      (73440, 19, ["peer", "barrier", "tail"])):
            record = self.run_graph(rival=rival)
            self.assertIsNone(record.failure)
            self.assertEqual(record.time_ns, expected)
            self.assertEqual([c.instance.instruction.operation for c in critical_path(record)], path)
        self.assertEqual(self.run_graph(payload=17280).time_ns, 18)
        self.assertEqual(self.run_graph(detached=True).time_ns, 10)

    def test_compressed_progress_preserves_full_schedule(self):
        compact = self.run_graph(prefix=100, compact=True)
        full = self.run_graph(prefix=100)
        self.assertEqual(compact.stats, full.stats)
        self.assertEqual(compact.signals, full.signals)
        self.assertEqual(compact.peaks, full.peaks)
        self.assertEqual(compact.boundaries, full.boundaries)
        self.assertLess(len(compact.changes), len(full.changes))
        self.assertEqual(compact.time_ns, 116)
        self.assertEqual([c.time_ns for c in compact.select("finish")][-1], 116)
        self.assertEqual(len(compact.select("service")), 106)

    def test_reject_invalid_tasks(self):
        with self.assertRaises(Incompatible):
            ordered({"src": ["transfer"], "transfer": ["src"]})
        self.assertEqual(self.run_graph(payload=-1).failure.status, "INVALID_INPUT")
