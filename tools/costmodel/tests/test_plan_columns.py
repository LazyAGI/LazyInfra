from array import array
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from costmodel.common.contracts import Failure, dumps, loads
from costmodel.planning.archive import BLOCK, load_schedule, save_schedule
from costmodel.planning.columns import MemoryLimit, RowBatch, column, memory_budget, native
from costmodel.planning.executable import PlanVerifier, StreamBinder
from costmodel.planning.ir import DependencyBuilder
from tests.native import probes
from tests.test_traffic import bind_probe, emit


class PlanColumnTests(TestCase):
    def setUp(self):
        builder = DependencyBuilder()
        a = emit(builder, "a", 0, 1)
        b = emit(builder, "b", 1, 2, after=(a,))
        emit(builder, "c", 1, 2, after=(a, b))
        self.plan = bind_probe(builder)

    def test_independent_proof_and_rebind(self):
        plan = self.plan
        handle = plan.native
        self.assertEqual(handle.predecessors(2), (0, 1))
        self.assertEqual(handle.sync_count(0, True), 2)
        self.assertEqual(handle.sync_count(0, False), 1)
        self.assertEqual(tuple(memoryview(handle.column("prev"))), (0, 0, 2))
        program = replace(plan.ranks[0], waits=())
        forged = replace(plan, ranks={0: program})
        object.__setattr__(forged, "_verified", id(forged))
        self.assertEqual(PlanVerifier().checkExecutable(forged).reason, "missing_wait")
        checked = PlanVerifier().checkExecutable(loads(dumps(plan)))
        self.assertEqual(checked, plan)
        self.assertEqual(checked.native.predecessors(2), (0, 1))

    def test_repeated_reads_preserve_ports_and_share_completion(self):
        rows = RowBatch()
        rows.append(0, 0, 0, 0, 0, 0, 0, 0, (), ())
        rows.append(0, 0, 0, 0, 0, 0, 0, 1, (0, 0), ())
        base = rows.seal([{"size": 4}], [(1, 0)]).handle
        self.assertEqual(probes.parents(base, 1), (0, 0))
        self.assertEqual(probes.readers(base, 0), (1, 1))
        self.assertEqual(array("Q", base.chunk("released", 0, 2)).tolist(), [4, 12])
        plan = native.bind_view(base, dict(order=column([0, 1], "I"), lane=column([0, 1], "B"),
                                           tail=column([255, 255], "B")))
        self.assertEqual(plan.predecessors(1), (0,))
        self.assertEqual(probes.successors(plan, 0), (1,))
        self.assertEqual(plan.sync_count(0, True), 1)

    def test_budget_retry(self):
        plan = self.plan
        with memory_budget(1):
            result = StreamBinder().bind(plan.base, plan.schedule)
        self.assertIsInstance(result, Failure)
        self.assertEqual((result.status, result.reason), ("INCOMPLETE", "host_memory"))
        self.assertGreater(result.required, result.actual)
        self.assertEqual(StreamBinder().bind(plan.base, plan.schedule), plan)

    def test_schedule_blocks(self):
        with TemporaryDirectory() as temp:
            for n in (0, 1, 2, BLOCK-1, BLOCK, BLOCK+1, 3*BLOCK+2):
                archive = Path(temp)/str(n)
                lock = replace(self.plan.schedule, order=bytes(n), lanes=b"\xff\x00"*n)
                with memory_budget(1), self.assertRaises(MemoryLimit):
                    save_schedule(archive, lock)
                self.assertFalse(archive.exists())
                save_schedule(archive, lock)
                self.assertEqual(archive.read_bytes(), dumps(lock).encode())
                self.assertEqual(load_schedule(archive), lock)
                with self.assertRaises(FileExistsError):
                    save_schedule(archive, self.plan.schedule)
                self.assertEqual(load_schedule(archive), lock)
