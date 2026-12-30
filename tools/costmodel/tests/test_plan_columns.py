from array import array
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from costmodel.common.contracts import Failure, dumps, loads
from costmodel.planning.archive import BLOCK, load_schedule, save_schedule
from costmodel.planning.columns import MemoryLimit, RowBatch, column, memory_budget, native
from costmodel.planning.compiler import CostModel, PlanCompiler
from costmodel.planning.executable import PlanVerifier, StreamBinder
from costmodel.planning.ir import DependencyBuilder
from costmodel.planning.projection import Items, ordinals
from tests.native import probes
from tests.test_traffic import bind_probe, emit, f5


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

    def test_verified_row_identity(self):
        base = self.plan.base
        c = base.columns
        self.assertEqual(dict(c.index), {k: i for i,k in enumerate(base.order)})
        self.assertEqual(base.order, Items(c.handle, ordinals(range(3))))
        self.assertTrue(c.parents.readonly and c.offset.readonly)
        self.assertEqual(tuple(c.readers(0)), ())  # Control edges do not consume data ports.
        rank = base.ranks[0]
        repeated = replace(rank, instructions=(*rank.instructions, rank.instructions[0]))
        self.assertEqual(replace(base, ranks={0: repeated}).verified.reason, "coverage")

    def test_requirements_respect_satisfied_locks(self):
        raw = f5()
        selected = {3: ("single-Linear", 1), 6: ("single-Loss", 1)}
        raw["catalogs"]["kernels"][0]["requires"] = {"implementations": selected}
        prepared = CostModel().prepare(raw["task"], raw["hardware"], raw["catalogs"])
        compiler = PlanCompiler(prepared)
        config = dict(implementations={3: selected[3]}, locked={"implementations": [3]})
        preview = compiler.preview(prepared.graph, config)
        self.assertTrue(preview.complete)
        self.assertEqual(preview.sharded.mesh.config["implementations"], selected)
        config["locked"]["implementations"].append(6)
        self.assertEqual(compiler.preview(prepared.graph, config).reason, "conflict")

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

    def test_batch_retry_and_export(self):
        rows = RowBatch()
        rows.append(0, 0, 0, 0, 0, 0, 0, 0, (), ())
        with self.assertRaises(IndexError):
            rows.append(0, 0, 0, 0, 0, 0, 0, 1, (0, 99), ())
        with self.assertRaises(OverflowError):
            rows.append(0, 0, 0, 0, 0, 0, 0, 1, (0,), (-1,))
        self.assertEqual(rows.users, bytes(1))
        profiles = [{"size": 1}]
        with patch("costmodel.planning.extension.annotations", side_effect=MemoryError), self.assertRaises(MemoryError):
            rows.seal(profiles, [(2, 1)])
        data = rows.seal(profiles, iter([(2, 1)]))
        with memory_budget(1), self.assertRaises(MemoryLimit):
            data["rank"]
        self.assertEqual(array("Q", data["duration"][1]).tolist(), [2])

    def test_multiqueue_sync_and_invalid_streams(self):
        from tests.test_columns import example, fields
        base = native.seal_base(example() | fields(rank=[0, 1, 0, 1], offset=[0, 0, 0, 1, 3], parents=[1, 0, 2]))
        end = 2**64-1
        plan = fields(order=[1, 0, 2, 3], lane=[0]*4, tail=[end, end, 0, 1],
                      thread=[0, 1, 1, 0], issuer=[8, 9, 9, 8])
        for positions in (True, False):
            view = native.bind_view(base, plan, positions=positions)
            self.assertEqual(view.sync_at(0, True, 0), (2, 1))
            self.assertEqual(view.sync_at(1, True, 1), (3, 2))
        for bad in (dict(tail=[2, end, 0, 1]), dict(issuer=[8, 8, 9, 8]), dict(issuer=[8]*4),
                    dict(rank_owner=[8, 9]), dict(host_offset=[0, 1, 1, 1, 1], host_parent=[0])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                native.bind_view(base, plan | fields(**bad))

    def test_schedule_blocks(self):
        with TemporaryDirectory() as temp:
            lock = replace(self.plan.schedule, policy={"bytes": "YQ==", "key": ("bytes", "plain")})
            archive = Path(temp) / "strings"
            save_schedule(archive, lock)
            self.assertEqual(load_schedule(archive), lock)
            archive.write_bytes(archive.read_bytes().replace(b'"YQ=="', b'["bytes",-1]'))
            with self.assertRaises(ValueError):
                load_schedule(archive)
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
