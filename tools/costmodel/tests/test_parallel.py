"""Fixed locks, adaptive feedback and the durable scheduling boundary."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from costmodel.common.contracts import Failure, Incompatible
from costmodel.model.graph import WorkDomain
from costmodel.planning.archive import save_schedule
from costmodel.planning.columns import COLUMN_BYTES, MemoryLimit, memory_budget, native
from costmodel.planning.lowering import CostExpr
from costmodel.planning.mesh import Index, Mesh, split_positions
from costmodel.prediction import CostModel
from costmodel.search import transactions
from costmodel.search.search import SearchSession
from costmodel.search.transactions import ResultStore
from tests.test_traffic import f5


class PartitionTests(TestCase):
    def test_wave_capacity_and_competing_lengths(self):
        groups = [dict(members=[0, 1], quota=1), dict(members=[2], quota=1, max_length=1)]
        visible = [dict(length=1, work=dict(F=4)), dict(length=2, work=dict(F=2, H=0))]
        cfg = dict(C=3, G=2, waves=[groups], peaks=[[{}, dict(F=2), dict(F=2)]], visible=visible)
        mesh = Mesh.build(cfg)
        self.assertEqual([(s.samples, s.durations) for s in mesh.slots], [((1,), (1,)), ((0,), (2,))])
        self.assertIs(mesh.slot(1, 0), mesh.slots[0])
        for layout in (mesh, Mesh.build(dict(M=2))):
            for wave in (-1, False, layout.dims["M"]):
                with self.assertRaisesRegex(Incompatible, "bounds"):
                    layout.slot(0, wave)
        groups[0]["max_length"] = 1
        with self.assertRaisesRegex(Incompatible, "no_slot"):
            Mesh.build(cfg)

    def test_local_indices_and_expert_rows(self):
        self.assertTrue(Index.full(7).covers(split_positions(8, 3, 0, "interleaved")))
        self.assertEqual(tuple(split_positions(5, 2, 0, "stagger", -1)), (4, 0, 1))
        expr = CostExpr("GroupedMatmul", WorkDomain(dict(rows=(3, 2), k=2, n=3)), emission=dict(tile=4))
        cost = expr.evaluate()
        self.assertEqual((cost.effective.flops, cost.executed.flops), (60, 96))
        with self.assertRaisesRegex(Incompatible, "shape"):
            replace(expr, emission=dict(dims=dict(rows=(2, 3)))).evaluate()


class IndependentSchedules(TestCase):
    @classmethod
    def setUpClass(cls):
        raw = f5()
        raw["task"]["conditions"]["simulation"] = {"mode": "drain"}
        cls.prepared = CostModel().prepare(raw["task"], raw["hardware"], raw["catalogs"])
        cls.args = cls.prepared, {"training": {}}, {"candidates": 3}
        baseline = SearchSession(*cls.args).run()
        cls.keys = baseline.coverage["proposals"]
        cls.locks = tuple(baseline.plans[key].schedule for key in cls.keys[:2])

    def open(self):
        return ResultStore(None, SearchSession(*self.args, schedules=self.locks, continue_search=True))

    def test_wait_for_both_reports(self):
        with self.open() as store:
            a, b = store.claim_batch()
            active = store.session.active
            self.assertIs(active[a.key].plan.base, active[b.key].plan.base)
            early = store.session.evaluate(active[b.key])
            self.assertEqual(store.commit(b, early), "BUFFERED")
            self.assertEqual(store.claim_batch(), ())
            self.assertEqual(store.settled, [])
            self.assertEqual(store.commit(a, store.session.evaluate(active[a.key])), "COMMITTED")
            self.assertEqual(store.settled, [a.key, b.key])
            self.assertEqual(store.run().coverage["proposals"], self.keys)

    def test_ordinary_fixed_group_budget(self):
        original = native.admit

        def occupied(point, growth, **options):
            return original(point, growth + COLUMN_BYTES, **options)

        with TemporaryDirectory() as directory, patch.object(native, "admit", occupied):
            path = Path(directory) / "lock"
            save_schedule(path, self.locks[1])
            session = SearchSession(*self.args, schedules=(self.locks[0], path))
            with ResultStore(None, session) as store:
                first, second = store.claim_batch()
                for lease in (first, second):
                    plan = session.active[lease.key].plan
                    item = transactions.capacity(self.prepared, plan)
                    with memory_budget(COLUMN_BYTES), self.assertRaises(MemoryLimit):
                        transactions.reserve("parallel.dispatch", [item])
                    with self.assertRaises(MemoryLimit):
                        transactions.reserve("parallel.dispatch", [item, replace(item, ordinary=False)])

    def test_dispute_rewinds_successors(self):
        with self.open() as store:
            a, b = store.claim_batch()
            first = store.session.evaluate(store.session.active[a.key])
            store.commit(a, first)
            store.commit(b, store.session.evaluate(store.session.active[b.key]))
            changed = replace(first, metrics=replace(first.metrics, step_ns=first.step_ns + 1))
            self.assertEqual(store.commit(a, changed), "CONFLICT")
            self.assertIsNone(store.run().best_key)
            self.assertEqual(store.settled, [])
            store.retry_conflict(a.key)
            self.assertEqual(store.run(workers=2).coverage["proposals"], self.keys)
            self.assertEqual(store.settled, list(self.keys))
            self.assertEqual(store.commit(a, first), "STALE")

    def test_guard_refuses_before_dispatch(self):
        original = transactions.reserve

        def deny(point, active, extra=0):
            if point == "parallel.dispatch":
                raise MemoryLimit(Failure("INCOMPLETE", "host_memory", point))
            return original(point, active, extra)

        with self.open() as store:
            with patch.object(transactions, "reserve", deny), self.assertRaises(MemoryLimit):
                store.run(workers=2)
            self.assertEqual(store.settled, [])
            self.assertFalse(store.buffer)
            self.assertEqual(store.run(workers=1).coverage["proposals"], self.keys)
