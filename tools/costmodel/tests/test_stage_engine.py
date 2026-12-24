"""Cross-rank waits, lane ordering and optional graph reduction."""
import unittest

from costmodel.baseline.stage_engine import simulate


class StageEngineTests(unittest.TestCase):
    def setUp(self):
        self.curves = {"matmul": [(1, 3), (3, 11)], "p2p": [(1, 0.9), (1, 1.1)]}
        self.tasks = [
            dict(id="recv_work", rank=1, service="matmul", work=1),
            dict(id="transfer", rank=1, lane=1, parents=["src"], service="p2p", work=2),
            dict(id="src", rank=0, service="matmul", work=2),
            dict(id="join", rank=1, parents=["transfer"], duration_ms=5),
            dict(id="peer", rank=2, duration_ms=6),
            dict(id="barrier", rank=2, parents=["join"], duration_ms=0),
            dict(id="tail", rank=2, duration_ms=2),
        ]

    def test_original_simulate_entry(self):
        from costmodel import stage_engine

        self.assertIs(stage_engine.simulate, simulate)

    def test_three_rank_critical_path(self):
        direct = simulate("probe", "three ranks", self.curves, self.tasks, sparse=False)
        # 7 ms of compute, 2 ms of transfer, a 5 ms join, then a 2 ms tail.
        self.assertEqual(direct["endpoint_ms"], 16)
        self.assertEqual(direct["critical_path"], ["src", "transfer", "join", "barrier", "tail"])
        self.assertEqual(direct["coverage"], dict(exact=1, interpolated=1, extrapolated=1, fixed=4))
        self.assertEqual(direct["cross_edges"], 2)
        self.assertEqual(direct["d08_services"], 3)
        self.assertEqual(direct["strict"]["matmul"]["status"], "PENDING")
        self.assertFalse(direct["formal"])

        independent = [dict(task, parents=[]) if task["id"] in ("transfer", "barrier") else task
                       for task in self.tasks]
        detached = simulate("probe", "independent", self.curves, independent)
        self.assertEqual(detached["cross_edges"], 0)
        self.assertEqual(detached["endpoint_ms"], 8)
        slower = simulate("probe", "slower transfer", dict(self.curves, p2p=[(1, 2)]), self.tasks)
        self.assertEqual(slower["endpoint_ms"], 18)

    def test_reduced_graph_preserves_full_schedule(self):
        chain = [dict(id=f"work{i}", rank=0, duration_ms=1) for i in range(100)]
        tasks = chain + self.tasks
        full = simulate("probe", "long", self.curves, tasks, sparse=False)
        reduced = simulate("probe", "long", self.curves, tasks)
        self.assertTrue(reduced["sparse"])
        self.assertLess(reduced["d08_nodes"], full["d08_nodes"])
        self.assertEqual(reduced["endpoint_ms"], 116)
        for key in ("critical_path", "starts_ms", "ends_ms", "graph_sha256"):
            self.assertEqual(reduced[key], full[key])

    def test_reject_invalid_tasks(self):
        for mutation in (dict(parents=["join"]), dict(parents=["missing"]), dict(work=-1),
                         dict(id="join"), dict(duration_ms=5), dict(service="unknown")):
            tasks = [dict(self.tasks[0], **mutation), *self.tasks[1:]]
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                simulate("probe", "invalid", self.curves, tasks)
