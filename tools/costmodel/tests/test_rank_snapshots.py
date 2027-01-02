"""Check the lifetime of model snapshots received by Python backends."""

import unittest

from costmodel import CostModel, native as n
from tests.modules.scenarios import devices
from tests.test_predict import request


class ModelSnapshots(unittest.TestCase):
    def test_readonly_after_callback_and_distinct_from_build_many(self):
        snapshots = []

        class Planner(n.ParallelPlanner):
            def search(self, graphs, workload, hardware, space):
                snapshots.append(graphs)
                return super().search(graphs, workload, hardware, space)

        class Compiler(n.DistributedCompiler):
            def compile(self, graphs, workload, hardware, candidate):
                snapshots.append(graphs)
                return super().compile(graphs, workload, hardware, candidate)

        r = request(candidates=[n.Mesh(), n.Mesh()])
        result = CostModel.mock(planner=Planner(), compiler=Compiler()).predict(r)
        self.assertEqual(len(snapshots), 3)
        self.assertIs(result.graphs[0].static_ir, result.graphs[1].static_ir)
        machine = devices()
        c = n.ParallelCandidate("fresh", n.Mesh(), ["gpu0"], replica_by_microbatch=[0])
        for models in snapshots:
            self.assertIs(models.models[0], result.models[0])
            self.assertEqual(list(models.by_microbatch), [0])
            if hasattr(n, "_rank"):
                with self.assertRaisesRegex(ValueError, "snapshot"):
                    n._rank().compile(models, r.workload, machine, c)
            if hasattr(n, "_search"):
                with self.assertRaisesRegex(ValueError, "snapshot"):
                    n._search().search(models, r.workload, machine, [c])
        fresh = n.build_many(r)
        if hasattr(n, "_rank"):
            graph = n._rank().compile(fresh, r.workload, machine, c)
            self.assertFalse(graph.mock)
            self.assertGreater(graph.phase_count, 0)
        if hasattr(n, "_search"):
            row, = n._search().search(fresh, r.workload, machine, [c])
            self.assertFalse(row.rejection)
