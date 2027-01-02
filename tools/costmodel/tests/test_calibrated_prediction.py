"""Follow measured prices from the real request to both TP ranks and their events."""

import unittest
from fractions import Fraction
from unittest.mock import patch

from costmodel import api
from costmodel import native as n

from tests.modules.scenarios import GEMM, devices


@unittest.skipUnless(
    all(hasattr(n, name) for name in ("_predict_real", "_cal", "_rank", "_search", "_sched", "_sim", "_eval")),
    "requires the real prediction backends",
)
class CalibratedPrediction(unittest.TestCase):
    def predict(self, samples, cache, difference):
        # Fast HBM makes the slower rank's GEMM rate observable in the step time.
        cards = [n.Device(d.device_id, "a", 4096, 1, d.ops_per_ns, 24) for d in devices().devices]
        spec = n.HardwareModel(cards, [
            n.Link("gpu0", "gpu1", "z", 4, Fraction(1, 3)),
            n.Link("gpu0", "gpu1", "a", 8, Fraction(25, 3) + difference),
            n.Link("gpu1", "gpu0", "down", 5, Fraction(2, 3)),
        ])
        returned, observed = [], []
        assemble = api._assemble

        def capture(*args):
            assembly = assemble(*args)
            observed.append(assembly.request.hardware)
            return assembly

        class Calibrator:
            def calibrate(self, machine, batch):
                result = n._cal().calibrate(machine, batch)
                returned.append(result)
                return result

        class Planner(n.ParallelPlanner):
            def search(self, models, workload, hardware, space):
                observed.append(hardware)
                return super().search(models, workload, hardware, space)

        class Compiler(n.DistributedCompiler):
            def compile(self, models, workload, hardware, candidate):
                observed.append(hardware)
                return super().compile(models, workload, hardware, candidate)

        with patch.object(api, "_assemble", capture):
            report = api._predict_real(
                "flow Net [x] -> [y] { [x] -> Linear<out:16,tp:column> -> AllGather<axis:feature> -> [y] }",
                {"inputs": {"x": {"shape": [1, 4, 8]}}, "training": {"targets": []}},
                specification=spec,
                measurements=samples,
                cache=cache,
                calibrator=Calibrator(),
                candidates=[n.ParallelCandidate(key, n.Mesh(tp=2)) for key in ("one", "two")],
                strategies=[n._sched()],
                backends={"planner": Planner(), "compiler": Compiler()},
            )
        self.assertEqual(report.calls["calibrate"], 1)
        self.assertEqual(len(returned), 1)
        self.assertIsNot(returned[0], spec)
        self.assertEqual(len(observed), 4)
        self.assertTrue(all(machine is returned[0] for machine in observed))
        self.assertEqual(spec.devices[1].ops_per_ns[GEMM], 16)
        self.assertEqual(len(report.graphs), 2)
        self.assertEqual(len(report.outcomes), 2)
        for graph, outcome in zip(report.graphs, report.outcomes):
            self.assertIs(graph.hardware, returned[0])
            self.assertIs(outcome.result.plan.graph, graph)
            self.assertEqual(outcome.result.status, n.Status.FEASIBLE)
            rate = 12 if samples else 16
            self.assertEqual(graph.hardware.devices[1].ops_per_ns[GEMM], rate)
            compute = [r.capacity for r in graph.resources if r.kind == n.ResourceKind.COMPUTE]
            self.assertEqual(compute, [16, rate])
        return report

    def test_nominal_and_measured_rates_change_both_steps(self):
        for cache in (True, False):
            for samples, step in (([], 161), ([n.Measurement("gpu1", GEMM, 48, 4)], 193)):
                report = self.predict(samples, cache, Fraction(1, 2**70))
                self.assertEqual([row.result.step_ns for row in report.outcomes], [Fraction(step, 3)] * 2)

    def test_directed_startup_and_service_on_each_endpoint(self):
        for sign in (1, 0, -1):
            difference = Fraction(sign, 2**70)
            report = self.predict([n.Measurement("gpu1", GEMM, 48, 4)], True, difference)
            up = ("z", 4, Fraction(1, 3)) if sign > 0 else ("a", 8, Fraction(25, 3) + difference)
            expected = [up, ("down", 5, Fraction(2, 3))]
            for graph, outcome in zip(report.graphs, report.outcomes):
                with self.subTest(difference=difference, candidate=graph.candidate_id):
                    self.check_endpoints(graph, outcome.result.timeline, expected)

    def check_endpoints(self, graph, timeline, expected):
        ranks = []
        # The slower rank launches the exchange after 512 operations at 12/ns.
        start = Fraction(512, 12)
        for i, phase in enumerate(graph.phases):
            profile = graph.profiles[phase.profile]
            for demand, resource in zip(profile.demands, phase.resources):
                if demand.kind != n.ResourceKind.LINK:
                    continue
                ranks.append(phase.rank)
                name, bandwidth, delay = expected[phase.rank]
                link = graph.resources[resource]
                self.assertEqual(link.key, f"4#link{len(name)}#{name}")
                self.assertEqual((link.capacity, demand.amount, profile.launch_ns), (bandwidth, 64, delay))
                join = start + delay
                events = [e for e in timeline if e.phase == i]
                self.assertEqual(
                    [(e.kind, e.at_ns) for e in events if e.kind in ("start", "launch_end")],
                    [("start", start), ("launch_end", join)],
                )
                self.assertEqual(
                    [(e.kind, e.at_ns, e.amount) for e in events
                     if e.resource == resource and e.kind in ("join", "leave")],
                    [("join", join, 64), ("leave", join + Fraction(64, bandwidth), 64)],
                )
        self.assertEqual(sorted(ranks), [0, 1])
