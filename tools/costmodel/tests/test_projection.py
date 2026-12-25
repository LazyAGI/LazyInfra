"""Independent results, window selection and capacity checks on the common path."""
from fractions import Fraction
from unittest.mock import patch
import unittest

from costmodel.evaluation.steady import WindowTracker
from costmodel.prediction import gain, predict
from costmodel.report import summary
from costmodel.simulation.run_record import Boundary
from costmodel.simulation.simulator import SimulationRun
from tests.test_traffic import f5


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.raw = f5()
        self.points = self.raw["catalogs"]["performance"]["points"]

    def estimate(self):
        return predict(self.raw, allow_static=True)

    def test_independent_gain_and_missing_results(self):
        base = self.estimate()
        self.points[0]["groups"] = [[4] * 30] * 3
        slower = self.estimate()
        self.assertEqual((base.evaluation.step_ns, slower.evaluation.step_ns), (7, 10))
        self.assertEqual(gain(slower, base), Fraction(3, 7))
        self.assertEqual(gain(base, slower), Fraction(-3, 10))
        self.points.pop(0)
        missing = self.estimate()
        self.assertIsNone(missing.evaluation.step_ns)
        self.assertIsNone(gain(missing, base))
        self.assertIsNone(gain(base, missing))

    def test_steady_cutoff_and_boundary_identity(self):
        for first in (27, 28, 33):
            tracker = WindowTracker()
            for i in range(30):
                state = dict(queue=min(i, first - 3))
                result = tracker.observe(Boundary(100*(i+1), i, 0, {}, state))
            if first == 27:
                self.assertEqual((result.first_cycle, result.attempts, result.start_ns, result.end_ns),
                                 (27, 3, 2700, 3000))
            else:
                self.assertEqual((result.status, result.reason), ("PENDING", "unstable"))

    def test_drained_and_steady_work(self):
        steady = self.estimate().evaluation
        self.raw["window"] = "drain"
        cold = self.estimate().evaluation
        self.assertEqual((len(cold.records[0].endpoints), len(steady.records[0].endpoints)), (1, 6))
        self.assertEqual(cold.metrics.tgs, steady.metrics.tgs)
        self.assertEqual(steady.metrics.duration_ns, 3 * cold.metrics.duration_ns)

    def test_capacity_boundary(self):
        self.raw["window"] = "drain"
        self.raw["hardware"]["devices"][0]["memory"] = 356
        exact = self.estimate()
        self.assertEqual(exact.status, "ESTIMATED")
        self.raw["task"]["constraints"] = dict(reserve_bytes=1)
        excess = self.estimate()
        self.assertEqual(excess.status, "OOM")
        self.assertIsNone(excess.evaluation.metrics)
        self.assertIsNone(gain(exact, excess))
        self.assertEqual(excess.evaluation.capacity[0, "device"].peak, 356)

    def test_budget_failure(self):
        self.raw["task"]["conditions"]["runtime"] = {"compact": True}
        for field in ("wall_seconds", "rss_bytes"):
            with patch.object(SimulationRun, field, 0):
                result = self.estimate()
            self.assertEqual(result.status, "PENDING")
            self.assertIsNone(result.evaluation.step_ns)
            self.assertIn("simulation_budget", [i.reason for i in result.evaluation.reasons])

    def test_reject_elapsed_inputs_and_unqualified_ranking(self):
        result = self.estimate()
        self.assertFalse(summary(result)["formal"])
        for field in ("target_wall_ms", "rank_ms", "start_ms", "baseline", "curves", "phases"):
            injected = dict(self.raw, **{field: [1, 2, 3]})
            self.assertEqual(predict(injected, allow_static=True).status, "INVALID_INPUT")
        self.assertEqual(result.evaluation.summary, self.estimate().evaluation.summary)
