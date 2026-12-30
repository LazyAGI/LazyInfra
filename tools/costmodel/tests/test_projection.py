"""Independent results, window selection and capacity checks on the common path."""
from dataclasses import replace
from fractions import Fraction
from unittest.mock import mock_open, patch

from costmodel.common.contracts import dumps, loads, sort_key
from costmodel.evaluation.steady import WindowTracker
from costmodel.prediction import gain, predict
from costmodel.report import readable, summary
from costmodel.simulation import simulator
from costmodel.simulation.memory import MemoryRequest, PoolPolicy
from costmodel.simulation.run_record import Boundary
from costmodel.simulation.simulator import RunBudget
from tests import FieldChecks
from tests.memory_fixture import MemoryPool
from tests.test_traffic import f5


class ProjectionTests(FieldChecks):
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
                self.assertFields(result, first_cycle=27, attempts=3, start_ns=2700, end_ns=3000)
            else:
                self.assertEqual((result.status, result.reason), ("PENDING", "unstable"))

    def test_drained_and_steady_work(self):
        steady = self.estimate().evaluation
        self.raw["window"] = "drain"
        cold = self.estimate().evaluation
        self.assertEqual((len(cold.records[0].endpoints), len(steady.records[0].endpoints)), (1, 6))
        self.assertEqual(cold.metrics.tgs, steady.metrics.tgs)
        self.assertEqual(steady.metrics.duration_ns, 3 * cold.metrics.duration_ns)

    def test_pool_names_survive_equal_keys_in_prior_snapshots(self):
        MemoryPool(5).reserve(MemoryRequest(1))
        variants = (False, 0, 0.0, -0.0)
        for name in (*variants, *(("alias", (value,)) for value in variants)):
            pool = MemoryPool(5, pools={name: PoolPolicy(ideal=True)})
            key, = pool.reserve(MemoryRequest(1, pool=name)).allocations
            snapshot = pool.peak_snapshot
            for state in (snapshot, loads(dumps(snapshot))):
                self.assertEqual(dumps(tuple(state.pools)), dumps((name,)))
                self.assertEqual(dumps(tuple(state.blocks)), dumps((key,)))
                self.assertEqual(dumps(state.blocks[key].allocation.pool), dumps(name))

    def test_snapshot_delayed_readers_survive_page_updates(self):
        pool = MemoryPool(48, pools={name: PoolPolicy(ideal=True) for name in ("b", "a")})
        held = []
        for index in range(40):
            request = MemoryRequest(1, pool="ab"[index % 2], accesses=(index,))
            key, = pool.reserve(request).allocations
            held.append(key)
        before = pool.snapshot()
        for key in held[::3]:
            pool.release(key)
        during = pool.snapshot()
        delayed = tuple(sorted(held[::3], key=sort_key))
        self.assertEqual((before.delayed, during.delayed), ((), delayed))
        wire = dumps(during)
        for index, key in enumerate(held):
            if index % 3:
                pool.release(key)
            self.assertTrue(pool.release(key, access=index))
            self.assertTrue(before.blocks[key].owner)
            self.assertEqual(during.blocks[key].owner, bool(index % 3))
        self.assertFalse(pool.blocks)
        self.assertEqual(during.delayed, delayed)
        self.assertEqual(dumps(during), wire)
        self.assertEqual(loads(wire), during)
        explicit = replace(during, delayed=delayed[::-1])
        self.assertEqual(loads(dumps(explicit)).delayed, delayed[::-1])

    def test_capacity_boundary(self):
        self.raw["window"] = "drain"
        self.raw["hardware"]["devices"][0]["memory"] = 352
        exact = self.estimate()
        self.assertEqual(exact.status, "ESTIMATED")
        capacity = exact.evaluation.capacity[0, "device"]
        self.assertTrue(capacity.snapshot.delayed)
        self.assertEqual(readable(capacity), readable(loads(dumps(capacity))))
        self.assertEqual(readable(capacity)["snapshot"]["delayed"], readable(capacity.snapshot.delayed))
        self.raw["task"]["constraints"] = dict(reserve_bytes=1)
        excess = self.estimate()
        self.assertEqual(excess.status, "OOM")
        self.assertIsNone(excess.evaluation.metrics)
        self.assertIsNone(gain(exact, excess))
        self.assertEqual(excess.evaluation.capacity[0, "device"].peak, 352)

    def test_budget_failure(self):
        self.raw["task"]["conditions"]["runtime"] = {"compact": True}
        for field in ("wall_seconds", "rss_bytes"):
            with patch.object(RunBudget, field, 0):
                result = self.estimate()
            self.assertEqual(result.status, "PENDING")
            self.assertIsNone(result.evaluation.step_ns)
            self.assertIn("simulation_budget", [i.reason for i in result.evaluation.reasons])

    def test_budget_distinguishes_live_and_historical_memory(self):
        self.raw["task"]["conditions"]["runtime"] = {"compact": True}
        self.raw["budget"] = {"candidates": 1}
        cap = RunBudget.rss_bytes
        with patch.object(simulator, "_peak_rss", return_value=cap+10) as peak, \
                patch.object(simulator, "_current_rss", return_value=cap) as current:
            self.assertEqual(self.estimate().evaluation.step_ns, 7)
            for value in (cap+1, None, 0):
                current.return_value = value
                self.assertIn("simulation_budget", [r.reason for r in self.estimate().evaluation.reasons])
            current.side_effect = OSError("unavailable")
            self.assertIsNone(self.estimate().evaluation.step_ns)
            current.reset_mock()
            peak.side_effect = [cap+10, cap+11]
            self.assertIsNone(self.estimate().evaluation.step_ns)
            current.assert_not_called()
            peak.side_effect = [cap-1, cap, cap+1]
            self.assertIsNone(self.estimate().evaluation.step_ns)
            current.assert_not_called()

    def test_process_rss_units(self):
        with patch.object(simulator, "sys") as system, patch.object(simulator, "resource") as usage:
            usage.getrusage.return_value.ru_maxrss = 4096
            system.platform = "darwin"
            self.assertEqual(simulator._peak_rss(), 4096)
            system.platform = "linux"
            self.assertEqual(simulator._peak_rss(), 4096*1024)
            with patch("builtins.open", mock_open(read_data=b"183 17 5")), patch("os.sysconf", return_value=16384):
                self.assertEqual(simulator._current_rss(), 17*16384)

    def test_reject_elapsed_inputs_and_unqualified_ranking(self):
        result = self.estimate()
        self.assertFalse(summary(result)["formal"])
        for field in ("target_wall_ms", "rank_ms", "start_ms", "baseline", "curves", "phases"):
            injected = dict(self.raw, **{field: [1, 2, 3]})
            self.assertEqual(predict(injected, allow_static=True).status, "INVALID_INPUT")
        self.assertEqual(result.evaluation.summary, self.estimate().evaluation.summary)
