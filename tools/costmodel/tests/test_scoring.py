import unittest
import weakref
from fractions import Fraction

from costmodel import CostModel
from costmodel import native as n
from tests.modules.scenarios import devices, two_rank_step
from tests.test_predict import request


class ScoringTest(unittest.TestCase):
    def test_explicit_workload_validation_even_without_results(self):
        inputs = {"x": {"shape": [2, 8, 4]}}
        maximum = 2**64 - 1
        result = n.SimulationResult(two_rank_step(), n.Status.FEASIBLE, 77)
        for batch in (
            n.Microbatch([1], 2),
            n.Microbatch([0], 0),
            n.Microbatch([maximum, 1], 1),
            n.Microbatch([2, 9], 0, inputs),
            n.Microbatch([1], 1, {"x": {"shape": [2**63]}}),
            n.Microbatch([1], 1, {"x": {"shape": ["S"]}}, {"S": 2**63}),
            n.Microbatch([1], 1, {"x": {"shape": [1.0]}}),
            n.Microbatch([1], 1, {"x": {"shape": [True]}}),
            n.Microbatch([1], 1, {"x": {"shape": ["S"]}}),
            n.Microbatch([1], 1, {"x": {"shape": [], "batch": 1}}),
            n.Microbatch([1], 1, {"x": {"shape": [], "dtype": False}}),
        ):
            for rows in ([], [result]):
                with (
                    self.subTest(batch=batch, rows=rows),
                    self.assertRaises(ValueError),
                ):
                    n._eval().rank(n.Workload("uneven", [batch]), rows)
        valid = n.Microbatch([4, 5], 0, inputs)
        ranking = n._eval().rank(n.Workload("uneven", [valid]), [result])
        self.assertEqual(ranking.feasible[0].tokens_per_second, 0)
        huge = n.Workload("uneven", [n.Microbatch([maximum], maximum), valid])
        with self.assertRaisesRegex(ValueError, "overflow"):
            n._eval().rank(
                n.Workload("uneven", [*huge.microbatches, n.Microbatch([1], 1)]), []
            )

    def test_rates_and_identity_against_stable_fraction_sort(self):
        slow = n.SimulationResult(two_rank_step(), n.Status.FEASIBLE, 100)
        fast = n.SimulationResult(two_rank_step(), n.Status.FEASIBLE, 77)
        other = n.SimulationResult(
            two_rank_step(candidate_id="b"), n.Status.FEASIBLE, 77 + Fraction(1, 2**600)
        )
        blocked = n.SimulationResult(
            two_rank_step(), n.Status.BLOCKED, diagnostic="cycle"
        )
        rows = [slow, blocked, other, fast, other, blocked]
        for count in (0, 2**64 - 1):
            workload = n.Workload("uneven", [n.Microbatch([2**64 - 1], count)])
            ranking = n._eval().rank(workload, rows)
            expected = sorted(
                [(count * 10**9 / r.step_ns, r) for r in rows if r.step_ns],
                key=lambda pair: pair[0],
                reverse=True,
            )
            self.assertEqual(
                [(e.tokens_per_second, e.result) for e in ranking.feasible], expected
            )
            self.assertIs(
                ranking.best_by_candidate["dp2"].result, fast if count else slow
            )
            self.assertIs(ranking.best_by_candidate["b"].result, other)
            self.assertEqual(list(ranking.rejected), [blocked, blocked])

    def test_throughput_is_per_step_across_different_rank_counts(self):
        graph = n.DistributedIR("one", "uneven", [n.Rank("gpu0", 1024)])
        single = n.SimulationResult(
            n.ExecutablePlan(graph, "one", "single", []), n.Status.FEASIBLE, 100
        )
        pair = n.SimulationResult(two_rank_step(), n.Status.FEASIBLE, 77)
        for supervised in (1, 0):
            batches = [n.Microbatch([length], supervised) for length in (1, 2)]
            rows = [single, pair]
            ranking = n._eval().rank(n.Workload("uneven", batches), rows)
            expected = [pair, single] if supervised else [single, pair]
            self.assertEqual(rows, [single, pair])
            self.assertEqual([e.result for e in ranking.feasible], expected)
            winners = ranking.best_by_candidate
            self.assertIs(winners["one"].result, single)
            self.assertIs(winners["dp2"].result, pair)
            for entry in ranking.feasible:
                self.assertEqual(
                    entry.tokens_per_second * entry.result.step_ns,
                    supervised * 2 * 10**9,
                )

    def test_wrong_fields_do_not_consume_order(self):
        collector = n.PlanEvaluator()
        blocked = n.SimulationResult(
            two_rank_step(), n.Status.BLOCKED, diagnostic="cycle"
        )
        for record in (
            n.Outcome(7, "", "compile", "reason"),
            n.Outcome(7, "dp2", "search", "reason", 0),
            n.Outcome(7, "dp2", "compile", "reason", 0),
            n.Outcome(7, "dp2", "unknown", "reason"),
            n.Outcome(7, "dp2", "schedule", ""),
            n.Outcome(7, "dp2", "schedule", "cycle", 0, blocked),
        ):
            with self.assertRaisesRegex(ValueError, "order 7"):
                collector.add_rejection(record)
        for record in (
            n.Outcome(7, "dp2", "simulate", "cycle", 0),
            n.Outcome(7, "dp2", "simulate", "cycle", None, blocked),
            n.Outcome(7, "dp2", "simulate", "wrong", 0, blocked),
            n.Outcome(7, "other", "simulate", "cycle", 0, blocked),
            n.Outcome(7, "dp2", "schedule", "cycle", 0, blocked),
        ):
            with self.assertRaisesRegex(ValueError, "order 7"):
                collector.add_results([record])
        collector.add_rejection(n.Outcome(7, "", "search", "none"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            collector.add_results(
                [n.Outcome(7, "dp2", "simulate", "cycle", 0, blocked)]
            )
        self.assertEqual([r.order for r in collector.finish().outcomes], [7])

    def test_rejection_batch_has_one_commit(self):
        class BatchOnly(n.PlanEvaluator):
            def add_rejection(self, record):
                raise AssertionError("batch invoked overridable single-row method")

        collector = BatchOnly()
        first = n.Outcome(4, "first", "compile", "reason")
        next_row = n.Outcome(1, "second", "schedule", "none")
        collector.add_rejections([first])
        before = collector.finish()
        with self.assertRaisesRegex(ValueError, "outcome 1 order 4 candidate first"):
            collector.add_rejections([next_row, first])
        self.assertEqual(collector.finish(), before)
        collector.add_rejections([next_row])
        self.assertEqual(list(collector.finish().outcomes), [next_row, first])
        self.assertEqual(list(before.outcomes), [first])

    def test_super_can_delegate_through_a_helper(self):
        calls = []

        class Delegating(n.PlanEvaluator):
            def _delegate(self, method, *args):
                if method in calls:
                    raise AssertionError("base method re-entered Python override")
                calls.append(method)
                return getattr(super(), method)(*args)

            def add_rejection(self, record):
                self._delegate("add_rejection", record)

            def add_results(self, records):
                self._delegate("add_results", records)

            def finish(self):
                return self._delegate("finish")

        collector = Delegating()
        record = n.Outcome(4, "first", "compile", "reason")
        collector.add_rejection(record)
        collector.add_results([])
        self.assertEqual(list(collector.finish().outcomes), [record])
        self.assertEqual(calls, ["add_rejection", "add_results", "finish"])

    def test_failed_request_claims_collector_before_search(self):
        calls = []

        class Planner(n.ParallelPlanner):
            def search(self, *args):
                calls.append("search")
                return super().search(*args)

        class Failing(n.Simulator):
            def run_batch(self, plans):
                calls.append("simulate")
                raise ValueError("first failure")

        collector = n.PlanEvaluator()
        driver = CostModel.mock(
            planner=Planner(),
            simulator=Failing(),
            make_evaluator=lambda w, h: collector,
        )
        inputs = request()
        with self.assertRaisesRegex(ValueError, "first failure"):
            driver.predict(inputs)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "already claimed"):
                driver.predict(inputs)
        self.assertEqual(calls, ["search", "simulate"])

    # The standalone evaluation module only ships the mock driver.
    if hasattr(n, "_predict_real"):

        def test_real_driver_binds_validated_mask_and_supervision(self):
            from costmodel import api
            from costmodel.dsl import expand

            class Planner(n.ParallelPlanner):
                def search(self, models, workload, hardware, space):
                    return space

            program = expand(
                "flow Net [q,k,v,m] -> [y] { [q,k,v,m] -> FlashAttention<head:4> -> [y] }",
                {},
            )
            inputs = {
                "q": {"shape": [1, 3, 4, 4]},
                "k": {"shape": [1, 5, 2, 4]},
                "v": {"shape": [1, 5, 2, 4]},
                "m": {"shape": [3, "S"], "dtype": "bool"},
            }
            requests = []

            def make_evaluator(workload, hardware):
                collector = n.PlanEvaluator()
                requests.append((workload, collector))
                return collector

            for count in (1, 0):
                config = {
                    "inputs": inputs,
                    "symbols": {"S": 5},
                    "training": {"targets": []},
                    "microbatches": [
                        {"sequence_lengths": [3], "effective_tokens": count}
                    ],
                }
                api._predict_real(
                    program,
                    config,
                    hardware=devices(),
                    candidates=[],
                    strategies=[],
                    backends={"planner": Planner(), "make_evaluator": make_evaluator},
                )
                workload, collector = requests.pop()
                with self.assertRaises(ValueError):
                    n._eval().rank(workload, [])
                graph = n.DistributedIR("same", workload.workload_id)
                plan = n.ExecutablePlan(graph, "one", "single", [])
                result = n.SimulationResult(plan, n.Status.FEASIBLE, 77)
                collector.add_results([n.Outcome(1, "same", "simulate", "", 0, result)])
                entry = collector.finish().ranking.feasible[0]
                self.assertEqual(entry.tokens_per_second, Fraction(count * 10**9, 77))

    def test_repeated_result_keeps_one_paid_timeline_until_last_view(self):
        plan = two_rank_step()
        event = n.TimelineEvent(7, 0, 1, "start")
        workload = n.Workload("uneven", [n.Microbatch([1], 1)])
        evaluator = n._eval()
        before = n._host_usage()[1:3]
        self.assertGreater(n._host_available(), 8192)
        pressure = n._hold(n._host_available() - 8192)
        with self.assertRaises(MemoryError):
            n.SimulationResult(plan, n.Status.FEASIBLE, 7, [0], [event] * 8192)
        del pressure
        self.assertEqual(n._host_usage()[1:3], before)
        result = n.SimulationResult(plan, n.Status.FEASIBLE, 7, [0], [event] * 512)
        ref = weakref.ref(result)
        paid = n._host_usage()[1:3]
        self.assertGreater(paid[0] - before[0], 8192)
        pressure = n._hold(n._host_available() - 8192)
        ranking = evaluator.rank(workload, [result, result])
        del pressure
        self.assertIs(ranking.feasible[0].result, result)
        self.assertIs(ranking.feasible[1].result, result)
        last = result.timeline[-1]
        del result, ranking
        self.assertIsNotNone(ref())
        self.assertEqual(last.at_ns, 7)
        self.assertEqual(n._host_usage()[1:3], paid)
        del last
        self.assertIsNone(ref())
        self.assertEqual(n._host_usage()[1:3], before)

    def test_retry_under_host_pressure(self):
        result = n.SimulationResult(
            two_rank_step(), n.Status.FEASIBLE, Fraction(2**777 + 1, 3)
        )
        workload = n.Workload("uneven", [n.Microbatch([1], 1)])
        evaluator = n._eval()
        rows = [result] * 25
        collector = n.PlanEvaluator()
        collector.add_rejections(
            [n.Outcome(i, "a", "compile", "x" * 200) for i in range(16)]
        )
        for operation in (lambda: evaluator.rank(workload, rows), collector.finish):
            expected = operation()
            live, pending = n._host_usage()[1:3]
            available = n._host_available()
            self.assertGreater(available, 0)
            failures = 0
            for remaining in range(0, min(16384, available + 1), 64):
                pressure = n._hold(available - remaining)
                try:
                    snapshot = operation()
                except MemoryError:
                    failures += 1
                else:
                    self.assertGreater(failures, 0)
                    self.assertEqual(snapshot, expected)
                    del snapshot
                    break
                finally:
                    del pressure
                self.assertEqual(n._host_usage()[1:3], (live, pending))
            else:
                self.fail("expected a successful retry")
            self.assertEqual(operation(), expected)
            self.assertEqual(n._host_usage()[1:3], (live, pending))
