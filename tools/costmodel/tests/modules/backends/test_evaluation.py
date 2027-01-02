"""Rank finished steps for one workload. Durations are supplied analytically."""

import unittest
from fractions import Fraction

from costmodel import native as n
from tests.modules.backends import backend
from tests.modules.scenarios import two_rank_step


def completed(plan, duration):
    return n.SimulationResult(plan, n.Status.FEASIBLE, duration, [56, 80])


class EvaluationInputInterface(unittest.TestCase):
    def test_rank_views_own_the_same_result_and_exact_score(self):
        result = completed(two_rank_step(), 77)
        score = n.Evaluation(result, Fraction(2 * 10**9, 77))
        ranking = n.Ranking([score], {"dp2": score}, [])
        del result, score
        entry = ranking.best_by_candidate["dp2"]
        self.assertIs(entry.result, ranking.feasible[0].result)
        self.assertEqual(entry.tokens_per_second * entry.result.step_ns, 2 * 10**9)
        self.assertEqual(list(entry.result.peak_bytes), [56, 80])


class EvaluationReferenceBehavior(unittest.TestCase):
    def test_only_supervised_tokens_contribute_to_the_exact_step_rate(self):
        workload = n.Workload("uneven", [n.Microbatch([1], 0), n.Microbatch([2], 2)])
        result = completed(two_rank_step(), Fraction(77, 3))
        rate = workload.tokens_per_step * 10**9 / result.step_ns
        self.assertEqual(rate, Fraction(6 * 10**9, 77))


class EvaluationInputBoundary(unittest.TestCase):
    def test_inexact_duration_and_rate_cannot_enter_a_ranking(self):
        plan = two_rank_step()
        with self.assertRaises(TypeError):
            completed(plan, 77.0)
        with self.assertRaises(TypeError):
            n.Evaluation(completed(plan, 77), 2e9 / 77)


class EvaluationCase(unittest.TestCase):
    def setUp(self):
        self.backend = backend("EVALUATION")
        self.workload = n.Workload(
            "uneven", [n.Microbatch([1], 1), n.Microbatch([2], 1)]
        )


class EvaluationInterface(EvaluationCase):
    def test_ranking_retains_original_result_and_timeline(self):
        plan = two_rank_step()
        event = n.TimelineEvent(77, 1, 15, "done")
        result = n.SimulationResult(plan, n.Status.FEASIBLE, 77, [56, 80], [event])
        ranking = self.backend.rank(self.workload, (result,))
        self.assertIsInstance(ranking, n.Ranking)
        (entry,) = ranking.feasible
        self.assertIsInstance(entry, n.Evaluation)
        self.assertIs(entry.result, result)
        self.assertEqual(entry.tokens_per_second, Fraction(2 * 10**9, 77))
        self.assertIs(ranking.best_by_candidate["dp2"].result, result)
        self.assertEqual(entry.result.timeline[0].at_ns, 77)
        self.assertEqual(list(entry.result.peak_bytes), [56, 80])
        self.assertFalse(ranking.rejected)

    def test_inputs_and_earlier_rankings_survive_later_calls(self):
        slow = completed(two_rank_step(candidate_id="slow"), 91)
        fast = completed(two_rank_step(candidate_id="fast"), 77)
        rows = [slow, fast]
        first = self.backend.rank(self.workload, rows)
        second = self.backend.rank(self.workload, [slow])
        self.assertEqual(rows, [slow, fast])
        self.assertEqual([e.result for e in first.feasible], [fast, slow])
        self.assertEqual([e.result for e in second.feasible], [slow])
        self.assertEqual(set(second.best_by_candidate), {"slow"})


class EvaluationBehavior(EvaluationCase):
    def test_best_per_candidate_uses_effective_tokens_and_keeps_failures(self):
        plan = two_rank_step()
        serial = [n.Submission(s.phase, 0) for s in plan.submissions]
        alt = n.ExecutablePlan(plan.graph, "alternate", "single-stream", serial)
        # A float comparison would collapse the two durations and keep the slower plan.
        slow = n.SimulationResult(
            alt, n.Status.FEASIBLE, 77 + Fraction(1, 2**60), [56, 80]
        )
        fast = n.SimulationResult(plan, n.Status.FEASIBLE, 77, [56, 80])
        failed = n.SimulationResult(
            two_rank_step(79), n.Status.OUT_OF_MEMORY, diagnostic="rank 1"
        )
        ranking = self.backend.rank(self.workload, [slow, failed, fast])
        self.assertEqual([e.result for e in ranking.feasible], [fast, slow])
        self.assertEqual(ranking.feasible[0].tokens_per_second, Fraction(2 * 10**9, 77))
        self.assertEqual(
            ranking.feasible[1].tokens_per_second, 2 * 10**9 / slow.step_ns
        )
        self.assertIs(ranking.best_by_candidate["dp2"].result, fast)
        self.assertEqual(list(ranking.rejected), [failed])

    def test_global_order_and_per_candidate_winners_are_independent(self):
        a = two_rank_step(candidate_id="a")
        b = two_rank_step(candidate_id="b")
        alternate = n.ExecutablePlan(a.graph, "a-alt", "alternate", a.submissions)
        slow, middle, fast = (
            completed(a, 99),
            completed(b, 80),
            completed(alternate, 70),
        )
        ranking = self.backend.rank(self.workload, [slow, middle, fast])
        self.assertEqual([e.result for e in ranking.feasible], [fast, middle, slow])
        self.assertEqual(set(ranking.best_by_candidate), {"a", "b"})
        self.assertIs(ranking.best_by_candidate["a"].result, fast)
        self.assertIs(ranking.best_by_candidate["b"].result, middle)

    def test_equal_times_preserve_input_order_and_first_winner(self):
        plan = two_rank_step()
        alt = n.ExecutablePlan(plan.graph, "alternate", "other", plan.submissions)
        a, b = completed(plan, 77), completed(alt, 77)
        for expected in ((a, b), (b, a)):
            rows = list(expected)
            ranking = self.backend.rank(self.workload, rows)
            self.assertEqual(tuple(rows), expected)
            self.assertEqual(tuple(e.result for e in ranking.feasible), expected)
            self.assertIs(ranking.best_by_candidate["dp2"].result, expected[0])

    def test_fractional_duration_preserves_exact_tokens_per_second(self):
        duration = Fraction(2**70 + 1, 3)
        result = completed(two_rank_step(), duration)
        (entry,) = self.backend.rank(self.workload, [result]).feasible
        self.assertEqual(entry.tokens_per_second, Fraction(6 * 10**9, 2**70 + 1))


class EvaluationBoundary(EvaluationCase):
    def test_failed_steps_have_no_throughput_or_best_plan(self):
        failures = [
            n.SimulationResult(
                two_rank_step(candidate_id="blocked"),
                n.Status.BLOCKED,
                diagnostic="cycle",
            ),
            n.SimulationResult(
                two_rank_step(79), n.Status.OUT_OF_MEMORY, diagnostic="rank 1"
            ),
            n.SimulationResult(
                two_rank_step(), n.Status.INCOMPLETE, diagnostic="budget"
            ),
        ]
        ranking = self.backend.rank(self.workload, tuple(failures))
        self.assertFalse(ranking.feasible)
        self.assertFalse(ranking.best_by_candidate)
        self.assertEqual(list(ranking.rejected), failures)

    def test_empty_result_set_is_an_empty_ranking(self):
        ranking = self.backend.rank(self.workload, [])
        self.assertFalse(ranking.feasible)
        self.assertFalse(ranking.rejected)
        self.assertFalse(ranking.best_by_candidate)

    def test_zero_supervision_has_zero_throughput(self):
        workload = n.Workload("uneven", [n.Microbatch([1], 0), n.Microbatch([2], 0)])
        result = completed(two_rank_step(), 77)
        (entry,) = self.backend.rank(workload, [result]).feasible
        self.assertEqual(entry.tokens_per_second, 0)
        self.assertIs(entry.result, result)

    def test_inconsistent_status_and_measurements_are_rejected(self):
        plan = two_rank_step()
        for result in (
            completed(plan, None),
            completed(plan, 0),
            completed(plan, -1),
            n.SimulationResult(plan, n.Status.BLOCKED),
            n.SimulationResult(plan, n.Status.OUT_OF_MEMORY, 77, diagnostic="rank 1"),
            n.SimulationResult(
                plan, n.Status.INCOMPLETE, peak_bytes=[56, 80], diagnostic="budget"
            ),
        ):
            with (
                self.subTest(status=result.status, step=result.step_ns),
                self.assertRaises(ValueError),
            ):
                self.backend.rank(self.workload, [result])

    def test_foreign_workload_results_cannot_enter_the_ranking(self):
        other = n.Workload("other", self.workload.microbatches)
        result = completed(two_rank_step(), 77)
        with self.assertRaises(ValueError):
            self.backend.rank(other, [result])
