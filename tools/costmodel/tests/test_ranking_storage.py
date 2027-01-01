import sys
import unittest
from fractions import Fraction

from costmodel import native as n

from tests.modules.scenarios import two_rank_step


class RankingStorage(unittest.TestCase):
    def test_winners_keys_and_exact_scores_outlive_their_export(self):
        name = "a" * 8192
        workload = n.Workload("uneven", [n.Microbatch([2], 2)])
        duration = Fraction(1, 10**700 + 1)
        result = n.SimulationResult(two_rank_step(candidate_id=name), n.Status.FEASIBLE, duration)
        ranking = n._eval().rank(workload, [result])
        entry = ranking.feasible[0]
        self.assertIs(ranking.best_by_candidate[name].result, result)
        limit, live, pending, _ = n._host_usage()
        held = n._hold(limit - live - pending)
        try:
            with self.assertRaises(MemoryError):
                _ = ranking.best_by_candidate
            with self.assertRaises(MemoryError):
                _ = entry.tokens_per_second
        finally:
            del held
        self.assertEqual(n._host_usage()[1:3], (live, pending))

        copies = [ranking.best_by_candidate for _ in range(4)]
        self.assertEqual(len({id(table) for table in copies}), 4)
        keys = [next(iter(table)) for table in copies]
        self.assertEqual(keys, [name] * 4)
        del copies
        self.assertGreaterEqual(n._host_usage()[1] - live, sum(map(sys.getsizeof, keys)))
        del keys
        self.assertEqual(n._host_usage()[1:3], (live, pending))

        winner = ranking.best_by_candidate[name]
        del ranking, entry
        self.assertIs(winner.result, result)
        before = n._host_usage()[1:3]
        scores = [winner.tokens_per_second for _ in range(4)]
        self.assertEqual(scores, [2 * 10**9 / duration] * 4)
        self.assertGreaterEqual(n._host_usage()[1] - before[0], sum(sys.getsizeof(s.numerator) for s in scores))
        del scores
        self.assertEqual(n._host_usage()[1:3], before)
