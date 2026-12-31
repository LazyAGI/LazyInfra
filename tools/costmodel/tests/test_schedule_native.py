"""Independent checks of the native default scheduler and Python delegation."""

import unittest

from costmodel import native as n
from tests.modules.backends.test_schedule import (
    compute_graph,
    handoff_graph,
    two_transfers,
)


def graph(phases, exchanges=(), allocations=()):
    return n.DistributedIR(
        "并行",
        "step",
        [n.Rank(f"g{i}", 128) for i in range(3)],
        profiles=[n.RankWorkProfile(0, 0, [])],
        phases=phases,
        exchanges=exchanges,
        allocations=allocations,
    )


def rows(plan):
    return [(row.phase, row.stream, list(row.waits)) for row in plan.submissions]


class External(n.ScheduleStrategy):
    def __init__(self, submissions):
        super().__init__()
        self.submissions = submissions

    def schedule(self, graph):
        return n.ExecutablePlan(graph, "自定", "external", self.submissions)


class NativeScheduleTest(unittest.TestCase):
    def test_endpoint_order_and_rank_local_streams(self):
        g = graph(
            [
                n.RankPhase(0, "end", 0, [], [2, 3, 2, 1]),
                n.RankPhase(1, "one", 0, []),
                n.RankPhase(2, "two", 0, []),
                n.RankPhase(0, "zero", 0, [], [4]),
                n.RankPhase(1, "local", 0, []),
            ],
            [n.Exchange("g", "AllReduce", [2, 3, 1])],
        )
        self.assertEqual(
            rows(n._sched().schedule(g)),
            [(4, 0, []), (2, 1, []), (3, 1, [4]), (1, 1, []), (0, 0, [2, 3, 1])],
        )
        self.assertEqual(
            rows(n._sched(False).schedule(g)),
            [(4, 0, []), (2, 0, []), (3, 0, [4]), (1, 0, []), (0, 0, [2, 1])],
        )
        self.assertEqual(list(g.phases[0].predecessors), [2, 3, 2, 1])

    def test_hard_cycle_and_rendezvous_rejection(self):
        with self.assertRaisesRegex(n.CostModelError, "hard"):
            n._sched().schedule(compute_graph([[1], [0]]))
        g = two_transfers(opposite_order=True)
        with self.assertRaisesRegex(n.StrategyRejected, "exchange"):
            n._schedule(g, [n._sched()])
        for decision in n.Scheduler().generate_plans(g, [n._sched(), n._sched(False)]):
            self.assertIsNone(decision.plan)
            self.assertIn("exchange", decision.rejection)
        with self.assertRaises(n.StrategyRejected):
            n._sched().schedule(compute_graph([]))
        with self.assertRaisesRegex(n.CostModelError, "duplicate rank"):
            n._sched().schedule(handoff_graph((0, 1)))

    def test_stable_ids_and_external_order(self):
        g = graph(
            [n.RankPhase(0, "a", 0, []), n.RankPhase(0, "b", 0, [])],
            [n.Exchange("g", "AllReduce", [0])],
        )
        strategy = n._sched()
        self.assertEqual(strategy.schedule(g).plan_id, "6#并行10#two-stream")
        first = External([n.Submission(0, 7), n.Submission(1, 7)])
        second = External([n.Submission(1, 7), n.Submission(0, 7)])
        plans = n.Scheduler().generate_plans(g, (s for s in [first, second, first]))
        for i, decision in enumerate(plans):
            self.assertIs(decision.plan.graph, g)
            self.assertEqual(decision.plan.plan_id, f"6#并行1#{i}6#自定")
            self.assertEqual(
                [s.phase for s in decision.plan.submissions], [i % 2, 1 - i % 2]
            )

    def test_reject_external_wait_and_fifo_cycles(self):
        g = compute_graph([[], [0]])
        for bad in (
            [n.Submission(0, 0)],
            [n.Submission(1, 8), n.Submission(0, 8)],
            [n.Submission(0, 0, [1]), n.Submission(1, 2**64 - 1)],
            [n.Submission(0, 0), n.Submission(1, 0, [0, 0])],
        ):
            with self.assertRaises(n.CostModelError):
                n.Scheduler().generate_plans(g, [n._sched(), External(bad)])

    def test_registration_and_step_output(self):
        use = n.RankAccess(0, 0, 0, 0, 0)
        blocks = [n.Allocation(0, 16, True)]
        reg = n.RankPhase(0, "registration", 0, [], reads=[use])
        publish = n.RankPhase(0, "publish", 0, [], [1], writes=[use])
        good = graph([publish, reg], allocations=blocks)
        self.assertEqual(rows(n._sched().schedule(good)), [(1, 0, []), (0, 0, [])])
        for phases in (
            [reg, reg],
            [n.RankPhase(0, "registration", 0, [], reads=[use, use])],
            [reg, n.RankPhase(1, "other", 0, [], [0]), publish],
        ):
            with self.assertRaisesRegex(n.CostModelError, "registrations"):
                n._sched().schedule(graph(phases, allocations=blocks))
        for bad in (
            [n.Submission(0, 0), n.Submission(1, 1)],
            [n.Submission(1, 1, [0]), n.Submission(0, 0)],
        ):
            with self.assertRaisesRegex(n.CostModelError, "registration"):
                n.Scheduler().generate_plans(good, [External(bad)])

    def test_binding_errors_and_empty_rejection(self):
        class Reject(n.ScheduleStrategy):
            def schedule(self, graph):
                raise n.StrategyRejected()

        g = handoff_graph()
        default = n.Scheduler()
        for bad in (None, 1, g.ranks):
            with self.assertRaises(TypeError):
                n._sched().schedule(graph=bad)
            with self.assertRaises(TypeError):
                default.generate_plans(graph=bad, strategies=[])
            with self.assertRaises(TypeError):
                n._schedule(bad, [])
        with self.assertRaises(n.StrategyRejected):
            n._schedule(g, [Reject()])
        slots = default.generate_plans(g, [n._sched(), Reject()])
        self.assertEqual(slots[1].rejection, "handoff slot 1 策略拒绝执行")
