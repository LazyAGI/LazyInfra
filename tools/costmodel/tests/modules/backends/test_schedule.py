"""Stable two-stream scheduling with explicit handoffs at cross-stream edges."""

import unittest

from costmodel import native as n
from tests.modules.backends import backend
from tests.modules.scenarios import Kind, two_rank_step


def handoff_graph(endpoints=(1, 4)):
    # Rank 0 has a -> b -> d and an independent c. Rank 1 supplies b's peer.
    return n.DistributedIR(
        "handoff",
        "step",
        [n.Rank("gpu0", 128), n.Rank("gpu1", 128)],
        [
            n.Resource("core0", Kind.COMPUTE, 4),
            n.Resource("0->1", Kind.LINK, 4),
            n.Resource("1->0", Kind.LINK, 4),
        ],
        [
            n.RankWorkProfile(0, 0, [n.Demand(Kind.COMPUTE, 8)]),
            n.RankWorkProfile(0, 0, [n.Demand(Kind.LINK, 16)]),
        ],
        phases=[
            n.RankPhase(0, "a", 0, [0]),
            n.RankPhase(0, "b", 1, [1], [0]),
            n.RankPhase(0, "c", 0, [0]),
            n.RankPhase(0, "d", 0, [0], [1]),
            n.RankPhase(1, "peer", 1, [2]),
        ],
        exchanges=[n.Exchange("pair", "SendRecv", endpoints)],
    )


def compute_graph(predecessors):
    return n.DistributedIR(
        "local",
        "step",
        [n.Rank("gpu0", 128)],
        [n.Resource("core", Kind.COMPUTE, 4)],
        [n.RankWorkProfile(0, 0, [n.Demand(Kind.COMPUTE, 8)])],
        phases=[
            n.RankPhase(0, f"c{i}", 0, [0], deps) for i, deps in enumerate(predecessors)
        ],
    )


def two_transfers(*, opposite_order=False):
    # Both communication steps have explicit endpoints. A local add in the
    # simulation fixture has no attribute identifying it as protocol work.
    phases = []
    resources = []
    for rank in (0, 1):
        core = len(resources)
        resources.extend(
            [
                n.Resource(f"core{rank}", Kind.COMPUTE, 4),
                n.Resource(f"{rank}->{1 - rank}", Kind.LINK, 4),
            ]
        )
        start = len(phases)
        phases.extend(
            [
                n.RankPhase(rank, f"r{rank}/grad", 0, [core]),
                n.RankPhase(rank, f"r{rank}/first", 1, [core + 1], [start]),
                n.RankPhase(rank, f"r{rank}/second", 1, [core + 1], [start + 1]),
                n.RankPhase(rank, f"r{rank}/update", 0, [core], [start + 2]),
            ]
        )
    # Reverse just the endpoint pairing to close a cycle between ranks.
    peer_x, peer_y = (6, 5) if opposite_order else (5, 6)
    return n.DistributedIR(
        "dp2",
        "step",
        [n.Rank("gpu0", 128), n.Rank("gpu1", 128)],
        resources,
        [
            n.RankWorkProfile(0, 0, [n.Demand(Kind.COMPUTE, 8)]),
            n.RankWorkProfile(0, 0, [n.Demand(Kind.LINK, 16)]),
        ],
        phases=phases,
        exchanges=[
            n.Exchange("dp", "SendRecv", [1, peer_x]),
            n.Exchange("dp", "SendRecv", [2, peer_y]),
        ],
    )


class ScheduleInputInterface(unittest.TestCase):
    def test_bound_waits_and_hard_edges_are_separate_read_only_tables(self):
        graph = handoff_graph()
        waits = [0]
        submitted = [
            n.Submission(0, 0),
            n.Submission(1, 1, waits),
            n.Submission(2, 0),
            n.Submission(3, 0, [1]),
            n.Submission(4, 0),
        ]
        plan = n.ExecutablePlan(graph, "two-stream", "stable", submitted)
        waits.clear()
        submitted.clear()
        self.assertEqual(len(plan.submissions), 5)
        self.assertEqual(list(plan.submissions[1].waits), [0])
        self.assertEqual(list(graph.phases[3].predecessors), [1])
        with self.assertRaises(TypeError):
            plan.submissions[1].waits[0] = 4
        with self.assertRaises(TypeError):
            graph.exchanges[0].endpoints[0] = 0


class ScheduleReferenceBehavior(unittest.TestCase):
    def test_one_graph_can_back_a_fifo_and_a_two_stream_plan(self):
        split = two_rank_step()
        fifo = n.ExecutablePlan(
            split.graph,
            "serial",
            "fifo",
            [n.Submission(s.phase, 0) for s in split.submissions],
        )
        split_run = n.RunState(split)
        fifo_run = n.RunState(fifo)
        self.assertIs(fifo_run.plan.graph, split_run.plan.graph)
        self.assertTrue(
            all(s.stream == 0 and not s.waits for s in fifo_run.plan.submissions)
        )
        handoffs = [
            (s.phase, list(s.waits)) for s in split_run.plan.submissions if s.waits
        ]
        self.assertEqual(handoffs, [(5, [4]), (7, [6]), (13, [12]), (15, [14])])


class ScheduleInputBoundary(unittest.TestCase):
    def test_null_graph_and_boolean_stream_or_phase_are_invalid(self):
        with self.assertRaises(TypeError):
            n.ExecutablePlan(None, "missing", "fifo")
        for phase, stream in ((True, 0), (0, False)):
            with self.subTest(phase=phase, stream=stream), self.assertRaises(TypeError):
                n.Submission(phase, stream)


class ScheduleCase(unittest.TestCase):
    def setUp(self):
        self.backend = backend("SCHEDULE")


class ScheduleInterface(ScheduleCase):
    def test_plan_keeps_graph_and_submits_each_phase_exactly_once(self):
        graph = handoff_graph()
        plan = self.backend.schedule(graph)
        self.assertIsInstance(plan, n.ExecutablePlan)
        self.assertIs(plan.graph, graph)
        self.assertTrue(plan.plan_id)
        self.assertTrue(plan.strategy)
        self.assertCountEqual(
            [s.phase for s in plan.submissions], range(graph.phase_count)
        )
        for submission in plan.submissions:
            self.assertNotIn(submission.phase, submission.waits)
            self.assertEqual(len(set(submission.waits)), len(submission.waits))
            for producer in submission.waits:
                self.assertLess(producer, graph.phase_count)

    def test_repeated_scheduling_preserves_edges_and_submission_order(self):
        graph = handoff_graph()
        before = [list(p.predecessors) for p in graph.phases]
        first = self.backend.schedule(graph)
        second = self.backend.schedule(graph)
        self.assertEqual([list(p.predecessors) for p in graph.phases], before)
        for plan in (first, second):
            self.assertIs(plan.graph, graph)
            self.assertCountEqual(
                [s.phase for s in plan.submissions], range(graph.phase_count)
            )
        self.assertEqual(
            [(s.phase, s.stream, list(s.waits)) for s in first.submissions],
            [(s.phase, s.stream, list(s.waits)) for s in second.submissions],
        )


class ScheduleBehavior(ScheduleCase):
    def test_independent_compute_can_run_during_the_transfer(self):
        plan = self.backend.schedule(handoff_graph())
        local = [s for s in plan.submissions if plan.graph.phases[s.phase].rank == 0]
        self.assertEqual([s.phase for s in local], [0, 1, 2, 3])
        a, b, c, d = local
        self.assertEqual([a.stream, c.stream, d.stream], [a.stream] * 3)
        self.assertNotEqual(a.stream, b.stream)
        self.assertEqual(list(b.waits), [a.phase])
        self.assertFalse(c.waits)
        self.assertEqual(list(d.waits), [b.phase])

    def test_compute_only_fifo_uses_no_cross_stream_events(self):
        graph = compute_graph([[], [0], [0], [1, 2]])
        plan = self.backend.schedule(graph)
        self.assertEqual([s.phase for s in plan.submissions], [0, 1, 2, 3])
        self.assertEqual(len({s.stream for s in plan.submissions}), 1)
        self.assertFalse(any(s.waits for s in plan.submissions))

    def test_two_stream_handoffs_preserve_each_rank_order(self):
        graph = two_transfers()
        plan = self.backend.schedule(graph)
        self.assertIs(plan.graph, graph)
        self.assertCountEqual(
            [s.phase for s in plan.submissions], range(graph.phase_count)
        )
        for rank in (0, 1):
            local = [s for s in plan.submissions if graph.phases[s.phase].rank == rank]
            self.assertEqual(
                [s.phase for s in local], list(range(4 * rank, 4 * rank + 4))
            )
            grad, first, second, update = local
            self.assertNotEqual(grad.stream, first.stream)
            self.assertEqual(grad.stream, update.stream)
            self.assertEqual(first.stream, second.stream)
            self.assertEqual(
                [list(s.waits) for s in local], [[], [grad.phase], [], [second.phase]]
            )


class ScheduleBoundary(ScheduleCase):
    def test_single_phase_does_not_inherit_waits_from_a_previous_plan(self):
        self.backend.schedule(two_transfers())
        (single,) = self.backend.schedule(compute_graph([[]])).submissions
        self.assertEqual(single.phase, 0)
        self.assertFalse(single.waits)

    def test_missing_and_self_referential_producers_are_rejected(self):
        for index in (0, 9):
            graph = compute_graph([[index]])
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.backend.schedule(graph)

    def test_cycle_rejection_does_not_poison_the_next_plan(self):
        cycle = compute_graph([[1], [0]])
        with self.assertRaises(ValueError):
            self.backend.schedule(cycle)
        plan = self.backend.schedule(compute_graph([[], [0]]))
        self.assertEqual([s.phase for s in plan.submissions], [0, 1])

    def test_missing_or_repeated_sendrecv_peer_is_rejected(self):
        for endpoints in ((1,), (1, 1), (1, 5)):
            graph = handoff_graph(endpoints)
            with self.subTest(endpoints=endpoints), self.assertRaises(ValueError):
                self.backend.schedule(graph)

    def test_opposite_collective_orders_deadlock_across_ranks(self):
        # Rank 0 must complete X before Y. Rank 1 must complete Y before X.
        graph = two_transfers(opposite_order=True)
        with self.assertRaises(ValueError):
            self.backend.schedule(graph)
