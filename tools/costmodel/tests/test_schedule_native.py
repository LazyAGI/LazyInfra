"""Independent checks of the native default scheduler and Python delegation."""

import gc
import sys
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from copy import copy

from costmodel import api
from costmodel import native as n

from tests.modules.backends.test_schedule import (
    compute_graph,
    handoff_graph,
    two_transfers,
)
from tests.modules.scenarios import devices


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
    def test_generated_plan_ids_and_diagnostics_release_storage(self):
        scheduler = n.Scheduler()
        strategy = n._sched()
        candidate = "mesh/2/1/0/1/1/1/1/1/1/0/0"
        valid = n.DistributedIR(
            candidate,
            "step",
            [n.Rank("g0", 128)],
            profiles=[n.RankWorkProfile(0, 0, [])],
            phases=[n.RankPhase(0, "work", 0, [])],
        )
        invalid = handoff_graph((1,))

        def exercise():
            with self.assertRaisesRegex(n.CostModelError, "SendRecv requires two endpoints"):
                strategy.schedule(invalid)
            (decision,) = scheduler.generate_plans(valid, [strategy])
            self.assertEqual(decision.plan.plan_id, f"{len(candidate)}#{candidate}1#010#two-stream")

        exercise()
        gc.collect()
        baseline = n._host_usage()[1:3]
        exercise()
        gc.collect()
        self.assertEqual(n._host_usage()[1:3], baseline)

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
        decisions = n.Scheduler().generate_plans(g, [n._sched(), n._sched(False)])
        self.assertEqual(len(decisions), 2)
        for decision in decisions:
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
        calls = []

        class Traced(External):
            def schedule(self, graph):
                calls.append(self)
                return super().schedule(graph)

        first = Traced([n.Submission(0, 7), n.Submission(1, 7)])
        second = Traced([n.Submission(1, 7), n.Submission(0, 7)])
        plans = n.Scheduler().generate_plans(g, (s for s in [first, second, first]))
        self.assertEqual(calls, [first, second, first])
        self.assertEqual(len(plans), 3)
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

    def test_conflicting_rows(self):
        blocks = [n.Allocation(1, 16, True), n.Allocation(1, 16, True)]

        def registration(*ids):
            reads = [n.RankAccess(0, i, 0, 0, 0) for i in ids]
            return n.RankPhase(1, "registration", 0, [], reads=reads)

        phases = [registration(0), n.RankPhase(0, "other", 0, [])]
        for second, reason in (
            (registration(1), "second registration on rank 1 conflicts with phase 0"),
            (
                registration(0),
                "duplicate allocation 0 on rank 1 read 0 conflicts with phase 0 read 0",
            ),
            (
                registration(1, 1),
                "duplicate allocation 1 on rank 1 read 1 conflicts with phase 2 read 0",
            ),
        ):
            with self.subTest(reason=reason):
                bad = graph([*phases, second], allocations=blocks)
                with self.assertRaisesRegex(
                    n.CostModelError, "candidate 并行 registrations 2 " + reason
                ):
                    n._sched().schedule(bad)

        good = graph(phases, allocations=blocks)
        duplicate = External([n.Submission(p, 0) for p in (1, 0, 0)])
        with self.assertRaisesRegex(
            n.CostModelError,
            "candidate 并行 submissions 2 duplicate phase 0 on rank 1 conflicts with submission 1",
        ):
            n.Scheduler().generate_plans(good, [duplicate])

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

    def test_rejection_text(self):
        class Reject(n.ScheduleStrategy):
            def schedule(self, graph):
                raise n.StrategyRejected(message)

        g = handoff_graph()
        for message in ("拒绝\0原因#\n", "\0前缀"):
            with self.assertRaises(n.StrategyRejected) as caught:
                n._schedule(g, [Reject()])
            self.assertEqual(str(caught.exception), message)
            (row,) = n.Scheduler().generate_plans(g, [Reject()])
            self.assertEqual(row.rejection, message)

    def test_retained_schedule_lists_share_plans_and_release_storage(self):
        g = handoff_graph()
        plan = n._sched().schedule(g)

        class Reuse(n.ScheduleStrategy):
            def schedule(self, graph):
                return plan

        rules = [Reuse()] * 4096
        n._schedule(g, rules)
        gc.collect()
        baseline = n._host_usage()[1:3]
        for count in (0, 1, len(rules)):
            saved = n._schedule(g, rules[:count])
            self.assertIsInstance(saved, list)
            self.assertEqual(len(saved), count)
            self.assertTrue(all(item is plan for item in saved))
            held = n._host_usage()[1]
            self.assertGreaterEqual(held - baseline[0], sys.getsizeof(saved))
            other = n._schedule(g, rules[:count])
            self.assertGreaterEqual(n._host_usage()[1] - held, sys.getsizeof(other))
            duplicate = copy(saved)
            self.assertEqual(duplicate, saved)
            del other
            self.assertEqual(n._host_usage()[1], held)
            ref = weakref.ref(saved)
            saved.append(saved)
            del saved
            gc.collect()
            self.assertIsNone(ref())
            self.assertEqual(n._host_usage()[1:3], baseline)


@unittest.skipUnless(
    all(
        hasattr(n, name)
        for name in ("_predict_real", "_rank", "_search", "_sim", "_eval")
    ),
    "requires the real prediction backends",
)
class DelegatedScheduleTest(unittest.TestCase):
    def test_signature_and_cross_thread_failures_block_the_entire_table(self):
        submitted, collected, caught, retained = [], [], [], []

        class Simulator(n.Simulator):
            def run_batch(self, plans):
                submitted.extend(plans)
                return n._sim().run_batch(plans)

        class Collector(n.PlanEvaluator):
            def add_results(self, records):
                collected.extend(records)
                super().add_results(records)

            def add_rejection(self, record):
                collected.append(record)
                super().add_rejection(record)

        class Partial(n.Scheduler):
            def generate_plans(self, graph, strategies):
                rows = super().generate_plans(graph, strategies[:1])
                (first,) = rows
                try:
                    attempt(strategies[1], graph)
                except TypeError:
                    caught.append(True)
                else:
                    retained.extend((strategies, rows))
                return [first, n.Scheduled(None, "skip")]

        def predict():
            return api._predict_real(
                "flow Net [x] -> [y] { [x] -> Linear<out:4,tp:column> -> AllGather<axis:feature> -> [y] }",
                {"inputs": {"x": {"shape": [1, 2, 8]}}, "training": {"targets": []}},
                hardware=devices(),
                candidates=[n.ParallelCandidate("tp2", n.Mesh(tp=2))],
                strategies=[n._sched()] * 2,
                batch_size=1,
                backends={
                    "scheduler": Partial(),
                    "simulator": Simulator(),
                    "make_evaluator": lambda w, h: Collector(),
                },
            )

        with ThreadPoolExecutor(1) as pool:
            for attempt in (
                lambda rule, g: rule.schedule(),
                lambda rule, g: rule.schedule(g, g),
                lambda rule, g: rule.schedule(bad=g),
                lambda rule, g: rule.schedule(None),
                lambda rule, g: pool.submit(rule.schedule).result(),
                lambda rule, g: pool.submit(
                    n.Scheduler().generate_plans, None, [rule]
                ).result(),
            ):
                caught.clear()
                with self.assertRaisesRegex(n.CostModelError, "failed or unfinished"):
                    predict()
                self.assertEqual(caught, [True])
                self.assertEqual((submitted, collected), ([], []))

        def attempt(rule, graph):
            pass

        result = predict()
        self.assertEqual(list(result.batch_sizes), [1])
        self.assertEqual(len(submitted), 1)
        self.assertIs(result.outcomes[0].result.plan, submitted[0])
        self.assertEqual([row.strategy_index for row in collected], [0, 1])
        self.assertEqual(result.outcomes[1].reason, "skip")
        for saved in retained:
            self.assertIsInstance(saved, list)
        owners = [*retained[0], *retained[1]]
        del saved
        while retained:
            size = sys.getsizeof(retained[-1])
            held = n._host_usage()[1]
            retained.pop()
            self.assertGreaterEqual(held - n._host_usage()[1], size)
        self.assertEqual(len(owners), 3)
