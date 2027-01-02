"""Check complete batches and rankings at the prediction boundary."""

import json
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from costmodel import api
from costmodel import native as n
from costmodel.supervision import write_prediction
from tests.modules.scenarios import GEMM, devices
from tests.test_predict import request

PROJECTION = "flow Net [x] -> [y] { [x] -> Linear<out:16,tp:column> -> AllGather<axis:feature> -> [y] }"
CONFIG = {"inputs": {"x": {"shape": [1, 4, 8]}}, "training": {"targets": []}}
REAL = unittest.skipUnless(
    all(hasattr(n, name) for name in ("_search", "_rank", "_sched", "_sim", "_eval")),
    "requires the real prediction backends",
)


def readback(report):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "prediction.jsonl"
        write_prediction(report, path)
        return [json.loads(line) for line in path.read_text().splitlines()]


def exact(value):
    return [format(value.numerator, "x"), format(value.denominator, "x")]


def projection(**backends):
    return api._predict_real(
        PROJECTION,
        CONFIG,
        hardware=devices(),
        candidates=[n.Mesh(tp=2)],
        strategies=[n._sched(), n._sched()],
        batch_size=2,
        backends=backends,
    )


class RankingTest(unittest.TestCase):
    def check_ranking(self, predict, times, tokens, failures=0):
        # Keep every original outcome and change just one ranking invariant.
        class Collector(n.PlanEvaluator):
            def finish(self):
                report = super().finish()
                first, second = report.ranking.feasible
                feasible = [first, second]
                rejected = list(report.ranking.rejected)
                candidate = first.result.plan.graph.candidate_id
                winners = {candidate: first}
                if change == "score":
                    delta = Fraction(-1 if times[0] == times[1] else 1, 2**60)
                    feasible[1] = n.Evaluation(
                        second.result, second.tokens_per_second + delta
                    )
                elif change == "order":
                    feasible.reverse()
                    winners[candidate] = second
                elif change == "winner":
                    winners[candidate] = second
                elif change == "missing":
                    winners.clear()
                elif change == "failures":
                    rejected.reverse()
                return n.Prediction(
                    n.Ranking(feasible, winners, rejected),
                    0,
                    {},
                    {},
                    {},
                    outcomes=report.outcomes,
                )

        def factory(workload, hardware):
            return Collector()

        change = None
        report = predict(factory)
        rows = list(report.ranking.feasible)
        self.assertEqual([r.result.step_ns for r in rows], times)
        self.assertEqual(
            [r.tokens_per_second for r in rows],
            [Fraction(tokens * 10**9, t) for t in times],
        )
        self.assertEqual(len(report.ranking.rejected), failures)
        for index, result in enumerate(report.ranking.rejected, len(rows)):
            self.assertIs(result, report.outcomes[index].result)
        self.assertIs(
            report.ranking.best_by_candidate[report.outcomes[0].candidate_id].result,
            report.outcomes[0].result,
        )
        invalid = {
            "score": "incorrect throughput",
            "order": "invalid ranking order",
            "winner": "invalid best result",
            "missing": "invalid best result",
        }
        if failures:
            invalid["failures"] = "invalid rejected result"
        for change, diagnostic in invalid.items():
            error = self.assertRaisesRegex(ValueError, diagnostic)
            with self.subTest(times=times, change=change), error:
                predict(factory)

    def test_mock_rebuilt_ranking(self):
        class Simulator(n.Simulator):
            def run_batch(self, plans):
                return [
                    n.SimulationResult(plans[0], n.Status.FEASIBLE, 1),
                    n.SimulationResult(plans[1], n.Status.FEASIBLE, second),
                    n.SimulationResult(
                        plans[2], n.Status.BLOCKED, diagnostic="blocked"
                    ),
                    n.SimulationResult(
                        plans[3], n.Status.INCOMPLETE, diagnostic="incomplete"
                    ),
                ]

        task = request(
            workload=n.Workload("one", [n.Microbatch([4], 1)]),
            candidates=[n.Mesh(tp=2)],
            strategies=["a", "b", "c", "d"],
        )

        def predict(factory):
            return api.CostModel.mock(
                simulator=Simulator(), make_evaluator=factory
            ).predict(task)

        for second in (1, 2):
            self.check_ranking(predict, [1, second], 1, failures=2)

    @REAL
    def test_real_tied_ranking(self):
        self.check_ranking(
            lambda factory: projection(make_evaluator=factory), [112, 112], 4
        )

    @REAL
    def test_real_failed_results_preserve_order(self):
        def predict(factory):
            return api._predict_real(
                "flow Net [x] -> [y] { [x] -> Linear<out:4> -> [y] }",
                {
                    "inputs": {"x": {"shape": [1, 2, 8]}},
                    "training": {"targets": []},
                    "microbatches": [{}, {}],
                },
                hardware=devices(capacities=[128, 120]),
                candidates=[
                    n.ParallelCandidate("high", n.Mesh(), ["gpu0"]),
                    n.ParallelCandidate("low", n.Mesh(), ["gpu1"]),
                ],
                strategies=[n._sched(False), n._sched(False)],
                backends={"make_evaluator": factory},
            )

        self.check_ranking(predict, [56, 56], 4, failures=2)

    @REAL
    def test_real_unequal_ranking(self):
        # Each rank has 512 FLOPs and 256 B of work after registration.
        # The second strategy waits for rank 0 to finish before starting rank 1.
        class Serial(n.ScheduleStrategy):
            def schedule(self, graph):
                rows = [n.Submission(i, 0) for i in range(3)] + [
                    n.Submission(3, 0, [2])
                ]
                return n.ExecutablePlan(graph, "serial", "serial", rows)

        hardware = n.HardwareModel(
            [n.Device(f"gpu{i}", "a", 4096, 1, {GEMM: 512}, 256) for i in range(2)], []
        )

        def predict(factory):
            return api._predict_real(
                "flow Net [x] -> [y] { [x] -> Linear<out:16,tp:column> -> [y] }",
                {**CONFIG, "microbatches": [{"effective_tokens": 1}]},
                hardware=hardware,
                candidates=[n.Mesh(tp=2)],
                strategies=[n._sched(), Serial()],
                backends={"make_evaluator": factory},
            )

        self.check_ranking(predict, [1, 2], 1)


@REAL
class RealBatchTest(unittest.TestCase):
    @unittest.skipUnless(hasattr(n, "_cal"), "requires calibration")
    def test_cross_candidate_batch_and_tail(self):
        spec = devices()
        names = ("tp2", "alt")
        candidates = [
            n.ParallelCandidate(key, n.Mesh(tp=2), ["gpu1", "gpu0"]) for key in names
        ]
        for bandwidth, duration in ((4, 176), (2, 192)):
            links = [
                n.Link(
                    e.source,
                    e.destination,
                    e.resource_id,
                    bandwidth if e.source == "gpu0" else 5,
                    0,
                )
                for e in spec.links
            ]
            machine = n.HardwareModel(spec.devices, links)
            baseline = None
            for injected, cache in ((False, True), (True, True), (True, False)):
                report = api._predict_real(
                    PROJECTION,
                    CONFIG,
                    specification=machine,
                    measurements=[n.Measurement("gpu1", GEMM, 16, 4)],
                    candidates=candidates,
                    strategies=[n._sched(), n._sched(False)],
                    batch_size=3,
                    cache=cache,
                    backends={"simulator": n._sim()} if injected else {},
                )
                self.assertFalse(report.mock)
                self.assertEqual(list(report.batch_sizes), [3, 1])
                self.assertEqual(
                    [
                        report.calls[k]
                        for k in ("run_batch", "verify_batch", "add_results")
                    ],
                    [2, 2, 2],
                )
                self.assertEqual(
                    report.calls.get("sim_replay", 0), 4 if injected else 0
                )
                self.assertEqual(report.cache_hits.get("sim_graph", 0), int(cache))
                self.assertEqual(report.cache_misses["sim_graph"], 3 if cache else 4)
                self.assertEqual([g.candidate_id for g in report.graphs], list(names))
                self.assertEqual(len(report.outcomes), 4)
                self.assertEqual(len(report.ranking.feasible), 4)
                score = Fraction(4 * 10**9, duration)
                for i, outcome in enumerate(report.outcomes):
                    candidate, slot = divmod(i, 2)
                    name = names[candidate]
                    result = outcome.result
                    graph = report.graphs[candidate]
                    self.assertEqual(
                        (outcome.order, outcome.candidate_id, outcome.strategy_index),
                        (i, name, slot),
                    )
                    self.assertIs(result.plan.graph, graph)
                    self.assertIs(graph.static_ir.model, report.models[0])
                    self.assertEqual(
                        [rank.device for rank in graph.ranks], ["gpu1", "gpu0"]
                    )
                    self.assertEqual(graph.hardware.devices[1].ops_per_ns[GEMM], 4)
                    self.assertEqual(result.plan.strategy, ("two-stream", "fifo")[slot])
                    self.assertEqual(result.status, n.Status.FEASIBLE)
                    self.assertEqual(result.step_ns, duration)
                    self.assertEqual(list(result.peak_bytes), [320, 320])
                    self.assertEqual(len(result.timeline), 89)
                    self.assertEqual(
                        [
                            (event.rank, event.phase, event.at_ns)
                            for event in result.timeline
                            if event.kind == "done"
                        ],
                        [
                            (0, 0, 0),
                            (1, 1, 0),
                            (1, 3, 64),
                            (0, 2, 128),
                            (0, 4, 144),
                            (1, 5, duration - 32),
                            (0, 6, duration),
                            (1, 7, duration),
                        ],
                    )
                    entry = report.ranking.feasible[i]
                    self.assertIs(entry.result, result)
                    self.assertEqual(entry.tokens_per_second, score)
                    if slot == 0:
                        self.assertIs(
                            report.ranking.best_by_candidate[name].result, result
                        )
                data = readback(report)
                self.assertEqual(data[0][8], [3, 1])
                self.assertEqual(data[-1], ["end", 4, 2])
                self.assertEqual(
                    [r for r in data if r[0] == "feasible"],
                    [["feasible", i, exact(score)] for i in range(4)],
                )
                # Compare complete deliveries across different partition sharing patterns.
                start = next(i for i, row in enumerate(data) if row[0] == "outcome")
                delivered = data[start:]
                if baseline is None:
                    baseline = delivered
                self.assertEqual(delivered, baseline)

    def test_bad_tail_fails_before_collector_delivery(self):
        delivered = []

        class Collector(n.PlanEvaluator):
            def add_results(self, rows):
                delivered.append([row.result for row in rows])
                super().add_results(rows)

        class Wrapper(n.Simulator):
            def run_batch(self, plans):
                rows = n._sim().run_batch(plans)
                row = rows[-1]
                if change == "status":
                    rows[-1] = n.SimulationResult(
                        row.plan, n.Status(99), diagnostic="unknown"
                    )
                    return rows
                events = list(row.timeline)
                if change == "drop":
                    events.pop()
                elif change == "swap":
                    events[0], events[1] = events[1], events[0]
                rows[-1] = n.SimulationResult(
                    row.plan,
                    row.status,
                    None if change == "step" else row.step_ns,
                    row.peak_bytes,
                    events,
                    "unexpected" if change == "diagnostic" else row.diagnostic,
                )
                return rows

        backends = {"simulator": Wrapper(), "make_evaluator": lambda w, h: Collector()}
        for change, field in (
            ("status", "unknown simulation status"),
            ("step", "positive step_ns"),
            ("diagnostic", "diagnostic on success"),
            ("drop", "event 88 differs at missing"),
            ("swap", "event 0 differs at kind"),
        ):
            error = self.assertRaisesRegex(
                ValueError, f"batch 1.*simulation position 1.*{field}"
            )
            with self.subTest(change=change), error:
                projection(**backends)
            self.assertEqual(delivered, [])
        change = None
        valid = projection(**backends)
        self.assertEqual(valid.calls["sim_replay"], 2)
        self.assertEqual(delivered, [[r.result for r in valid.outcomes]])


@unittest.skipUnless(
    hasattr(n, "_sim") and hasattr(n, "_eval"), "requires simulation and scoring"
)
class ExactBatchTest(unittest.TestCase):
    def test_wide_step_and_failure_survive_replay_scoring_and_readback(self):
        if hasattr(sys, "set_int_max_str_digits"):
            self.addCleanup(sys.set_int_max_str_digits, sys.get_int_max_str_digits())
            sys.set_int_max_str_digits(640)
        denominator = 10**700 + 1
        step = Fraction(1, denominator)
        score = 10**9 * denominator
        diagnostic = "oom 1/" + "1" + "0" * 699 + "1 0 1 0 12 11"
        workload = n.Workload("job", [n.Microbatch([1], 1)])
        plans = []
        for name in ("ok", "oom"):
            work = [n.RankWorkProfile(step, 0, [])]
            phases = [n.RankPhase(0, "launch", 0, [])]
            if name == "oom":
                work.append(n.RankWorkProfile(1, 12, []))
                phases.append(n.RankPhase(0, "extra", 1, [], [0]))
            graph = n.DistributedIR(
                name, "job", [n.Rank("gpu", 11)], profiles=work, phases=phases
            )
            plans.append(
                n.ExecutablePlan(
                    graph,
                    name,
                    "fifo",
                    [n.Submission(i, 0) for i in range(len(phases))],
                )
            )

        class Wrapper(n.Simulator):
            def run_batch(self, plans):
                return [
                    n.SimulationResult(
                        r.plan,
                        r.status,
                        r.step_ns,
                        r.peak_bytes,
                        [
                            n.TimelineEvent(
                                e.at_ns,
                                e.rank,
                                e.phase,
                                e.kind,
                                e.resource,
                                e.allocation,
                                e.amount,
                            )
                            for e in r.timeline
                        ],
                        r.diagnostic,
                    )
                    for r in n._sim().run_batch(plans)
                ]

        for engine in (None, Wrapper()):
            report = n._submit_real(workload, plans, engine)
            self.assertEqual(list(report.batch_sizes), [2])
            self.assertEqual(report.calls["verify_batch"], 1)
            self.assertEqual(report.calls.get("sim_replay", 0), 2 if engine else 0)
            success, failure = report.outcomes
            self.assertIs(success.result.plan, plans[0])
            self.assertIs(failure.result.plan, plans[1])
            self.assertEqual(success.result.step_ns, step)
            self.assertEqual(failure.result.status, n.Status.OUT_OF_MEMORY)
            self.assertIsNone(failure.result.step_ns)
            self.assertEqual(failure.result.diagnostic, diagnostic)
            self.assertEqual(failure.reason, diagnostic)
            self.assertIs(report.ranking.feasible[0].result, success.result)
            self.assertEqual(report.ranking.feasible[0].tokens_per_second, score)
            self.assertIs(report.ranking.best_by_candidate["ok"].result, success.result)
            self.assertIs(report.ranking.rejected[0], failure.result)
            data = readback(report)
            good, bad = [r for r in data if r[0] == "result"]
            self.assertEqual(good[2], exact(step))
            self.assertIsNone(bad[2])
            self.assertEqual(bad[4], diagnostic)
            self.assertEqual(
                data[-4:],
                [
                    ["feasible", 0, exact(score)],
                    ["winner", "ok", 0, exact(score)],
                    ["rejected", 1],
                    ["end", 2, 2],
                ],
            )
            launch = [
                (0, 0, "ready"),
                (0, 0, "start"),
                (step, 0, "launch_end"),
                (step, 0, "done"),
            ]
            failed = [*launch, (step, 1, "ready")]
            for outcome, expected in ((success, launch), (failure, failed)):
                self.assertEqual(
                    [(e.at_ns, e.phase, e.kind) for e in outcome.result.timeline],
                    expected,
                )
            self.assertEqual(
                [r for r in data if r[0] == "event"],
                [
                    ["event", exact(t), 0, phase, kind, None, None, exact(0)]
                    for t, phase, kind in launch + failed
                ],
            )
