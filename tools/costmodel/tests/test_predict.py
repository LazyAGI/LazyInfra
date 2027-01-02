import gc
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from costmodel import CostModel, load_request
from costmodel import native as n
from costmodel.compiler import partition
from costmodel.extraction import ModelExtractor
from costmodel.ir import trace

FLOW = "flow Layer [x] -> [y] { [x] -> g -> Linear<out:16,tp:column> -> [y] }"
INPUTS = {"x": {"shape": [1, 4, 8], "sequence_parallel": True}}
CONFIG = {"inputs": INPUTS, "training": {"inputs": ["x"]}}
SP = n.Mesh(tp=2, sp=True)


def request(**kwargs):
    return load_request(FLOW, CONFIG, mock=True, **kwargs)


class Reject(n.ScheduleStrategy):
    def schedule(self, graph):
        raise n.StrategyRejected("no suitable stream")


class PredictionTest(unittest.TestCase):
    def test_single_and_batched(self):
        driver = CostModel.mock()
        single = driver.predict(request(candidates=[SP], strategies=["one"]))
        self.assertEqual(len(single.outcomes), 1)
        self.assertIs(n.StaticIR, n.PartitionedIR)
        direct = partition(trace(FLOW, INPUTS, goals=single.models[0].goals), SP)
        self.assertEqual(direct, single.graphs[0].static_ir)
        for size, batches in [(1, [1] * 4), (3, [3, 1]), (4, [4])]:
            p = driver.predict(request(batch_size=size, strategies=["same", "same"]))
            self.assertEqual(list(p.batch_sizes), batches)
            self.assertEqual(
                (len(p.models), p.calls["compile"], p.calls["partition"]), (1, 2, 2)
            )
            self.assertEqual(len(p.ranking.rejected), 4)
            self.assertEqual(len(p.ranking.feasible), 0)
            self.assertEqual(len(p.ranking.best_by_candidate), 0)
            self.assertEqual(p.calls["op_callbacks"], 0)
            self.assertTrue(p.mock)
            self.assertEqual(p.graphs[1].static_ir, direct)
            self.assertEqual(len({o.result.plan.plan_id for o in p.outcomes}), 4)
            for i, o in enumerate(p.outcomes):
                r = o.result
                self.assertIs(r.plan.graph, p.graphs[i // 2])
                self.assertIs(r.plan.graph.static_ir.model, p.models[0])
                self.assertTrue(r.mock and r.plan.mock and r.plan.graph.mock)
                self.assertEqual(r.status, n.Status.INCOMPLETE)
                self.assertTrue(r.diagnostic)
                self.assertIsNone(r.step_ns)
                self.assertFalse(r.timeline or r.peak_bytes or r.plan.graph.ranks)
        del r, o
        result = p.outcomes[3].result
        del p
        gc.collect()
        self.assertEqual(result.plan.graph.static_ir.phase_count, 5)
        self.assertEqual(n.MockSimulator().run_batch([]), [])

    def test_sources_and_reuse(self):
        calls = []

        class Calibrator:
            def calibrate(self, spec, measurements):
                calls.append(spec)
                return spec

        cfg = {
            **CONFIG,
            "microbatches": [
                {},
                {"effective_tokens": 2},
                {"inputs": {"x": {**INPUTS["x"], "shape": [1, 8, 8]}}},
            ],
        }
        r = load_request(
            None,
            cfg,
            mock=True,
            extractor=ModelExtractor(FLOW),
            calibrator=Calibrator(),
        )
        driver = CostModel.mock()
        p = driver.predict(r)
        self.assertEqual(list(p.by_microbatch), [0, 0, 1])
        self.assertEqual(p.calls["partition"], 4)
        self.assertEqual(r.workload.tokens_per_step, 14)
        self.assertIsNone(p.graphs[0].static_ir)
        self.assertIs(p.graphs[1].hardware, calls[0])
        self.assertIs(p.graphs[1].partitions[1].model, p.models[1])
        loaded = load_request(
            p.models[0].portable(),
            mock=True,
            hardware=r.hardware,
            calibrator=Calibrator(),
        )
        self.assertEqual(driver.predict(loaded).calls["build"], 0)
        self.assertEqual(len(calls), 1)
        mixed = driver.predict(load_request(FLOW, cfg, mock=True, models=[p.models[0]]))
        self.assertEqual(mixed.calls["build"], 1)
        self.assertIs(mixed.models[0], p.models[0])
        with self.assertRaisesRegex(ValueError, "different ModelIR"):
            driver.predict(
                request(models=[trace(FLOW.replace("16", "24"), INPUTS, goals=r.goals)])
            )
        with self.assertRaisesRegex(ValueError, "missing ModelIR"):
            driver.predict(load_request(p.models[0], cfg, mock=True))
        policies = [SP, SP, {"mesh": SP, "policy": {"recompute": ["Layer"]}}]
        cached = driver.predict(request(candidates=policies))
        cold = driver.predict(request(candidates=policies, cache=False))
        self.assertIs(cached.graphs[0].static_ir, cached.graphs[1].static_ir)
        self.assertEqual((cached.calls["partition"], cold.calls["partition"]), (2, 3))
        self.assertEqual([g.static_ir.phase_count for g in cached.graphs], [5, 5, 6])
        for a, b in zip(cached.graphs, cold.graphs):
            self.assertEqual(a.static_ir, b.static_ir)

    def test_prebuilt_models_must_describe_one_network(self):
        other = {"x": {**INPUTS["x"], "shape": [1, 8, 8]}}
        cfg = {"microbatches": [{}, {"inputs": other}]}
        first = trace(FLOW, INPUTS)
        driver = CostModel.mock()
        for out in (16, 24):
            second = trace(FLOW.replace("16", str(out)), other)
            r = load_request(first, cfg, mock=True, models=[second])
            if out == 16:
                p = driver.predict(r)
                self.assertIs(p.models[1], second)
                self.assertEqual(p.calls["build"], 0)
            else:
                with self.assertRaisesRegex(ValueError, "different ModelIR"):
                    driver.predict(r)

    def test_token_axes_and_formats(self):
        for dtype in ("bf16", "i32"):
            spec = {"shape": [4, "S"], "dtype": dtype, "sequence_parallel": True}
            config = {"inputs": {"x": spec}, "symbols": {"S": 8}}
            flow = "flow Net [x] -> [y] { [x] -> NoOp -> [y] }"
            r = load_request(flow, config, mock=True, candidates=[n.Mesh(dp=2, tp=2, sp=True)])
            self.assertEqual(r.workload.tokens_per_step, 32)
            graph = CostModel.mock().predict(r).graphs[0].static_ir
            self.assertEqual(graph.values["@x"].local, (2, 4))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            load_request(flow, {"inputs": {"x": {"shape": [4, 8]}}}, mock=True)
        axes = {"shape": [8, 4], "sequence_axis": 0, "batch_axis": 1}
        self.assertEqual(n.token_capacity({"x": axes}, {}), (4, 8))
        self.assertEqual(n.Microbatch([2, 3], format="Packed").effective_tokens, 5)
        config = dict(CONFIG, sequence_lengths=[2, 2], effective_tokens=7)
        with self.assertRaisesRegex(ValueError, "sequence lengths"):
            CostModel.mock().predict(load_request(FLOW, config, mock=True))
        packed = load_request(FLOW, dict(config, format="Packed"), mock=True)
        self.assertEqual(CostModel.mock().predict(packed).graphs[0].workload.tokens_per_step, 7)

    def test_recompute_and_candidate_policy(self):
        source = "flow Net [x] -> [y] { [x] -> Sample -> Embedding<vocab:8,dim:4> -> [y] }"
        policy = {"recompute": ["*"]}
        candidates = [dict(mesh={}, policy=p) for p in (policy, dict(policy, replay_rng=["n0"]))]
        r = load_request(source, {"inputs": INPUTS}, mock=True, candidates=candidates)
        prediction = CostModel.mock().predict(r)
        self.assertEqual(prediction.calls["partition"], 1)
        for graph in prediction.graphs:
            self.assertEqual(graph.static_ir["phases"]["n0/Recompute"]["compute"], {"CUDA.fp32": 32})
        with self.assertRaisesRegex(ValueError, r"candidates\[trial\]\.policy\.recompue"):
            bad = dict(candidate_id="trial", mesh={}, policy={"recompue": []})
            CostModel.mock().predict(request(candidates=[bad]))

    def test_microbatch_overrides(self):
        symbolic = {"x": {**INPUTS["x"], "shape": ["B", "S", 8]}}
        cfg = {"inputs": symbolic, "symbols": {"B": 4, "S": 4096}}
        batches = [{"inputs": INPUTS}, {"symbols": {"B": 1, "S": 8}}]
        r = load_request(FLOW, dict(cfg, microbatches=batches), mock=True)
        self.assertEqual(r.workload.tokens_per_step, 12)
        w = n.Workload("actual", [n.Microbatch([4096], 4094, symbolic, {"B": 1})])
        r = load_request(FLOW, cfg, workload=w, mock=True)
        p = CostModel.mock().predict(r)
        self.assertEqual(p.models[0].symbols, {"B": 1, "S": 4096})
        self.assertEqual(p.graphs[0].workload.tokens_per_step, 4094)

    def test_rejections_and_isolation(self):
        driver = CostModel.mock()
        filtered = n.ParallelCandidate("filtered", SP, rejection="excluded")
        for options, compiled in [
            ({"candidates": []}, 0),
            ({"candidates": [filtered]}, 0),
            ({"strategies": []}, 2),
            ({"strategies": [Reject()]}, 2),
        ]:
            p = driver.predict(request(**options))
            self.assertEqual(len(p.models), 1)
            self.assertEqual(len(p.graphs), compiled)
            self.assertTrue(
                p.outcomes and all(o.reason and not o.result for o in p.outcomes)
            )
            self.assertEqual(p.calls["run_batch"], 0)

        def run(size):
            p = driver.predict(
                request(
                    batch_size=size,
                    candidates=[
                        SP,
                        n.Mesh(tp=3),
                        filtered,
                        n.ParallelCandidate("split", SP, stage_by_layer={"Layer": 1}),
                    ],
                    strategies=["ok", Reject()],
                )
            )
            return [
                (o.candidate_id, o.stage, o.strategy_index, o.reason)
                for o in p.outcomes
            ]

        with ThreadPoolExecutor(2) as pool:
            left, right = pool.map(run, [1, 3])
        self.assertEqual(left, right)
        self.assertEqual(
            [o[1] for o in left],
            ["simulate", "schedule", "compile", "search", "compile"],
        )
        self.assertIn("Layer/Linear", left[2][-1])
        self.assertIn("SendRecv", left[-1][-1])

    def test_layout_conflicts_only_reject_the_incompatible_candidates(self):
        r = load_request(
            FLOW.replace("g -> ", ""),
            CONFIG,
            mock=True,
            candidates=[n.Mesh(tp=2), SP, n.Mesh()],
            strategies=["only"],
        )
        p = CostModel.mock().predict(r)
        self.assertEqual(
            [o.stage for o in p.outcomes], ["compile", "compile", "simulate"]
        )
        self.assertIn("unresolved input gradient", p.outcomes[0].reason)
        self.assertIn("column needs R", p.outcomes[1].reason)
        self.assertEqual(p.outcomes[2].result.plan.graph.static_ir.mesh.tp, 1)

        last = FLOW.replace("g -> Linear<out:16,tp:column>", "LastToken")
        r = load_request(
            last, CONFIG, mock=True, candidates=[SP, n.Mesh()], strategies=["ok"]
        )
        failed, passed = CostModel.mock().predict(r).outcomes
        self.assertEqual((failed.stage, passed.stage), ("compile", "simulate"))
        self.assertIn("LastToken", failed.reason)

    def test_replacement_modules(self):
        seen = []

        class Planner(n.ParallelPlanner):
            def search(self, graphs, workload, hardware, space):
                seen.append((graphs, workload, hardware))
                return super().search(graphs, workload, hardware, space)

        class Compiler(n.DistributedCompiler):
            def compile(self, graphs, workload, hardware, candidate):
                if candidate.mesh.sp:
                    raise n.CandidateRejected("SP disabled")
                return super().compile(graphs, workload, hardware, candidate)

        class Collector(n.PlanEvaluator):
            def add_results(self, outcomes):
                seen.append(outcomes[0])
                super().add_results(outcomes)

        driver = CostModel.mock(
            planner=Planner(),
            compiler=Compiler(),
            make_evaluator=lambda w, h: Collector(),
        )
        p = driver.predict(request())
        graphs, workload, hardware = seen[0]
        self.assertIs(graphs.models[0], p.models[0])
        self.assertIs(p.graphs[0].workload, workload)
        self.assertIs(p.graphs[0].hardware, hardware)
        self.assertIs(seen[1].result, p.outcomes[0].result)
        self.assertEqual(p.outcomes[-1].reason, "SP disabled")
        conflict = n.ParallelCandidate("split", n.Mesh(), stage_by_layer={"Layer": 1})
        failed = driver.predict(request(candidates=[conflict]))
        self.assertEqual(failed.outcomes[0].stage, "compile")
        self.assertEqual(failed.calls["op_partition"], 2)
        tp = n.Mesh(tp=2)
        p = driver.predict(request(candidates=[tp, tp]))
        self.assertIs(p.graphs[0].static_ir, p.graphs[1].static_ir)

    def test_strategy_slots_own_plan_identity(self):
        class Tagged(n.ScheduleStrategy):
            tag = "shared"

            def schedule(self, graph):
                return n.ExecutablePlan(graph, self.tag, self.tag)

        class Reverse(n.Scheduler):
            def generate_plans(self, graph, strategies):
                return [n.Scheduled(s.schedule(graph), "") for s in reversed(strategies)]

        r = request(strategies=[Tagged(), Tagged()], batch_size=1)
        outcomes = CostModel.mock().predict(r).outcomes
        self.assertEqual(len({o.result.plan.plan_id for o in outcomes}), 4)
        with self.assertRaisesRegex(ValueError, "strategy mismatch"):
            CostModel.mock(scheduler=Reverse()).predict(r)

    def test_backend_contracts(self):
        class WrongCompiler(n.DistributedCompiler):
            def compile(self, graphs, workload, hardware, candidate):
                return n.DistributedIR(candidate.candidate_id, "other")

        with self.assertRaisesRegex(ValueError, "mismatched graph"):
            CostModel.mock(compiler=WrongCompiler()).predict(request())

        class Both(n.Scheduler):
            def generate_plans(self, graph, strategies):
                return [n.Scheduled(s.schedule(graph), "rejected") for s in strategies]

        with self.assertRaisesRegex(ValueError, "both a plan and a rejection"):
            CostModel.mock(scheduler=Both()).predict(request())

        class EmptyReason(n.ScheduleStrategy):
            def schedule(self, graph):
                raise n.StrategyRejected()

        p = CostModel.mock().predict(request(strategies=[EmptyReason(), "ok"]))
        self.assertTrue(p.outcomes[0].reason)
        self.assertEqual(p.calls["plans"], 2)

    def test_bad_requests_and_results(self):
        for key in ("strategies", "candidates"):
            with self.assertRaisesRegex(TypeError, key):
                request(**{key: "mock-a"})
        for size in (0, -1, False, 2.5):
            with self.assertRaises(ValueError):
                request(batch_size=size)
        with self.assertRaises(ValueError):
            CostModel.mock().predict(
                request(workload=n.Workload("empty", [n.Microbatch([], 0)]))
            )
        with self.assertRaises(RuntimeError):
            load_request(FLOW, CONFIG)
        with self.assertRaises(ValueError):
            request(extractor=ModelExtractor())

        class Broken(n.Simulator):
            def run_batch(self, plans):
                return n.MockSimulator().run_batch(self.pick(plans))

        for pick in (
            lambda plans: plans[:-1],
            lambda plans: plans[::-1],
            lambda plans: [plans[0]] * 4,
        ):
            simulator = Broken()
            simulator.pick = pick
            with self.assertRaisesRegex(ValueError, "simulation"):
                CostModel.mock(simulator=simulator).predict(request())

        class Bug(n.ScheduleStrategy):
            def schedule(self, graph):
                raise RuntimeError("bad implementation")

        with self.assertRaisesRegex(RuntimeError, "bad implementation"):
            CostModel.mock().predict(request(strategies=[Bug()]))

    def test_evaluator_retries_are_atomic(self):
        class Feasible(n.Simulator):
            def run_batch(self, plans):
                return [n.SimulationResult(plan, n.Status.FEASIBLE, 2, mock=True) for plan in plans]

        result = CostModel.mock(simulator=Feasible()).predict(request())
        self.assertEqual(len(result.ranking.feasible), len(result.outcomes))
        first = result.outcomes[0]
        self.assertTrue(first.result.mock)
        evaluator = n.PlanEvaluator()
        with self.assertRaises(ValueError):
            evaluator.add_results([first, first])
        evaluator.add_results([first])
        self.assertEqual(len(evaluator.finish().outcomes), 1)

    def test_planner_must_account_for_every_candidate(self):
        class DropFirst(n.ParallelPlanner):
            def search(self, graphs, workload, hardware, space):
                return super().search(graphs, workload, hardware, space)[1:]

        with self.assertRaisesRegex(ValueError, "one decision per candidate"):
            CostModel.mock(planner=DropFirst()).predict(request())

    def test_formal_models(self):
        root = Path(__file__).resolve().parents[1] / "models"
        for name, counts in (
            ("qwen", [8355, 9090]),
            ("deepseek", [6662, 7267]),
            ("sensenova", [6149, 6319]),
        ):
            p = CostModel.mock().predict(root / (name + ".json"))
            self.assertEqual([g.static_ir.phase_count for g in p.graphs], counts)
            self.assertEqual(len(p.outcomes), 4)
            self.assertEqual(p.graphs[0].workload.tokens_per_step, 16384)
