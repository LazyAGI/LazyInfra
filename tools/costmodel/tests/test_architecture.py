"""Request boundaries, model-aware lengths and complete publication."""

import gc
import json
import mmap
import os
import signal
import subprocess
import sys
import unittest
import weakref
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from costmodel import api
from costmodel import native as n
from costmodel.common.snapshot import ValueBudget, snapshot_arguments, typed
from costmodel.dsl import expand
from costmodel.supervision import (
    _reap,
    _watch,
    latest,
    runs,
    supervise,
    write_prediction,
)
from tests.modules.scenarios import devices, two_rank_step
from tests.test_predict import request

PROGRAM = expand("flow Net [x] -> [y] { [x] -> SiLU -> Linear<out:4> -> [y] }", {})
CONFIG = {"inputs": {"x": {"shape": [1, 2, 8]}}, "training": {"targets": []}}


def assemble(program=PROGRAM, config=CONFIG, **options):
    defaults = dict(api._DEFAULTS, hardware=devices(), candidates=[], strategies=[])
    return api._assemble(program, config, {**defaults, **options}, None).request


class AssemblyTest(unittest.TestCase):
    def test_empty_hardware_reports_missing_devices(self):
        empty = n.HardwareModel([], [])
        for backends in ({}, {"make_evaluator": lambda w, h: n.PlanEvaluator()}):
            error = self.assertRaisesRegex(ValueError, "missing devices")
            with self.subTest(backends=backends), error:
                api._predict_real(
                    PROGRAM,
                    CONFIG,
                    hardware=empty,
                    candidates=[],
                    strategies=[],
                    backends=backends,
                )
        with self.assertRaisesRegex(ValueError, "missing workload or hardware"):
            api.CostModel.mock().predict(request(hardware=empty))

    def test_real_assembly_and_outcomes_for_empty_search(self):
        class Planner(n.ParallelPlanner):
            def search(self, graphs, workload, hardware, space):
                self.input = graphs, workload, hardware
                return space

        planner = Planner()
        machine = devices()
        r = assemble()
        result = api._predict_real(
            PROGRAM,
            CONFIG,
            hardware=machine,
            candidates=[],
            strategies=[],
            workload=r.workload,
            backends={
                "planner": planner,
                "make_evaluator": lambda w, h: n.PlanEvaluator(),
            },
        )
        self.assertFalse(result.mock)
        self.assertEqual(result.outcomes[0].reason, "no candidates")
        self.assertEqual((result.calls["build"], result.calls["compile"]), (1, 0))
        graphs, w, h = planner.input
        self.assertIs(graphs.models[0], result.models[0])
        self.assertIs(w, r.workload)
        self.assertIs(h, machine)
        with self.assertRaisesRegex(ValueError, "expired"):
            n.ParallelPlanner.search(planner, graphs, w, h, [])

    def test_unknown_source_candidate_or_strategy_is_rejected_before_dispatch(self):
        class Trap:
            def extract(self, *args):
                raise AssertionError("sample extractor must not run")

        with self.assertRaises(TypeError):
            api._predict_real(request())
        with self.assertRaises(TypeError):
            api._predict_real(PROGRAM, mock=True)
        with self.assertRaises(TypeError):
            api._predict_real(PROGRAM, backends={"invalid": object()})
        with self.assertRaises(TypeError):
            assemble(Path("sample.py"), extractor=Trap())
        with self.assertRaises(ValueError):
            assemble(hardware=n.HardwareModel([], [], True))
        for invalid in ["sample", None, n.MockStrategy("sample")]:
            with self.assertRaises(TypeError):
                assemble(strategies=[invalid])
        with self.assertRaises(ValueError):
            assemble(candidates=None)
        circular = []
        circular.append(circular)
        with self.assertRaisesRegex(ValueError, "circular"):
            assemble(candidates={"mesh": n.Mesh(), "policy": {"nested": circular}})

    def test_prebuilt_model_arguments_and_default_inputs(self):
        model = n._build_many_real(assemble()).models[0]
        for source in (model, model.portable()):
            request = assemble(source, {})
            self.assertEqual(request.arguments, model.arguments)
            self.assertEqual(request.workload.tokens_per_step, 2)
            models = n._build_many_real(request)
            self.assertIs(models.models[0], request.models[0])
        with self.assertRaises(TypeError):
            assemble(model, {"inputs": None})

    def test_configuration_decoded_duplicates_and_typed_snapshots(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "request.json"
            file.write_text(
                r'{"microbatches":[{"effective_tokens":8,"effective_\u0074okens":0}]}'
            )
            with self.assertRaisesRegex(
                ValueError, r"microbatches.0.effective_tokens.*offsets"
            ):
                assemble(config=file)
        budget = ValueBudget(depth=6)
        node = [1, True]
        data = {"a": [node, node]}
        copy = snapshot_arguments(data, budget)
        self.assertIs(copy["a"][0], copy["a"][1])
        self.assertIsNot(copy["a"][0], node)
        self.assertEqual(
            typed(copy, budget), typed({"a": [[1, True], [1, True]]}, budget)
        )
        self.assertNotEqual(typed({"a": True}, budget), typed({"a": 1}, budget))
        self.assertNotEqual(typed({"a": [1]}, budget), typed({"a": (1,)}, budget))
        with self.assertRaisesRegex(ValueError, "depth"):
            snapshot_arguments({"x": node, "y": [[[[node]]]]}, budget)
        node.append(node)
        with self.assertRaisesRegex(ValueError, "circular"):
            assemble(config={**CONFIG, "arguments": data})
        tree = 1
        for _ in range(30):
            tree = [tree, tree]
        with self.assertRaisesRegex(ValueError, "expansion limit"):
            assemble(config={**CONFIG, "arguments": {"x": tree}})

    def test_model_ports_control_capacity_and_symbolic_masks(self):
        program = expand(
            "flow Net [q,k,v,m] -> [y] { [q,k,v,m] -> FlashAttention<head:4> -> [y] }",
            {},
        )
        kv = {"shape": [1, 5, 2, 4]}
        for axis in [5, "S"]:
            inputs = {
                "q": {"shape": [1, 3, 4, 4]},
                "k": kv,
                "v": kv,
                "m": {"shape": [3, axis], "dtype": "bool"},
            }
            cfg = {**CONFIG, "inputs": inputs, "symbols": {"S": 5}}
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                assemble(program, cfg)
            cfg["microbatches"] = [{"sequence_lengths": [3]}]
            graph = n._build_many_real(assemble(program, cfg))
            self.assertEqual(tuple(graph.models[0].spec("@m").shape), (3, 5))
            cfg["microbatches"] = [{"sequence_lengths": [5, 5, 5]}]
            with self.assertRaisesRegex(ValueError, "sequence lengths"):
                assemble(program, cfg)

    def test_feature_axis_and_default_length_allocation(self):
        cfg = {**CONFIG, "inputs": {"x": {"shape": ["B", 8]}}, "symbols": {"B": 2}}
        with self.assertRaises(ValueError):
            assemble(config=cfg)
        with self.assertRaises(ValueError):
            assemble(config={**cfg, "microbatches": [{"sequence_lengths": [8, 8]}]})
        r = assemble(config={**cfg, "microbatches": [{"sequence_lengths": [1, 1]}]})
        self.assertEqual(r.workload.tokens_per_step, 2)
        with self.assertRaises(MemoryError):
            assemble(config={"inputs": {"x": {"shape": [1 << 30, 1, 4]}}})
        for extent in [True, 0, 2.5, 2**63]:
            with self.assertRaises(ValueError):
                assemble(config={"inputs": {"x": {"shape": [1, extent, 8]}}})

    def test_mixed_candidate_names_reserve_ids_before_allocation(self):
        items = [n.Mesh()] * 10000 + [
            {"mesh": n.Mesh(), "candidate_id": f"candidate-{i}"} for i in range(10000)
        ]
        space = api._space(items, {})
        self.assertEqual(
            [x.candidate_id for x in space[:10000]],
            [f"candidate-{i}" for i in range(10000, 20000)],
        )
        with self.assertRaises(ValueError):
            api._space([space[0], space[0]], {})


class DriverBoundaryTest(unittest.TestCase):
    def test_existing_rejection_preserves_mappings_and_estimates(self):
        policy = {"nested": [2**53 + 1]}
        seed = n.ParallelCandidate(
            "seed", n.Mesh(tp=2), policy=policy, rejection="earlier"
        )

        class Planner(n.ParallelPlanner):
            def search(self, graphs, workload, hardware, space):
                fields = {"policy": policy, "rejection": "earlier", **self.change}
                return [n.ParallelCandidate("seed", space[0].mesh, **fields)]

        planner = Planner()

        def predict(candidate, **change):
            planner.change = change
            return api._predict_real(
                PROGRAM,
                CONFIG,
                candidates=[candidate],
                hardware=devices(),
                strategies=[],
                backends={
                    "planner": planner,
                    "make_evaluator": lambda w, h: n.PlanEvaluator(),
                },
            )

        for change in (
            {"device_by_rank": ["absent"]},
            {"replica_by_microbatch": [999]},
            {"estimated_bytes_by_rank": [1]},
            {"estimated_step_ns": Fraction(1, 5)},
            {"policy": {"nested": [float(2**53)]}},
            {"rejection": "later"},
        ):
            error = self.assertRaisesRegex(
                ValueError, "changed candidate seed at index 0"
            )
            with self.subTest(change=change), error:
                predict(seed, **change)
        self.assertEqual(predict(seed).outcomes[0].reason, "earlier")
        active = n.ParallelCandidate("seed", seed.mesh, policy=policy)
        result = predict(
            active,
            device_by_rank=["gpu1", "gpu0"],
            replica_by_microbatch=[0],
            estimated_bytes_by_rank=[16, 8],
            rejection="later",
        )
        self.assertEqual(result.outcomes[0].reason, "later")

    def test_progress_distinguishes_candidate_and_batch_numbers(self):
        model = api.CostModel.mock().predict(request()).models[0]
        rejected = n.ParallelCandidate("first", n.Mesh(), rejection="earlier")
        task = request(
            models=[model],
            candidates=[rejected, n.Mesh(tp=2), n.Mesh(tp=2)],
            batch_size=3,
            cache=False,
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "progress"
            path.touch()
            with patch.dict(os.environ, COSTMODEL_PROGRESS=str(path)):
                report = api.CostModel.mock().predict(task)
            rows = [line.split("\t") for line in path.read_text().splitlines()]
        self.assertEqual(list(report.batch_sizes), [3, 1])
        expected = {
            "prebuilt": [(1, 0)],
            "add_rejection": [(1, 1)],
            "compile": [(1, 2), (2, 3)],
            "generate_plans": [(1, 2), (2, 3)],
            "run_batch": [(1, 1), (2, 2)],
            "add_results": [(1, 1), (2, 2)],
            "finish": [(1, 0)],
        }
        for stage, pairs in expected.items():
            done = [r for r in rows if r[3:5] == [stage, "done"]]
            self.assertEqual([(int(r[5]), int(r[11])) for r in done], pairs, stage)
            self.assertTrue(all(r[6] == "0" and int(r[10]) > 0 for r in done))

    def test_both_acceptance_and_rejection_preserve_nested_policy_types(self):
        class Changed(n.ParallelPlanner):
            def search(self, graphs, workload, hardware, space):
                return [
                    n.ParallelCandidate(
                        "row",
                        space[0].mesh,
                        policy={"nested": [float(2**53)]},
                        rejection=self.rejection,
                    )
                ]

        for rejection in ("", "no"):
            planner = Changed()
            planner.rejection = rejection
            row = n.ParallelCandidate("row", n.Mesh(), policy={"nested": [2**53 + 1]})
            with self.assertRaisesRegex(ValueError, "changed candidate"):
                api._predict_real(
                    PROGRAM,
                    CONFIG,
                    candidates=[row],
                    hardware=devices(),
                    strategies=[],
                    backends={
                        "planner": planner,
                        "make_evaluator": lambda w, h: n.PlanEvaluator(),
                    },
                )

    def test_delegate_failure_cannot_be_swallowed(self):
        class Changed(n.ParallelPlanner):
            def search(self, graphs, workload, hardware, space):
                try:
                    super().search(graphs, workload, devices(), space)
                except ValueError:
                    return space

        with self.assertRaisesRegex(ValueError, "delegate arguments"):
            api._predict_real(
                PROGRAM,
                CONFIG,
                candidates=[],
                hardware=devices(),
                strategies=[],
                backends={
                    "planner": Changed(),
                    "make_evaluator": lambda w, h: n.PlanEvaluator(),
                },
            )

    def test_collector_identity_survives_python_round_trip(self):
        class Collector(n.PlanEvaluator):
            pass

        collector = Collector()
        driver = api.CostModel.mock(make_evaluator=lambda w, h: collector)
        driver.predict(request())
        with self.assertRaisesRegex(ValueError, "already claimed"):
            driver.predict(request())

    def test_bad_tail_status_delivers_nothing(self):
        delivered = []

        class Collector(n.PlanEvaluator):
            def add_results(self, records):
                delivered.extend(records)
                super().add_results(records)

        class Invalid(n.Simulator):
            def run_batch(self, plans):
                rows = [n.SimulationResult(p, n.Status.FEASIBLE, 2) for p in plans]
                rows[-1] = n.SimulationResult(
                    plans[-1], n.Status(99), diagnostic="invalid"
                )
                return rows

        driver = api.CostModel.mock(
            simulator=Invalid(), make_evaluator=lambda w, h: Collector()
        )
        with self.assertRaisesRegex(
            ValueError, "batch 1.*simulation position 3.*unknown simulation status"
        ):
            driver.predict(request())
        self.assertEqual(delivered, [])

    def test_repeated_large_model_releases_keys_and_wire_names(self):
        driver = api.CostModel.mock()
        source = Path(__file__).resolve().parents[1] / "models" / "qwen.json"
        retained = []
        for _ in range(3):
            report = driver.predict(source)
            self.assertTrue(report.models)
            del report
            gc.collect()
            _, live, pending, _ = n._host_usage()
            self.assertEqual(pending, 0)
            retained.append(live)
        self.assertLessEqual(max(retained[1:]), retained[0])

    def test_registration_failure_returns_constructor_storage(self):
        for create in (
            lambda: n._hold(512),
            lambda: n.Microbatch([1], 1),
            lambda: n.Workload("step", []),
            lambda: n.GradientTargets.from_training({"targets": ["x"]}),
            n.PlanEvaluator,
        ):
            n._request_boundary(create)
            gc.collect()
            limit, live, pending, _ = n._host_usage()
            failed = succeeded = False
            for available in range(0, 4096, 16):
                held = n._hold(limit - live - pending - available)
                try:
                    n._request_boundary(create)
                except MemoryError:
                    failed = True
                else:
                    succeeded = True
                finally:
                    del held
                self.assertEqual(n._host_usage()[1:3], (live, pending))
            self.assertTrue(failed and succeeded)
            n._request_boundary(create)

    def test_plan_transfer_and_batch_publication_under_quota(self):
        graph = two_rank_step().graph

        class Simulator(n.Simulator):
            def run_batch(self, plans):
                self.calls += 1
                self.batch = type(plans)
                return [n.SimulationResult(p, n.Status.FEASIBLE, 1) for p in plans]

        simulator = Simulator()

        def invoke(available=None):
            plans = [n.ExecutablePlan(graph, name, "fifo") for name in ("a", "b")]
            # Once pybind has the native vector, the original Python wrappers
            # must be gone. Re-wrapping either shared plan can hit the limit.
            items = (plans.pop() for _ in range(2))
            simulator.calls = 0
            # Keep the same number of registry entries during warmup and retry.
            limit, live, pending, _ = n._host_usage()
            occupied = 0 if available is None else limit - live - pending - available
            held = n._hold(occupied)
            try:
                rows = n._request_boundary(
                    lambda: n.Simulator.run_batch(simulator, items)
                )
            finally:
                del held
            self.assertEqual(simulator.calls, 1)
            self.assertIs(simulator.batch, tuple)
            self.assertIs(type(rows), list)
            self.assertEqual([r.plan.plan_id for r in rows], ["b", "a"])
            self.assertEqual([r.step_ns for r in rows], [1, 1])
            self.assertTrue(all(r.plan.graph is graph for r in rows))

        invoke()
        gc.collect()
        balance = n._host_usage()[1:3]
        failures = set()
        for available in range(0, 16384, 16):
            try:
                invoke(available)
            except MemoryError:
                failures.add(simulator.calls)
            else:
                break
            self.assertEqual(n._host_usage()[1:3], balance)
        else:
            self.fail("batch never fit the budget")
        self.assertEqual(failures, {0, 1})
        invoke()
        self.assertEqual(n._host_usage()[1:3], balance)

    def test_large_measurement_reserves_python_and_native_hex_digits(self):
        class Integer(int):
            def bit_length(self):
                raise AssertionError("the conversion must use the integer value")

        value = Integer(1 << 32767)
        gc.collect()
        limit, live, pending, _ = n._host_usage()
        # Each hexadecimal spelling needs 8192 digits, plus its own storage.
        for exact in (value, Fraction(1, value + 3)):
            held = n._hold(limit - live - pending - 2 * 8192)
            with self.assertRaises(MemoryError):
                n.Measurement("gpu", "op", 1, exact)
            del held
            self.assertEqual(n._host_usage()[1:3], (live, pending))
            self.assertEqual(n.Measurement("gpu", "op", 1, exact).elapsed_ns, exact)
            self.assertEqual(n._host_usage()[1:3], (live, pending))

    def test_retained_result_and_oversized_copy(self):
        plan = two_rank_step()
        event = n.TimelineEvent(Fraction(1, 10**700 + 1), 0, 1, "start")
        base = n._host_usage()[1]
        result = n.SimulationResult(plan, n.Status.FEASIBLE, 4, [0], [event] * 400)
        owner = weakref.ref(result)
        last = result.timeline[-1]
        del result
        self.assertIsNotNone(owner())
        self.assertEqual(last.at_ns, event.at_ns)
        self.assertGreater(n._host_usage()[1], base)
        del last
        gc.collect()
        self.assertIsNone(owner())
        self.assertLessEqual(n._host_usage()[1], base)
        limit, live, pending, _ = n._host_usage()
        held = n._hold(max(0, limit - live - pending - 16 * 1024**2))
        with self.assertRaises(MemoryError):
            n.SimulationResult(plan, n.Status.FEASIBLE, 4, [0], [event] * 200000)
        del held


class SupervisionTest(unittest.TestCase):
    def test_deadline_has_priority_exactly_after_limit(self):
        self.assertEqual(n._verdict(300_000_000_000, False, True), (False, 1))
        self.assertEqual(n._verdict(300_000_000_001, False, False), (True, 0))
        self.assertEqual(n._verdict(600_000_000_000, False, True), (True, 1))
        self.assertEqual(n._verdict(600_000_000_001, False, True), (True, 3))
        job = n._Run(mmap.mmap(-1, mmap.PAGESIZE))
        start = n._clock_ns()
        job.begin(start)
        child = subprocess.Popen(
            [sys.executable, "-B", "-c", "import time; time.sleep(10)"],
            start_new_session=True,
        )
        job.attach(child.pid)
        self.assertEqual(_watch(child, job, start, elapsed_floor=600_000_000_001), 3)
        _reap(child)
        self.assertEqual(child.returncode, -signal.SIGKILL)
        with self.assertRaises(ValueError):
            job.confirm()

    def test_two_predictions_and_a_failed_new_version(self):
        with TemporaryDirectory() as directory:
            command = [
                sys.executable,
                "-B",
                "-c",
                (
                    "from tests.test_predict import CostModel,request\n"
                    "for cache in (True, False): CostModel.mock().predict(request(cache=cache))"
                ),
            ]
            self.assertEqual(supervise(command, directory), 0)
            version = latest(directory)
            self.assertEqual(len(list(version.glob("prediction-*.jsonl"))), 2)
            self.assertEqual(next(runs(directory))["confirmed"], 2)
            self.assertEqual(
                supervise([sys.executable, "-B", "-c", "pass"], directory), 1
            )
            self.assertEqual(latest(directory), version)

    def test_incomplete_report_keeps_previous_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.jsonl"
            path.write_text("prior")
            q = n.Prediction(n.Ranking([], {}, []), 0, {}, {}, {}, graphs=[None])
            with self.assertRaisesRegex(ValueError, "report graph"):
                write_prediction(q, path)
            self.assertEqual(path.read_text(), "prior")
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_output_keeps_large_rationals_and_diagnostics(self):
        d = 10**700 + 1
        plan = two_rank_step()
        diagnostic = "oom 1/" + "1" + "0" * 699 + "1 0 1 0 12 11"
        failure = n.SimulationResult(
            plan, n.Status.OUT_OF_MEMORY, diagnostic=diagnostic
        )
        result = n.SimulationResult(plan, n.Status.FEASIBLE, Fraction(1, d))
        entry = n.Evaluation(result, 10**9 * d)
        id_ = plan.graph.candidate_id
        rows = [
            n.Outcome(0, id_, "simulate", "", 0, result),
            n.Outcome(1, id_, "simulate", diagnostic, 1, failure),
        ]
        q = n.Prediction(
            n.Ranking([entry], {id_: entry}, [failure]),
            0,
            {},
            {},
            {},
            graphs=[plan.graph],
            outcomes=rows,
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.jsonl"
            previous = (
                sys.get_int_max_str_digits()
                if hasattr(sys, "get_int_max_str_digits")
                else None
            )
            try:
                if previous is not None:
                    sys.set_int_max_str_digits(640)
                write_prediction(q, path)
            finally:
                if previous is not None:
                    sys.set_int_max_str_digits(previous)
            records = [json.loads(line) for line in path.read_text().splitlines()]
            results = [record for record in records if record[0] == "result"]
            self.assertEqual(results[0][2], ["1", format(d, "x")])
            self.assertEqual(results[1][4], diagnostic)
            self.assertIn(["feasible", 0, [format(10**9 * d, "x"), "1"]], records)
