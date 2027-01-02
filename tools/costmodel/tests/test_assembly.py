"""Real request preparation, including paths available without optional backends."""

import gc
import gzip
import json
import unittest
import weakref
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from costmodel import api
from costmodel import native as n
from costmodel.common.snapshot import ValueBudget, snapshot, typed
from costmodel.dsl import expand
from tests.modules.scenarios import GEMM, devices
from tests.test_architecture import assemble

PROGRAM = expand("flow Net [x] -> [y] { [x] -> Linear<out:4> -> [y] }", {})
CONFIG = {"inputs": {"x": {"shape": ["B", 8]}}, "symbols": {"B": 2}}


def batch(lengths, **options):
    return n.Microbatch(lengths, sum(lengths), **options)


class AssemblyInputs(unittest.TestCase):
    def test_ports_are_checked_before_hardware_for_every_workload(self):
        good = batch([1, 1], **CONFIG)
        workload = n.Workload("complete", [good] * 3)
        request = assemble(PROGRAM, CONFIG, workload=workload)
        model = n._build_many_real(request).models[0]
        for source in (PROGRAM, model):
            self.assertIs(
                assemble(source, CONFIG, workload=workload).workload, workload
            )
            for index in range(3):
                for defaults in (CONFIG, {}, {"inputs": CONFIG["inputs"]}):
                    rows = [good] * 3
                    rows[index] = batch([4, 4], **defaults)
                    message = f"microbatch {index}"
                    if source is model:
                        message += " model 0"
                    with (
                        self.subTest(index=index, defaults=defaults),
                        self.assertRaisesRegex(
                            n.CostModelError, message + ".*sequence lengths"
                        ),
                    ):
                        assemble(
                            source,
                            CONFIG,
                            workload=n.Workload("step", rows),
                            hardware=None,
                        )

    def test_first_bad_microbatch_precedes_model_lookup(self):
        cfg = {**CONFIG, "microbatches": [{"sequence_lengths": [1, 1]}] * 3}
        model = n._build_many_real(assemble(PROGRAM, cfg)).models[0]
        for index in range(3):
            for new, message in (
                ({"inputs": {"x": {"shape": ["unknown", 8]}}}, "unbound dimension"),
                ({"symbols": {"B": 3}}, "missing ModelIR"),
                ({"sequence_lengths": [4, 4]}, "model 0.*sequence lengths"),
            ):
                rows = cfg["microbatches"].copy()
                rows[index] = {**rows[index], **new}
                with (
                    self.subTest(index=index, new=new),
                    self.assertRaisesRegex(
                        n.CostModelError, f"microbatch {index}.*{message}"
                    ),
                ):
                    assemble(model, {**cfg, "microbatches": rows})

    def test_partial_workload_needs_only_one_native_length_copy(self):
        count = 1 << 16
        config = {"inputs": {"x": {"shape": [count, 300, 1]}}}
        original = n.Workload("step", [batch([300] * count)])
        options = dict(
            api._DEFAULTS,
            hardware=devices(),
            candidates=[],
            strategies=[],
            workload=original,
        )

        def prepare():
            return n._request_boundary(
                lambda: api._assemble(PROGRAM, config, options, None)
            )

        for remaining in (count * 8, count * 16):
            limit, live, pending, _ = n._host_usage()
            pressure = n._hold(limit - live - pending - remaining)
            try:
                if remaining == count * 8:
                    with self.assertRaises(MemoryError):
                        prepare()
                else:
                    context = prepare()
                    self.assertEqual(context.calls["length_reads.assemble.copy"], count)
                    self.assertEqual(context.calls["length_reads.build.walk"], count)
                    copied = context.request.workload.microbatches[0]
                    self.assertEqual(copied.inputs, config["inputs"])
                    self.assertEqual(
                        copied.sequence_lengths,
                        original.microbatches[0].sequence_lengths,
                    )
                    self.assertFalse(original.microbatches[0].inputs)
            finally:
                del pressure

    def test_legacy_load_and_backward_have_stage_time(self):
        class Empty(n.ParallelPlanner):
            def search(self, models, workload, hardware, space):
                return space

        cfg = {"inputs": {"x": {"shape": [1, 2, 8]}}, "training": {"inputs": ["x"]}}
        model = n._build_many_real(assemble(PROGRAM, cfg)).models[0]
        for complete in (True, False):
            saved = model.portable()
            del saved["logic"]
            if not complete:
                del saved["autograd"]
            report = api._predict_real(
                saved,
                cfg,
                hardware=devices(),
                candidates=[],
                strategies=[],
                backends={
                    "planner": Empty(),
                    "make_evaluator": lambda w, h: n.PlanEvaluator(),
                },
            )
            self.assertEqual(report.calls["load_model"], 1)
            self.assertGreater(report.stage_ns["load_model"], 0)
            self.assertEqual(report.calls["prebuilt"], 1)
            self.assertEqual(report.calls.get("prepare_backward", 0) > 0, not complete)
            self.assertEqual(report.models[0].portable(), model.portable())

    def test_config_and_model_keep_json_encodings_and_duplicate_checks(self):
        cfg = {"inputs": {"x": {"shape": [1, 2, 8]}}}
        model = n._build_many_real(assemble(PROGRAM, cfg)).models[0]
        with TemporaryDirectory() as directory:
            for encoding in ("utf-8-sig", "utf-16", "utf-32-be"):
                for suffix in (".json", ".json.gz"):

                    def write(name, text, suffix=suffix, encoding=encoding):
                        path = Path(directory) / (name + suffix)
                        content = text.encode(encoding)
                        path.write_bytes(
                            gzip.compress(content)
                            if suffix.endswith(".gz")
                            else content
                        )
                        return path

                    source = write("model", json.dumps(model.portable()))
                    config = write("config", json.dumps(cfg))
                    self.assertEqual(
                        assemble(source, config).workload.tokens_per_step, 2
                    )
                    write("config", r'{"inputs": {}, "inpu\u0074s": {}}')
                    with self.assertRaisesRegex(
                        ValueError, "duplicate key inputs.*offsets"
                    ):
                        assemble(source, config)


class AssemblySelections(unittest.TestCase):
    def test_model_iteration_cannot_change_selected_rows_or_strategies(self):
        first, second = n.ScheduleStrategy(), n.ScheduleStrategy()
        candidates = [
            {"mesh": {"tp": 2}, "candidate_id": "old", "policy": {"names": ["one"]}}
        ]
        strategies = [first, second, first]

        class Models:
            def __iter__(self):
                candidates[0]["policy"]["names"].append("two")
                candidates[0]["mesh"]["tp"] = 4
                candidates.clear()
                strategies.pop()
                return iter(())

        cfg = {
            "inputs": {"x": {"shape": [1, 2, 8]}},
            "candidates": candidates,
            "strategies": strategies,
        }
        request = assemble(
            PROGRAM, cfg, models=Models(), candidates=None, strategies=None
        )
        (row,) = request.search_space
        self.assertEqual(
            (row.candidate_id, row.mesh.tp, row.policy), ("old", 2, {"names": ["one"]})
        )
        self.assertEqual(list(request.strategies), [first, second, first])

    def test_iterators_are_deferred_and_consumed_only_once(self):
        events = []
        strategy = n.ScheduleStrategy()

        def items(name, value):
            events.append(name)
            yield value

        options = {
            "candidates": items("candidate", n.Mesh()),
            "strategies": items("strategy", strategy),
        }
        with self.assertRaises(ValueError):
            assemble(hardware=None, **options)
        self.assertEqual(events, [])
        request = assemble(**options)
        self.assertEqual(events, ["candidate", "strategy"])
        self.assertIs(request.strategies[0], strategy)

    def test_generator_growth_obeys_the_live_host_limit(self):
        for key, item in (
            ("candidates", n.Mesh()),
            ("strategies", n.ScheduleStrategy()),
        ):
            pulled = 0

            def rows(item=item):
                nonlocal pulled
                for _ in range(200000):
                    pulled += 1
                    yield item

            limit, live, pending, _ = n._host_usage()
            pressure = n._hold(limit - live - pending - (1 << 20))
            try:
                with self.assertRaises(MemoryError):
                    n._request_boundary(lambda key=key: assemble(**{key: rows()}))
                self.assertLess(pulled, 200000)
            finally:
                del pressure
            self.assertEqual(n._host_usage()[2], pending)
            self.assertTrue(assemble(**{key: [item]}))

    def test_subclass_properties_are_read_before_the_next_item(self):
        policy = {"names": ["old"]}

        class Candidate(n.ParallelCandidate):
            @property
            def policy(self):
                return policy

        def rows():
            yield Candidate("typed", n.Mesh())
            policy["names"].append("new")

        request = assemble(candidates=rows())
        self.assertEqual(request.search_space[0].policy, {"names": ["old"]})

    def test_native_candidates_views_and_exact_policy_merge(self):
        candidate = n.ParallelCandidate(
            "named",
            n.Mesh(tp=2),
            ["gpu1", "gpu0"],
            {"n": 1},
            [0],
            [100, 200],
            Fraction(13, 7),
            {"names": ["here"]},
            "later",
        )
        self.assertIs(api._space(candidate, {})[0], candidate)
        with self.assertRaisesRegex(ValueError, "duplicate candidate id"):
            api._space([candidate, api._fields(candidate)], {})
        for key in ("", [], 2):
            with self.assertRaisesRegex(ValueError, "empty or duplicate"):
                api._space({"mesh": n.Mesh(), "candidate_id": key}, {})
        with self.assertRaises(TypeError):
            api._space(n.ParallelCandidate("bad", n.Mesh(), policy=[]), {})

        model = n._build_many_real(assemble()).models[0]
        shape = model.spec("@x").shape
        self.assertEqual(snapshot(shape, ValueBudget()), list(shape))
        self.assertEqual(typed(shape, ValueBudget()), typed(list(shape), ValueBudget()))
        cfg = {
            "inputs": {"x": {"shape": shape}},
            "training": {"names": ["other"], "keep": True},
        }
        original = assemble(PROGRAM, cfg, candidates=candidate)
        copied = assemble(PROGRAM, cfg, candidates=api._fields(candidate))
        self.assertEqual(original.search_space[0], copied.search_space[0])
        self.assertEqual(
            original.search_space[0].policy, {"names": ["here"], "keep": True}
        )
        self.assertEqual(candidate.policy, {"names": ["here"]})
        self.assertEqual(original.workload.tokens_per_step, 2)


class AssemblyHardware(unittest.TestCase):
    def test_explicit_hardware_records_why_calibration_was_skipped(self):
        class Empty(n.ParallelPlanner):
            def search(self, models, workload, hardware, space):
                return space

        class Trap:
            def __iter__(self):
                raise AssertionError("measurements consumed")

            def calibrate(self, *args):
                raise AssertionError("unexpected calibration")

        with patch.object(n, "_progress", wraps=n._progress) as progress:
            report = api._predict_real(
                PROGRAM,
                {"inputs": {"x": {"shape": [1, 2, 8]}}},
                hardware=devices(),
                specification=Trap(),
                measurements=Trap(),
                calibrator=Trap(),
                candidates=[],
                strategies=[],
                backends={
                    "planner": Empty(),
                    "make_evaluator": lambda w, h: n.PlanEvaluator(),
                },
            )
        progress.assert_any_call(
            "calibrate", "skipped.explicit_hardware", 0, True, 0, 0
        )
        self.assertEqual(report.calls["calibrate.skipped.explicit_hardware"], 1)
        self.assertEqual(report.calls.get("calibrate", 0), 0)

    def test_request_releases_a_hardware_back_reference(self):
        class Hardware(n.HardwareModel):
            pass

        machine = devices()
        hardware = Hardware(machine.devices, machine.links)
        ref = weakref.ref(hardware)
        request = assemble(hardware=hardware)
        hardware.request = request
        del hardware
        self.assertIs(ref(), request.hardware)
        with self.assertRaises(AttributeError):
            request.extra = 0
        del request
        gc.collect()
        self.assertIsNone(ref())

    @unittest.skipUnless(
        all(
            hasattr(n, name)
            for name in ("_cal", "_rank", "_search", "_sched", "_sim", "_eval")
        ),
        "requires all prediction backends",
    )
    def test_replacement_hardware_survives_callbacks_and_standalone_graphs(self):
        class Hardware(n.HardwareModel):
            pass

        class Replacement:
            def calibrate(self, spec, measurements):
                result = n._cal().calibrate(spec, measurements)
                hardware = Hardware(result.devices, result.links)
                self.ref = weakref.ref(hardware)
                return hardware

        class Planner(n.ParallelPlanner):
            def search(self, models, workload, hardware, space):
                self.original = hardware is replacement.ref()
                return super().search(models, workload, hardware, space)

        class Compiler(n.DistributedCompiler):
            def compile(self, models, workload, hardware, candidate):
                self.original = hardware is replacement.ref()
                self.graph = super().compile(models, workload, hardware, candidate)
                return self.graph

        for source in ("compiler", "report", "plan"):
            with self.subTest(source=source):
                planner, compiler = Planner(), Compiler()
                replacement = Replacement()
                report = api._predict_real(
                    PROGRAM,
                    {
                        "inputs": {"x": {"shape": [1, 2, 8]}},
                        "training": {"targets": []},
                    },
                    specification=devices(("a",), capacities=[1 << 22]),
                    measurements=[n.Measurement("gpu0", GEMM, 48, 4)],
                    calibrator=replacement,
                    candidates=[n.Mesh()],
                    strategies=[n._sched()],
                    backends={"planner": planner, "compiler": compiler},
                )
                self.assertTrue(planner.original and compiler.original)
                self.assertIs(report.graphs[0].hardware, replacement.ref())
                self.assertEqual(report.calls["calibrate"], 1)
                self.assertNotIn("calibrate.skipped.explicit_hardware", report.calls)
                if source == "compiler":
                    graph = compiler.graph
                del compiler.graph
                if source == "report":
                    graph = report.graphs[0]
                if source == "plan":
                    graph = report.outcomes[0].result.plan.graph
                del report
                gc.collect()
                self.assertIs(graph.hardware, replacement.ref())
                graph.hardware.graph = graph
                del graph
                gc.collect()
                self.assertIsNone(replacement.ref())
