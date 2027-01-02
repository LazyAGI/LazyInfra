import unittest

from costmodel import native
from costmodel.common.workload import Microbatch, Workload
from costmodel.dsl import expand
from costmodel.ir import GradientTargets


class WorkloadInterface(unittest.TestCase):
    def test_length_and_supervision_bounds_are_per_microbatch(self):
        inputs = {"x": {"shape": [2, 8, 4]}}
        valid = Microbatch([4, 5], 0, inputs)
        for lengths, tokens in (
            ([], 0),
            ([1], 1),
            ([2, 0], 2),
            ([2, 9], 1),
            ([4, 5], 10),
        ):
            with (
                self.subTest(lengths=lengths, tokens=tokens),
                self.assertRaises(ValueError),
            ):
                Workload(
                    "bad", [valid, Microbatch(lengths, tokens, inputs)]
                ).logical_inputs()

    def test_bool_is_not_a_token_count(self):
        with self.assertRaises(TypeError):
            Microbatch([True], 1)
        with self.assertRaises(TypeError):
            Microbatch([1], False)

    def test_step_token_count_cannot_wrap(self):
        maximum = 2**64 - 1
        with self.assertRaisesRegex(ValueError, "overflow"):
            _ = Workload(
                "large", [Microbatch([maximum], maximum), Microbatch([1], 1)]
            ).tokens_per_step


class WorkloadBehavior(unittest.TestCase):
    def test_token_capacity_distinguishes_text_images_and_unbatched_features(self):
        text = {"shape": ["B", "S"], "dtype": "i32"}
        image = {"shape": ["B", 256, 1024]}
        symbols = {"B": 2, "S": 17}
        for inputs in (
            {"ids": text, "patches": image},
            {"patches": image, "ids": text},
        ):
            self.assertEqual(native.token_capacity(inputs, symbols), (2, 17))
        self.assertEqual(native.token_capacity({"x": {"shape": [11, 64]}}, {}), (1, 11))
        ambiguous = {"x": {"shape": [2, 7, 8]}, "y": {"shape": [2, 9, 8]}}
        self.assertIsNone(native.token_capacity(ambiguous, {}))

    def test_same_shape_different_supervision_reuses_only_logical_structure(self):
        inputs = {"x": {"shape": [2, "S", 4]}}
        workload = Workload(
            "ragged",
            [
                Microbatch([3, 5], 7, inputs, {"S": 8}),
                Microbatch([6, 6], 12, inputs, {"S": 6}),
                Microbatch([8, 1], 0, inputs, {"S": 8}),
            ],
        )
        self.assertEqual(workload.tokens_per_step, 19)
        program = expand("flow Net [x] -> [y] { [x] -> Linear<out:8> -> [y] }", {})
        request = native.PredictRequest(
            program,
            {},
            GradientTargets(),
            [],
            workload,
            native.HardwareModel([], []),
            [],
            [],
        )
        graphs = native.build_many(request)
        self.assertEqual(list(graphs.by_microbatch), [0, 1, 0])
        self.assertEqual(
            [tuple(g.spec("@x").shape) for g in graphs.models], [(2, 8, 4), (2, 6, 4)]
        )
        self.assertEqual(
            [b.effective_tokens for b in workload.microbatches], [7, 12, 0]
        )
