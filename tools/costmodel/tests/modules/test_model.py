import unittest

from costmodel import native
from costmodel.dsl import expand
from costmodel.ir import GradientTargets, differentiate, trace

STACK = """
layer Block
flow Stack<depth=2, mode:{fast,full}=fast> [x] -> [y] {
    [x] -> repeat $depth Block -> [hidden]
    match $mode -> [y] {
        fast { [hidden] -> SiLU -> [y] }
        full { [hidden] -> GELU -> [y] }
    }
}
flow Block [x] -> [y] { [x] -> proj:Linear<out:8> -> [y] }
"""


class FlowInterface(unittest.TestCase):
    def test_invalid_inactive_arm_is_reported_before_expansion(self):
        for change, error in (
            ("[missing] -> GELU -> [y]", "unbound missing"),
            ("[hidden] -> GELU -> [z]", "missing branch output.*y"),
            ("[hidden] -> UnknownOp -> [y]", "unknown UnknownOp"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                expand(STACK.replace("[hidden] -> GELU -> [y]", change), {})

    def test_reject_invalid_arguments(self):
        for arguments in (
            {"depth": 0},
            {"depth": True},
            {"mode": "other"},
            {"typo": 1},
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                expand(STACK, arguments)

    def test_recursive_call_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "recursive flow"):
            expand(STACK.replace("proj:Linear<out:8>", "Stack"), {})


class FlowBehavior(unittest.TestCase):
    def test_repeat_wires_each_call_to_previous_output(self):
        for depth, mode, final in ((1, "fast", "SiLU"), (3, "full", "GELU")):
            with self.subTest(depth=depth, mode=mode):
                program = expand(STACK, {"depth": depth, "mode": mode})
                ops = program["operators"]
                self.assertEqual([op["op"] for op in ops], ["Linear"] * depth + [final])
                self.assertEqual(len({op["path"] for op in ops}), depth + 1)
                source = "@x"
                for op in ops:
                    self.assertEqual(op["inputs"], [source])
                    source = op["path"] + ":0"
                self.assertEqual(program["outputs"], {"y": source})

    def test_repeated_parameters_are_distinct_unless_explicitly_tied(self):
        for share, expected in (("", ["p0", "p1"]), (",share:common", ["p0", "p0"])):
            with self.subTest(share=share):
                model = trace(
                    STACK.replace("out:8", "out:8" + share), {"x": {"shape": [2, 8]}}
                )
                left, right, _ = model.nodes
                self.assertNotEqual(left.layer, right.layer)
                self.assertEqual([left.params["W"], right.params["W"]], expected)
                self.assertEqual(len(model.parameters), len(set(expected)))
                self.assertEqual(model.stats["partition"]["calls"], 0)
                self.assertEqual(model.stats["workload"]["calls"], 0)


class AutogradBehavior(unittest.TestCase):
    def setUp(self):
        self.model = trace(
            """flow Net [x] -> [a,b] {
                [x] -> Linear<out:4> -> [hidden]
                [hidden] -> SiLU -> [a]
                [hidden] -> Linear<out:4> -> [b]
            }""",
            {"x": {"shape": [2, 4]}},
            goals=GradientTargets(inputs=["x"]),
        )

    def test_stop_at_branch_point_preserves_downstream_parameter_gradient(self):
        hidden = self.model.nodes[0].outputs["Y"]
        goals = GradientTargets(inputs=["x"], targets=["b"], stop=[hidden])
        changed = differentiate(self.model, goals)
        self.assertEqual(changed.seeds, [self.model.outputs["b"]])
        self.assertEqual(
            [[p.name for p in node.backward] for node in changed.nodes],
            [[], [], ["Wgrad"]],
        )
        self.assertEqual(changed.nodes[2].forward_reads[0], (hidden,))
        self.assertEqual(changed.stats["infer"]["calls"], 0)
        self.assertEqual(len(self.model.nodes[0].backward), 2)

    def test_explicit_empty_targets_disable_all_gradients(self):
        self.assertEqual(self.model.seeds, [self.model.outputs[k] for k in ("a", "b")])
        disabled = differentiate(self.model, GradientTargets(targets=[]))
        self.assertEqual(disabled.seeds, [])
        for node in disabled.nodes:
            self.assertFalse(node.backward)
            self.assertFalse(node.need)

    def test_frozen_downstream_weight_is_still_read_for_input_gradient(self):
        changed = differentiate(
            self.model, GradientTargets(targets=["b"], freeze=["p1"])
        )
        self.assertEqual([p.name for p in changed.nodes[2].backward], ["Dgrad"])
        self.assertEqual(changed.nodes[2].forward_reads[0], ("p1",))
        self.assertEqual([p.name for p in changed.nodes[0].backward], ["Wgrad"])
        self.assertFalse(changed.nodes[1].backward)


class ModelInterface(unittest.TestCase):
    def test_invalid_gradient_references(self):
        for field in ("inputs", "targets", "freeze", "stop"):
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "missing"),
            ):
                trace(
                    STACK,
                    {"x": {"shape": [2, 8]}},
                    goals=GradientTargets(**{field: ["missing"]}),
                )

    def test_reject_inconsistent_saved_input_and_gradient_routes(self):
        model = trace(STACK, {"x": {"shape": [2, 8]}})
        saved = model.portable()
        saved["values"]["@x"]["shape"][0] = 3
        with self.assertRaisesRegex(ValueError, "inconsistent input"):
            native.load(saved)
        saved = model.portable()
        saved["autograd"]["nodes"]["n0"]["need"] = []
        with self.assertRaises(ValueError):
            native.load(saved)
        self.assertEqual(native.load(model.portable()).portable(), model.portable())
