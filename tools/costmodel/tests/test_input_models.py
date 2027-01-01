"""Check all supplied models and each logical callback before reuse."""

import functools
import unittest

from costmodel import native as n
from costmodel.dsl import expand
from tests.modules.scenarios import devices


def build(program, specs, *, existing=(), cache=True, gradients=()):
    batches = [n.Microbatch([1], 1, inputs) for inputs in specs]
    request = n.PredictRequest(
        program, {}, n.GradientTargets(inputs=gradients), list(existing),
        n.Workload("inputs", batches), devices(), [], [], cache=cache,
    )
    return n.build_many(request)


@functools.cache
def adjust_rule():
    class Adjust(n.Op):
        def infer(self, context):
            self.forward += 1
            result = n.LogicalResult({"Y": context.x})
            if self.drift == "infer" and self.forward >= 2:
                result.forward.aliases = {"Y": n.View("X")}
            return result

        def backward(self, context):
            self.reverse += 1
            if self.drift == "backward" and self.reverse >= 2:
                phase = n.Phase("Backward")
                phase.aliases = {"dX": n.View("dY")}
                return [phase]
            return [n.Phase("Backward", ["dY"], ["dX"])]

    rule = Adjust()
    n.register_op("InputAdjust", rule)
    return rule


class InputModels(unittest.TestCase):
    def test_first_model_must_match_typed_flow_fields(self):
        specs = [{"x": {"shape": [1, 2, 4]}}]

        def definition(value):
            return expand(f"flow Net<m={value}> [x] -> [y] {{ [x] -> SiLU -> [y] }}", {})

        for integer, floating in ((1, 1.0), (9007199254740993, 9007199254740992.0)):
            program = definition(integer)
            model = build(program, specs).models[0]
            self.assertIs(build(program, specs, existing=[model]).models[0], model)
            with self.assertRaisesRegex(ValueError, "ModelIR"):
                build(definition(floating), specs, existing=[model])

    def test_only_supplemental_model_matches(self):
        program = expand("flow Net [x] -> [y] { [x] -> Linear<out:8> -> [y] }", {})
        base = {"x": {"shape": [1, 3, 4]}}
        wider = {"x": {"shape": [1, 3, 8]}}
        longer = {"x": {"shape": [1, 5, 4]}}
        first = build(program, [base]).models[0]
        second = build(program, [wider]).models[0]
        third = build(program, [longer]).models[0]
        for cache in (False, True):
            with self.assertRaisesRegex(ValueError, "ModelIR|parameters"):
                build(None, [wider], existing=[first, second], cache=cache)
            with self.assertRaisesRegex(ValueError, "ModelIR|parameters"):
                build(program, [wider], existing=[first], cache=cache)
            result = build(None, [longer], existing=[first, third], cache=cache)
            self.assertIs(result.models[0], third)

    def test_saved_multi_output_routes_match_a_fresh_spec(self):
        class Pair(n.Op):
            def infer(self, context):
                return n.LogicalResult({"Z": context.x, "A": context.x})

        if "InputPair" not in n.operators():
            n.register_op("InputPair", Pair(), n.Schema("InputPair", outputs=["Z", "A"]))
        program = expand(
            """flow Net [x,u] -> [z,a,y] {
                [x] -> InputPair -> [z,a]
                [u] -> SiLU -> [y]
            }""",
            {},
        )
        batches = [
            {"x": {"shape": [1, 2, 4]}, "u": {"shape": [1, 2, width]}}
            for width in (4, 8)
        ]
        saved = build(program, batches[:1]).models[0].portable()
        restored = n.load(saved)
        self.assertEqual(restored.portable(), saved)
        for cache in (True, False):
            result = build(program, batches, existing=[restored], cache=cache)
            self.assertEqual(list(result.by_microbatch), [0, 1])
            self.assertIs(result.models[0], restored)
        for changed in ([], ["X", "X"]):
            saved["nodes"]["n0"]["grad_routes"]["Z"] = changed
            with self.assertRaisesRegex(ValueError, "inconsistent infer.*routes.* -> "):
                build(program, batches, existing=[n.load(saved)])

    def test_logical_drift_stops_at_the_second_call(self):
        rule = adjust_rule()
        program = expand(
            "flow Net [x] -> [y] { [x] -> a:InputAdjust -> b:InputAdjust -> c:InputAdjust -> [y] }",
            {},
        )
        specs = [{"x": {"shape": [1, 2, 4]}}]
        for cache in (False, True):
            for method, prior, expected in (("infer", "a", (2, 0)), ("backward", "c", (3, 2))):
                rule.drift, rule.forward, rule.reverse = method, 0, 0
                with self.assertRaisesRegex(ValueError, f"inconsistent {method}") as failure:
                    build(program, specs, gradients=["x"], cache=cache)
                self.assertEqual((rule.forward, rule.reverse), expected)
                self.assertIn(f"Net/{prior}", str(failure.exception))
                self.assertIn("Net/b", str(failure.exception))
                self.assertRegex(str(failure.exception), "reads.* -> ")
            rule.drift, rule.forward, rule.reverse = None, 0, 0
            build(program, specs, gradients=["x"], cache=cache)
            self.assertEqual((rule.forward, rule.reverse), (3, 3))
