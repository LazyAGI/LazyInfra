"""Python conversion and delegation at real prediction boundaries."""

import traceback
import unittest
from fractions import Fraction

from costmodel import api
from costmodel import native as n
from tests.modules.scenarios import devices, two_rank_step
from tests.test_architecture import CONFIG, PROGRAM


def predict(planner, *, compiler=None, candidates=()):
    backends = {"planner": planner, "make_evaluator": lambda w, h: n.PlanEvaluator()}
    if compiler is not None:
        backends["compiler"] = compiler
    return api._predict_real(
        PROGRAM,
        CONFIG,
        hardware=devices(),
        candidates=candidates,
        strategies=[],
        backends=backends,
    )


def tp_candidate():
    return n.ParallelCandidate(
        "tp2", n.Mesh(tp=2), device_by_rank=["gpu0", "gpu1"], replica_by_microbatch=[0]
    )


class DelegateTest(unittest.TestCase):
    def test_repeated_python_error_preserves_the_exception_and_traceback(self):
        first = ValueError("candidate iteration failed")
        caught = []

        def broken_space():
            yield from ()
            raise first

        class Planner(n.ParallelPlanner):
            def search(self, graphs, workload, hardware, space):
                if caught:
                    return (row for row in space)
                for items in (broken_space(), space):
                    try:
                        super().search(graphs, workload, hardware, items)
                    except ValueError as error:
                        caught.append(error)
                raise n.CandidateRejected("later rejection")

        planner = Planner()
        try:
            predict(planner)
        except ValueError as error:
            self.assertIs(error, first)
            frames = traceback.extract_tb(error.__traceback__)
            self.assertEqual(frames[-1].name, "broken_space")
        else:
            self.fail("delegation failure was lost")
        self.assertEqual(caught, [first, first])
        self.assertEqual(predict(planner).outcomes[0].reason, "no candidates")

    def test_nested_input_failure_precedes_the_outer_conversion(self):
        errors = []

        class Planner(n.ParallelPlanner):
            def search(self, graphs, workload, hardware, space):
                delegate = super().search

                def nested():
                    try:
                        delegate(graphs, workload, devices(), space)
                    except ValueError as error:
                        errors.append(str(error))
                    yield from self.rows

                try:
                    delegate(graphs, workload, hardware, nested())
                except ValueError as error:
                    errors.append(str(error))
                return space

        for rows in ([], [None]):
            planner = Planner()
            planner.rows = rows
            errors.clear()
            with self.assertRaisesRegex(ValueError, "delegate arguments"):
                predict(planner, candidates=[n.Mesh()])
            self.assertEqual(len(errors), 2)
            self.assertEqual(errors[0], errors[1])

    def test_lazy_result_cannot_resume_compilation_after_failure(self):
        compiled = []

        class Compiler(n.DistributedCompiler):
            def compile(self, graphs, workload, hardware, candidate):
                compiled.append(candidate.candidate_id)
                raise n.CandidateRejected("should not compile")

        class Planner(n.ParallelPlanner):
            def search(self, graphs, workload, hardware, space):
                delegate = super().search

                class Rows(list):
                    def __iter__(self):
                        try:
                            delegate(graphs, workload, devices(), space)
                        except ValueError:
                            yield from space

                return self.wrap(Rows(space))

        for wrap in (iter, lambda rows: rows):
            for candidates in ([], [tp_candidate()]):
                planner = Planner()
                planner.wrap = wrap
                with self.assertRaisesRegex(ValueError, "delegate arguments"):
                    predict(planner, compiler=Compiler(), candidates=candidates)
                self.assertEqual(compiled, [])

    def test_compiler_rejection_formatting_cannot_hide_a_failure(self):
        class Planner(n.ParallelPlanner):
            def search(self, graphs, workload, hardware, space):
                return space

        class Compiler(n.DistributedCompiler):
            def compile(self, graphs, workload, hardware, candidate):
                delegate = super().compile

                class Rejected(n.CandidateRejected):
                    def __str__(self):
                        try:
                            delegate(graphs, workload, devices(), candidate)
                        except ValueError:
                            return "later rejection"
                        return "unexpected success"

                raise Rejected()

        with self.assertRaisesRegex(ValueError, "delegate arguments"):
            predict(Planner(), compiler=Compiler(), candidates=[tp_candidate()])


class ResultBindingTest(unittest.TestCase):
    def test_exact_fields_use_the_value_of_integer_subclasses(self):
        class Integer(int):
            def bit_length(self):
                raise AssertionError("unexpected Python override")

        plan = two_rank_step()
        for value in (Integer(4), Integer(1 << 170), Fraction(1, (1 << 4096) + 1)):
            event = n.TimelineEvent(value, 0, 1, "run", amount=value)
            result = n.SimulationResult(
                plan, n.Status.FEASIBLE, value, timeline=[event]
            )
            self.assertEqual(result.step_ns, value)
            self.assertEqual(result.timeline[0].at_ns, value)
            self.assertEqual(result.timeline[0].amount, value)
        for value in (False, 1.0):
            with self.assertRaises(TypeError):
                n.TimelineEvent(value, 0, 1, "run")
            with self.assertRaises(TypeError):
                n.SimulationResult(plan, n.Status.FEASIBLE, value)

    def test_conversion_errors_identify_the_field(self):
        plan = two_rank_step()
        event = n.TimelineEvent(0, 0, 1, "run")
        for name in ("allocation", "resource"):
            with self.assertRaisesRegex(TypeError, name):
                n.TimelineEvent(0, 0, 1, "run", **{name: "gpu0"})
        args = {"plan": plan, "status": n.Status.FEASIBLE, "step_ns": 1}
        for name, value in (
            ("plan", "p1"),
            ("status", "FEASIBLE"),
            ("timeline", [event, "invalid"]),
            ("mock", "false"),
        ):
            with self.assertRaisesRegex(TypeError, name):
                n.SimulationResult(**{**args, name: value})

        def timeline():
            yield event
            raise LookupError("interrupted iteration")

        with self.assertRaisesRegex(LookupError, "interrupted iteration"):
            n.SimulationResult(**args, timeline=timeline())
        result = n.SimulationResult(**args, timeline=[event])
        self.assertIs(n.SimulationResult(**args, timeline=result.timeline).plan, plan)

        class Simulator(n.Simulator):
            def run_batch(self, plans):
                return [result, "invalid"]

        with self.assertRaisesRegex(TypeError, "run_batch result"):
            n.Simulator.run_batch(Simulator(), [plan, plan])
