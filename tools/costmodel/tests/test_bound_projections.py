"""Direct capacity, duration and rule projections must preserve the original proof."""
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from costmodel.evaluation.replay import _rules, precision_gap
from costmodel.planning.ir import InstructionTemplate, RankIR
from costmodel.search.bounds import _cuts, _fixed_requirements, coexist, stream_loops
from tests.test_columnar_plan import bind, graph


class ProofProjectionTests(TestCase):
    def test_rule_order_missing_and_first_rejection(self):
        base = graph(allocate=False)
        first, second, user = base.ranks[0].instructions
        first = replace(first, attrs={"implementation": "a"})
        second = replace(second, attrs={"implementation": "b"})
        base = replace(base, ranks={0: RankIR(0, (second, user, first))}).sealed()
        a = dict(id="A", conversion="C", numerical_family="F")
        b = dict(id="B", conversion="D")
        catalog = SimpleNamespace(rules={"a": a, "b": b, None: {"id": "absent"}})
        prepared = SimpleNamespace(task={}, catalog=catalog, snapshot=SimpleNamespace(conditions={}),
                                   keys=SimpleNamespace(prediction="V"))
        with patch.object(InstructionTemplate, "__init__", side_effect=AssertionError("row reconstruction")):
            self.assertEqual(list(_rules(base, catalog)), [a, b, {"id": "absent"}])
            self.assertEqual(precision_gap(prepared, base).reason, "forbidden_precision")
            prepared.task["allowed_conversions"] = ("C",)
            gap = precision_gap(prepared, base)
            self.assertEqual((gap.status, gap.reason, gap.location), ("REJECTED", "forbidden_precision", "B"))
            prepared.task["allowed_conversions"] = ("C", "D")
            gap = precision_gap(prepared, base)
            self.assertEqual((gap.status, gap.reason, gap.location), ("PENDING", "precision_evidence", "A"))
            evidence = dict(source="measured", version="V", status="PASS", conversion="C")
            prepared.snapshot.conditions["acceptance"] = dict(families={"F": evidence})
            del b["id"]
            with self.assertRaisesRegex(KeyError, "id"):
                precision_gap(prepared, base)

    def test_ordered_witness_exact_stage_terms_and_dynamic_work(self):
        base = graph()
        a, b, c = base.ranks[0].instructions
        a = replace(a, stages=({"essential": ({"FP32": 7},)},))
        b = replace(b, stages=({"key": {"primitive": {}}, "totals": {"x": 2}, "peaks": {"x": 3}},))
        base = replace(base, ranks={0: RankIR(0, (a, b, c))}).sealed()
        plan = bind(base)
        machine = SimpleNamespace(devices={0: {"peaks": {"FP32": 5}}}, capacities={})
        with patch.object(InstructionTemplate, "__init__", side_effect=AssertionError("row reconstruction")):
            sizes, peaks = coexist(_cuts(base))
            self.assertEqual(peaks[0], 40)
            self.assertEqual(sizes[0, a.id][1], 40)
            self.assertEqual(_fixed_requirements(base, machine, 2)[0].amount, 14)
            self.assertEqual(tuple(stream_loops(plan, machine, 1))[0].amount, Fraction(7, 5) + Fraction(2, 3))
        b = replace(b, attrs={"bitmap": (1,)})
        variant = replace(base, ranks={0: RankIR(0, (a, b, c))}).sealed()
        self.assertEqual(_fixed_requirements(variant, machine, 1), ())
        self.assertEqual(coexist(_cuts(variant))[1][0], 0)
        self.assertEqual(tuple(stream_loops(bind(variant), machine, 1))[0].amount, Fraction(7, 5))
