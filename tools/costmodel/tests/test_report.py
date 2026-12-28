"""Report queries must keep exact evidence without expanding D08 events or plans."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from costmodel.common.contracts import dumps, loads
from costmodel.planning.columns import MemoryLimit, RowBatch, memory_budget, native
from costmodel.planning.ir import BasePlan, DependencyBuilder, InstructionTemplate, Packed, RankIR
from costmodel.prediction import predict
from costmodel.report import _path, summary
from costmodel.simulation.native_records import Changes
from costmodel.simulation.run_record import ReplaySequence
from costmodel.simulation.simulator import Simulator
from costmodel.validation.evidence import _stages, local_audit
from tests.test_traffic import THEORY, bind_probe, emit, f5, machine
from tests.trace_fixture import TraceRecorder


class ReportTests(TestCase):
    def test_packed_specs_follow_last_named_row(self):
        # A higher layer precedes a repeated row in emission order. The publish
        # key omits the layer, and the final profile is never launched.
        roles = ("left", "right", "publish", "unused")
        profiles = [dict(role=role, phase="forward", size=0, flops=0, kind="control",
                         stages=[dict(key="shared", amount=i)]) for i, role in enumerate(roles)]
        batch = RowBatch()
        for rank, profile, layer in [(0, 0, 6), (0, 2, 7), (0, 1, 4), (0, 0, 0), (0, 2, 0)]:
            batch.append(rank, rank, profile, 0, layer, 0, 0, 0, (), ())
        data = batch.seal(profiles, [(0, 0)] * len(profiles))
        packed = Packed(data, profiles, (), {"device": {"host_issue_ns": 0}}, ())
        base = BasePlan("task", "cfg", {0: RankIR(0, ())}, {}, packed, None, {}, {}, (), packed=packed)
        trace = TraceRecorder("test", 0, "synthetic")
        self.assertEqual(list(_stages(base, (trace.seal(0, {}, {}),))), [])
        trace.record(0, "register")
        record = trace.seal(0, {}, {})
        self.assertEqual(native.report_last_rows(packed.columns.handle, [False, False, True, False]), [0, 2, 4])
        expected = {}
        for instruction in base.materialize().instructions.values():
            expected[instruction.stages[0]["key"]] = instruction.stages[0]["amount"]
        with patch.object(InstructionTemplate, "__init__", side_effect=AssertionError("expanded profile")):
            stages = [s for group in _stages(base, (record,)) for s in group]
        self.assertEqual([s["amount"] for s in stages], [1, 0, 2])
        self.assertEqual({s["key"]: s["amount"] for s in stages}, expected)
        with memory_budget(1), self.assertRaises(MemoryLimit):
            list(_stages(base, (record,)))

    def test_detailed_summary_and_audit(self):
        result = predict(f5(), allow_static=True)
        evaluation = result.evaluation
        record, = evaluation.records
        self.assertIsInstance(record.changes, Changes)
        self.assertGreater(len(record.changes), 256)
        window = evaluation.windows[record.sequence]
        archived = loads(dumps(evaluation))

        def audit(value):
            return local_audit(result.prepared.performance, {value.plan: (result.plan, value)})

        expected = summary(replace(result, evaluation=archived))
        reference = audit(archived)
        path = list(_path(archived.records[0], window))
        self.assertTrue(reference.bindings)
        self.assertTrue(path)
        with patch.object(Changes, "__getitem__", side_effect=AssertionError("decoded full event")), \
                patch.object(InstructionTemplate, "__init__", side_effect=AssertionError("expanded plan")):
            self.assertEqual(dumps(summary(result)), dumps(expected))
            self.assertEqual(dumps(audit(evaluation)), dumps(reference))
            self.assertEqual(list(_path(record, window)), path)
            with self.assertRaisesRegex(ValueError, "foreign trace"):
                audit(replace(evaluation, plan="other"))

    def test_missing_domain_load_in_replayed_reference(self):
        builder = DependencyBuilder()
        for lane in range(2):
            stage = dict(key={"device": "g0", "kernel": str(lane)}, discrete={}, totals={"tx": 1000},
                         peaks={"tx": 100}, effective={"tx": 100})
            emit(builder, "transfer", lane, 0, services=(stage,))
        plan = bind_probe(builder)
        simulator = Simulator(machine=machine(), performance=THEORY, capacity={"tx": 100})
        record = simulator.run(plan)
        self.assertEqual(record.status, "COMPLETE")
        # Request a common arbitration domain only in the validation reference.
        bindings = {key: {"domain": "shared"} for key in plan.base.order}
        reference = SimpleNamespace(sequences=(ReplaySequence((dict(bindings=bindings),)),))

        def audit(value):
            evaluation = SimpleNamespace(plan=plan.fingerprint, source=plan.source, reference=reference,
                                         records=(value,), traced_plan=lambda supplied: supplied)
            return local_audit(THEORY, {"sample": (plan, evaluation)})

        expected = audit(loads(dumps(record)))
        self.assertEqual(len(expected.combinations), 1)
        self.assertIn("missing_load", expected.gaps["sample"].values())
        with patch.object(Changes, "__getitem__", side_effect=AssertionError("expanded journal")):
            self.assertEqual(dumps(audit(record)), dumps(expected))
