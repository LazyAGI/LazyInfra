"""Native D09 and its legacy, mixed and edited-record paths."""
from copy import copy
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from costmodel.common.contracts import digest, dumps, loads
from costmodel.evaluation.evaluation import Evaluator, Reference, is_native, summary_digest
from costmodel.evaluation.facts import EventLower
from costmodel.planning.cp_sat import feedback, feedback_inputs
from costmodel.planning.ir import DependencyBuilder
from costmodel.planning.projection import RowMap
from costmodel.prediction import CostModel
from costmodel.search.search import SearchSession
from costmodel.simulation.native_records import Changes
from costmodel.simulation.run_record import ReplaySequence
from costmodel.simulation.simulator import Simulator
from tests.test_traffic import bind_probe, emit, f5


def forbid(*args, **kwargs):
    raise AssertionError("unexpected full projection")


class AssessmentTests(TestCase):
    @classmethod
    def setUpClass(cls):
        raw = f5()
        prepared = CostModel().prepare(raw["task"], raw["hardware"], raw["catalogs"])
        session = SearchSession(prepared, {"training": {}}, {"candidates": 1})
        job = session.next_work()
        cls.plan = job.plan
        cls.domain = session.planner.domain(job.plan.base)
        cls.result = session.evaluate(job)
        cls.record, = cls.result.records
        cls.legacy = loads(dumps(cls.result))

    def test_edited_and_mixed_records(self):
        self.assertTrue(is_native(self.record))
        self.assertFalse(is_native(copy(self.record)))
        self.assertFalse(is_native(replace(self.record)))
        edited = replace(self.record, time_ns=self.record.time_ns + 1)
        self.assertFalse(is_native(edited))
        self.assertNotEqual(edited.fingerprint, self.record.fingerprint)
        mixed = replace(self.result, records=(self.record, self.legacy.records[0], edited))
        with patch.object(Changes, "snapshot", forbid), patch.object(EventLower, "snapshot", forbid):
            full = mixed.fingerprint
            summary = mixed.summary
        self.assertEqual(full, digest(mixed))
        self.assertEqual(summary, summary_digest(mixed, [r.fingerprint for r in mixed.records]))

    def test_fused_activity_in_timed_window(self):
        builder = DependencyBuilder()
        emit(builder, "fused", 0, 5, activity=("compute", "comm"))
        plan = bind_probe(builder)
        for detail in (True, False):
            for mode, cycles in (("steady", 6), ("drain", 1)):
                sequence = ReplaySequence(cycles=cycles)
                reference = Reference((sequence,), 1, simulation={"mode": mode})
                record = Simulator().run(plan, sequence, recording=dict(detail=detail, journal="extended"))
                for item in (record, loads(dumps(record))):
                    result = Evaluator().evaluate(plan, (item,), reference)
                    self.assertEqual(result.step_ns, 5)
                    if not detail and mode == "steady":
                        self.assertFalse(result.overlap)
                    else:
                        activity = result.overlap[0]
                        self.assertEqual((activity.overlap_ns, activity.fused_ns), (0, result.metrics.duration_ns))
                        self.assertEqual(activity.uncovered_ns, result.metrics.duration_ns)

    def test_native_scoring_and_feedback(self):
        with (patch.object(Changes, "__getitem__", forbid), patch.object(Changes, "select", forbid),
              patch.object(Changes, "snapshot", forbid), patch.object(EventLower, "snapshot", forbid),
              patch.object(RowMap, "__getitem__", forbid), patch.object(RowMap, "values", forbid)):
            result = Evaluator().evaluate(self.plan, (self.record,), self.result.reference)
            self.assertEqual(result.summary, self.legacy.summary)
            self.assertEqual(result.fingerprint, self.legacy.fingerprint)
            hint = feedback_inputs(self.record)
            self.assertEqual(feedback(self.domain, (hint,)), feedback(self.domain, self.legacy.records))
            timeline = result.timeline(self.plan)
            exported = timeline.export()
        self.assertEqual(exported, self.legacy.timeline(self.plan).export())
        self.assertEqual(hint, feedback_inputs(self.legacy.records[0]))
        self.assertEqual(feedback(self.domain, (replace(hint, critical=(2, 2)),)), (2, 2))
