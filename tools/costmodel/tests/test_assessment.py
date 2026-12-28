"""Native D09 and its legacy, mixed and edited-record paths."""
from copy import copy
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from costmodel.common.contracts import digest, dumps, loads
from costmodel.evaluation.evaluation import Evaluator, is_native, summary_digest
from costmodel.evaluation.facts import EventLower
from costmodel.planning.cp_sat import feedback, feedback_inputs
from costmodel.planning.projection import RowMap
from costmodel.prediction import CostModel
from costmodel.search.search import SearchSession
from costmodel.simulation.native_records import Changes
from tests.test_traffic import f5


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
