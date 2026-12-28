"""Full D09 identity on demand, including cache eviction and durable promotion."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from costmodel.common.contracts import digest
from costmodel.evaluation import evaluation
from costmodel.evaluation.archive import save_result
from costmodel.planning.columns import MemoryLimit, memory_budget
from costmodel.prediction import CostModel
from costmodel.search.history import Entry
from costmodel.search.search import SearchSession
from costmodel.search.search_journal import Journal
from costmodel.search.transactions import ResultStore
from tests.test_traffic import f5


class IdentityTests(TestCase):
    @classmethod
    def setUpClass(cls):
        raw = f5()
        raw["task"]["conditions"]["simulation"] = {"mode": "drain"}
        cls.prepared = CostModel().prepare(raw["task"], raw["hardware"], raw["catalogs"])

    def session(self):
        return SearchSession(self.prepared, {"training": {}}, {"candidates": 1}, history_cache=0)

    def test_live_eviction_snapshot_and_explicit_read(self):
        session = self.session()
        job = session.next_work()
        current = session.evaluate(job)
        original = evaluation.evaluation_digest
        full = []

        def encode(value, *, summary):
            if not summary:
                full.append(value.plan)
            return original(value, summary=summary)

        with patch.object(evaluation, "evaluation_digest", encode):
            session.commit(job, current)
            clone = self.session()
            clone.restore(session.snapshot())
            key = job.key
            self.assertEqual(session.evaluations.score(key), clone.evaluations.score(key))
            self.assertEqual(session.evaluations.feedback(key), clone.evaluations.feedback(key))
            first = clone.evaluations[key]
            second = session.evaluations[key]
            self.assertEqual(first.summary, second.summary)
            self.assertEqual(full, [])
            with ThreadPoolExecutor(2) as pool:
                hashes = list(pool.map(lambda ev: ev.fingerprint, (first, second, current)))
            self.assertEqual(hashes, [digest(current)] * 3)
            self.assertEqual(clone.evaluations[key].fingerprint, hashes[0])
            self.assertEqual(full, [current.plan])
            restored = pickle.loads(pickle.dumps(first))
            self.assertNotIn("_full_identity", vars(restored))
            self.assertEqual(restored.fingerprint, hashes[0])
            edited = replace(first, status="REJECTED")
            self.assertNotIn("_full_identity", vars(edited))
            self.assertNotEqual(edited.fingerprint, first.fingerprint)
            self.assertEqual(len(full), 2)
            entry = clone.evaluations.entries[key]
            with self.assertRaisesRegex(ValueError, "schedule"):
                entry.evaluate(replace(job.plan.schedule, base="another base"))

    def test_promote_to_durable_identity(self):
        session = self.session()
        job = session.next_work()
        current = session.evaluate(job)
        session.commit(job, current)
        entry = session.evaluations.entries[job.key]
        self.assertIsNone(entry.stored.fingerprint)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "store"
            journal = Journal(path)
            try:
                with journal.transaction():
                    stored = entry.persist(journal)
                self.assertEqual(stored.fingerprint, digest(current))
            finally:
                journal.close()
            source = Journal(path)
            try:
                cold = Entry.recover(self.session(), job.plan.base, stored, source)
                self.assertEqual(cold.get(True).fingerprint, stored.fingerprint)
                missing = replace(stored, fingerprint=None)
                with self.assertRaisesRegex(ValueError, "identity"):
                    Entry.recover(self.session(), job.plan.base, replace(missing, origin=missing.receipt()), source)
            finally:
                source.close()
            with memory_budget(1):
                for row in (current, current.records[0]):
                    output = Path(folder) / row.schema
                    with self.assertRaises(MemoryLimit):
                        save_result(output, row)
                    self.assertFalse(output.exists())

    def test_ticket_requires_full_identity(self):
        with ResultStore(None, self.session()) as store:
            lease, = store.claim_batch()
            current = store.session.evaluate(store.session.active[lease.key])
            self.assertEqual(store.commit(lease, current), "COMMITTED")
            self.assertEqual(store.tickets[lease.key].summary, digest(current))
            edited = replace(current, status="REJECTED")
            self.assertNotEqual(current.fingerprint, edited.fingerprint)
            self.assertEqual(store.commit(lease, edited), "CONFLICT")
