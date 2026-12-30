"""D11 binary result recovery and lease acceptance boundaries."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from costmodel.common.contracts import dumps, loads
from costmodel.evaluation.archive import load_result, save_result
from costmodel.evaluation.evaluation import Evaluation
from costmodel.planning.columns import MemoryLimit, memory_budget
from costmodel.planning.projection import Items
from costmodel.prediction import CostModel
from costmodel.search.history import Binary, Entry
from costmodel.search.search import SearchSession
from costmodel.search.transactions import Policy, ResultStore
from costmodel.simulation.native_records import Changes
from tests.test_traffic import f5


class SnapshotTests(TestCase):
    def test_malformed_d01_values(self):
        for row in ({}, float("inf"), [], ["list", "ab"], ["list", [], 2], ["rational", 1, 0],
                    ["map", [[0, 1], [False, 2]]],
                    ["record", "costmodel.contracts.NodeId", [["index", 1], ["index", 2]]]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                loads(json.dumps(["D01.v1", row]))


class BinaryHistoryTests(TestCase):
    @classmethod
    def setUpClass(cls):
        raw = f5()
        raw["task"]["conditions"]["simulation"] = {"mode": "drain"}
        cls.prepared = CostModel().prepare(raw["task"], raw["hardware"], raw["catalogs"])
        cls.args = cls.prepared, {"training": {}}, {"candidates": 3}
        result = SearchSession(*cls.args).run()
        cls.keys = result.coverage["proposals"]
        cls.locks = tuple(result.plans[key].schedule for key in cls.keys[:2])
        cls.answers = tuple(result.evaluations[key] for key in cls.keys[:2])

    def session(self):
        return SearchSession(*self.args, schedules=self.locks, continue_search=True, history_cache=0)

    def test_accepted_successor_survives_expiry(self):
        now = 0
        first, second = self.answers
        with ResultStore(None, self.session(), Policy(batch=2, lease_ns=100), clock=lambda: now) as store:
            a, b = store.claim_batch()
            now = 99
            self.assertEqual(store.commit(b, second), "BUFFERED")
            with self.assertRaisesRegex(ValueError, "foreign evaluation"):
                store.commit(b, first)
            now = 101
            self.assertEqual(store.commit(a, first), "STALE")
            self.assertEqual(store.commit(b, second), "DUPLICATE")
            self.assertFalse(store.settled)
            fresh, = store.claim_batch()
            self.assertEqual((fresh.key, fresh.slot), (a.key, a.slot))
            self.assertGreater(fresh.generation, a.generation)
            self.assertEqual(store.commit(a, first), "STALE")
            self.assertEqual(store.commit(fresh, first), "COMMITTED")
            self.assertEqual(store.settled, [a.key, b.key])
            self.assertEqual(store.commit(b, second), "DUPLICATE")

    def test_dispute_preserves_withdrawal_and_pause(self):
        first, second = self.answers
        with ResultStore(None, self.session()) as store:
            a, b = store.claim_batch()
            store.commit(a, first)
            store.commit(b, second)
            store.revoke((b.key,))
            store.cancel()
            self.assertEqual(store.commit(a, replace(first, status="REJECTED")), "CONFLICT")
            self.assertIn(b.key, store.session.revoked)
            self.assertIsNotNone(store.paused_at)
            self.assertEqual(store.session.stopped, "cancelled")

    def test_dispatch_failure_preserves_retry(self):
        with ResultStore(None, self.session()) as store:
            with patch("costmodel.search.transactions.rescreen", side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    store.run(workers=2)
            self.assertEqual([ticket.state for ticket in store.tickets.values()], ["RETRY"] * 2)
            self.assertEqual(store.run(workers=1).coverage["proposals"], self.keys)

    def test_recheck_clock_after_digest(self):
        now = 0
        original = Evaluation.fingerprint

        def crossing(answer):
            nonlocal now
            value = original.__get__(answer)
            now = 100
            return value

        with ResultStore(None, self.session(), Policy(lease_ns=100), clock=lambda: now) as store:
            lease, = store.claim_batch()
            now = 99
            with patch.object(Evaluation, "fingerprint", property(crossing)):
                self.assertEqual(store.commit(lease, replace(self.answers[0])), "STALE")
            self.assertEqual(store.tickets[lease.key].state, "RETRY")
            self.assertFalse(store.buffer)
            self.assertFalse(store.settled)

    def test_binary_recovery_feedback_and_export(self):
        first, second = self.answers
        with TemporaryDirectory() as folder:
            path = Path(folder) / "history"
            with (patch.object(Changes, "__getitem__", side_effect=AssertionError),
                  patch.object(Items, "snapshot", side_effect=AssertionError),
                  patch.object(Entry, "evaluate", side_effect=AssertionError),
                  ResultStore(path, self.session()) as store):
                a, b = store.claim_batch()
                self.assertEqual(store.commit(b, second), "BUFFERED")
                self.assertEqual(store.commit(a, first), "COMMITTED")
                detached = self.session()
                detached.restore(store.session.snapshot())
                self.assertEqual(detached.result().best_key, a.key)
                store.checkpoint()
            cold = self.session()
            with (patch.object(Entry, "evaluate", side_effect=AssertionError),
                  patch.object(Entry, "bind", side_effect=AssertionError),
                  patch.object(Changes, "__getitem__", side_effect=AssertionError),
                  patch.object(cold.compiler, "lower", wraps=cold.compiler.lower) as lower,
                  ResultStore(path, cold) as store):
                result = store.result()
                self.assertEqual(result.best_key, a.key)
                self.assertIsInstance(store.session.plans.entries[a.key].stored, Binary)
                self.assertTrue(cold.evaluations.feedback(a.key))
                lower.assert_not_called()
                third, = store.claim_batch()
                self.assertEqual(third.key, self.keys[2])
                self.assertTrue(store.session.archive.metrics["feedback_reads"])
            path.unlink()
            with ThreadPoolExecutor(2) as pool:
                def late_read(key):
                    return result.evaluations[key].records[0].changes[-1]
                self.assertEqual(tuple(pool.map(late_read, (a.key, b.key))),
                                 tuple(ev.records[0].changes[-1] for ev in self.answers))
            with memory_budget(1), self.assertRaises(MemoryLimit):
                result.evaluations[a.key]
            value = result.evaluations[a.key]
            record, = value.records
            self.assertEqual(record.changes.metrics["read_pages"], 1)
            column = memoryview(record.changes.handle.column(1, "time_ns"))
            snapshot = bytes(column)
            self.assertEqual(value, first)
            for item in (value, record):
                output = Path(folder) / item.schema
                raw = dumps(item).encode()
                with (patch.object(Items, "snapshot", side_effect=AssertionError),
                      patch.object(Changes, "__getitem__", side_effect=AssertionError)):
                    key = save_result(output, item)
                self.assertEqual(output.read_bytes(), raw)
                self.assertEqual(key, sha256(raw).hexdigest())
                self.assertEqual(load_result(output, expected=key), item)
            del result, value, record, item, store
            self.assertTrue(column.readonly)
            self.assertEqual(bytes(column), snapshot)

    def test_disk_full_rolls_back_then_retry(self):
        with TemporaryDirectory() as folder, ResultStore(Path(folder)/"log", self.session()) as store:
            lease, = store.claim_batch(workers=1)
            db = store.journal.db
            pages, = db.execute("PRAGMA page_count").fetchone()
            db.execute(f"PRAGMA max_page_count={pages}")
            before = tuple(db.iterdump())
            with self.assertRaises(sqlite3.OperationalError) as err:
                store.commit(lease, self.answers[0])
            self.assertEqual(err.exception.sqlite_errorcode, sqlite3.SQLITE_FULL)
            self.assertEqual(tuple(db.iterdump()), before)
            self.assertFalse(store.settled)
            db.execute("PRAGMA max_page_count=100000")
            self.assertEqual(store.commit(lease, self.answers[0]), "COMMITTED")
            self.assertEqual(store.settled, [lease.key])
