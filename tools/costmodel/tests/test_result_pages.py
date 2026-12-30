"""Regression tests for detached D08 pages and the public D10 history."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from costmodel.common.contracts import _compact_json, _encode, dumps, loads
from costmodel.evaluation.archive import load_result, save_result
from costmodel.planning.columns import MemoryLimit, memory_budget, native
from costmodel.simulation.native_records import Changes, run_record, restore
from costmodel.prediction import CostModel
from costmodel.search.search import SearchSession
from costmodel.search.transactions import ResultStore
from costmodel.simulation.result_pages import PageWriter
from tests.memory_fixture import MemoryPool
from tests.native import probes
from tests.test_traffic import f5
from tests.trace_fixture import TraceRecorder


def paged(record):
    writer = PageWriter()
    for event in record.changes:
        writer.append(_compact_json(_encode(event)).encode())
    return replace(record, changes=writer.seal(record.boundaries))


def native_pages(record):
    handle, _ = probes.record_replay(record, True, True)
    return run_record(handle)


class ResultPageTests(TestCase):
    def test_settled_pages_keep_the_public_digest(self):
        raw = f5()
        prepared = CostModel().prepare(raw["task"], raw["hardware"], raw["catalogs"])
        session = SearchSession(prepared, {"training": {}}, {"candidates": 1}, history_cache=0)
        with ResultStore(None, session) as store:
            lease, = store.claim_batch()
            value = session.evaluate(session.active[lease.key])
            self.assertIsInstance(value.records[0].changes, Changes)
            self.assertTrue(value.records[0].changes.handle.pages)
            self.assertEqual(store.commit(lease, value), "COMMITTED")
            state = store.journal.restore()
            stored = state["plans"][lease.key]
            self.assertEqual(stored.fingerprint, value.fingerprint)
            self.assertEqual(stored.fingerprint, state["tickets"][lease.key].summary)
            changed = replace(stored, fingerprint=stored.receipt())
            with self.assertRaisesRegex(ValueError, "inconsistent ticket digest"):
                store._check_prefix(dict(state, plans={lease.key: changed}))

    def test_private_filter_checks_nested_kinds(self):
        from costmodel.simulation.memory import MemoryRequest

        pool = MemoryPool(32)
        pool.reserve(MemoryRequest(1))
        trace = TraceRecorder("test", 0, "synthetic")
        trace.record(0, "memory", snapshot=pool.snapshot())
        trace.record(1, "other", nested={"kind": "memory"})
        trace.record(2, 'event🌊"', nested={"kind": "interval"})
        trace.record(3, "interval")
        record = trace.seal(3, {}, {})
        indexed = paged(record)
        for kind in ("memory", "interval", "absent", 'event🌊"'):
            self.assertEqual(indexed.select(kind), record.select(kind))
        trace = TraceRecorder("typed", 0, "synthetic")
        trace.record(0, "memory", snapshot=pool.snapshot())
        trace.record(1, "timer", nested={"kind": "memory"})
        trace.record(2, "grouping", nested={"kind": "timer"})
        record = trace.seal(2, {}, {})
        indexed = native_pages(record)
        selected = native.timeline_rows(indexed.changes.handle, 0, {"memory": (), "absent": ()})
        self.assertEqual([row[0] for row in selected], ["memory"])
        for kind in ("memory", "timer", "absent", 'event🌊"'):
            self.assertEqual(indexed.select(kind), record.select(kind))

    def test_boundaries_and_detached_bytes(self):
        trace = TraceRecorder("test", 0, "synthetic")
        for i in range(513):
            trace.record(i, "event", i % 11, note='[]",🌊', data=bytes(i % 7))
        record = trace.seal(512, {}, {})
        packed = paged(record)
        self.assertEqual(packed.changes[255:257], record.changes[255:257])
        self.assertEqual(packed.changes[::-13], record.changes[::-13])
        self.assertEqual(packed.select("event", 5), record.inspect(5))
        self.assertEqual(packed.fingerprint, record.fingerprint)
        view = packed.changes.view(-1)
        self.assertEqual(packed.changes._pages.raw(-1), view)
        with memory_budget(1), self.assertRaises(MemoryLimit):
            packed.changes[-1]
        self.assertTrue(view.readonly)
        self.assertTrue(view.obj.borrowed)
        with self.assertRaises(TypeError):
            packed.changes._pages.append(record.changes[0])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run"
            with memory_budget(1), self.assertRaises(MemoryLimit):
                save_result(path, packed)
            self.assertFalse(path.exists())
            key = save_result(path, packed)
            self.assertEqual(path.read_bytes(), dumps(record).encode())
            self.assertEqual(load_result(path, expected=key), record)
            with self.assertRaises(ValueError):
                load_result(path, expected="wrong")
        del packed
        self.assertTrue(bytes(view).startswith(b'["record"'))

    def test_commit_retry_and_snapshot(self):
        raw = f5()
        prepared = CostModel().prepare(raw["task"], raw["hardware"], raw["catalogs"])

        def session():
            return SearchSession(prepared, {"training": {}}, {"candidates": 1}, history_cache=0)

        source = session()
        job = source.next_work()
        evaluation = source.evaluate(job)
        original = source.snapshot()
        with patch.object(source.archive.store, "put_bytes", side_effect=OSError("storage full")):
            with self.assertRaises(MemoryLimit) as error:
                source.commit(job, evaluation)
        self.assertEqual(error.exception.failure.reason, "storage")
        self.assertEqual(source.snapshot(), original)
        source.commit(job, evaluation)
        self.assertFalse(source.archive.cache)
        self.assertIs(original.plans[job.key], job.plan)
        with memory_budget(1), self.assertRaises(MemoryLimit):
            source.evaluations[job.key]
        self.assertEqual(source.evaluations[job.key], evaluation)
        self.assertEqual(source.plans[job.key], job.plan)
        state = source.snapshot()
        restored = session()
        restored.restore(loads(dumps(state)))
        self.assertEqual(restored.snapshot(), state)
        with self.assertRaises(ValueError):
            restored.restore(replace(state, evaluations={job.key: replace(evaluation, plan="wrong")}))

    def test_page_symbols_preserve_identity_and_wire_bytes(self):
        from concurrent.futures import ThreadPoolExecutor
        from costmodel.common.contracts import ExecutionId, InstructionId

        trace = TraceRecorder("shared", 0, "synthetic")
        for page in range(3):
            instruction = InstructionId(0, "stage", 1, "op", page, None, "body")
            instance = ExecutionId("probe", 0, 0, 0, 0, instruction)
            for i in range(256):
                trace.record(page * 256 + i, "ready", instance, peer=instance, token=(instruction, True, 1))
        original = trace.seal(768, {}, {})
        indexed = native_pages(original)
        self.assertEqual(indexed.fingerprint, original.fingerprint)
        self.assertEqual(dumps(indexed), dumps(original))
        self.assertLess(indexed.changes.metrics["written_bytes"], len(dumps(original).encode()) // 2)
        flat = paged(original)
        indices = [1, 511, 256, 512, 767, 255, 0] * 4
        with ThreadPoolExecutor(max_workers=3) as workers:
            actual = tuple(workers.map(indexed.changes.__getitem__, indices))
        self.assertEqual(actual, tuple(original.changes[i] for i in indices))
        for i in indices:
            self.assertEqual(indexed.changes.view(i), flat.changes.view(i))
        with memory_budget(1), self.assertRaises(MemoryLimit):
            indexed.changes[-1]
        self.assertEqual(indexed.changes[-1], original.changes[-1])

    def test_incremental_snapshot_archive(self):
        from costmodel.simulation.memory import MemoryRequest

        pool = MemoryPool(256)
        for _ in range(17):
            pool.reserve(MemoryRequest(1))
        trace = TraceRecorder("test", 0, "synthetic")
        for i in range(257):
            if i % 2:
                pool.release(allocation)
            else:
                allocation, = pool.reserve(MemoryRequest(1)).allocations
            trace.record(i, "memory", snapshot=pool.snapshot(i))
        record = trace.seal(i, {}, {})
        journal = native_pages(record)
        self.assertLess(journal.changes.metrics["written_pages"], 4 * len(record.changes))
        self.assertEqual(journal.fingerprint, record.fingerprint)
        self.assertEqual(dumps(journal), dumps(record))
        self.assertEqual(journal.changes[::-31], record.changes[::-31])
        self.assertEqual(journal.changes[255:257], record.changes[255:257])
        def blocks():
            return journal.changes[0].detail["snapshot"].blocks

        first = next(iter(blocks()))
        with memory_budget(1), self.assertRaises(MemoryLimit):
            next(iter(blocks()))
        self.assertEqual(next(iter(blocks())), first)
        self.assertEqual(tuple(e for e in journal.changes if e.kind == "memory"), journal.select("memory"))

        raw = f5()
        model = CostModel().prepare(raw["task"], raw["hardware"], raw["catalogs"])
        session = SearchSession(model, {"training": {}}, {"candidates": 1}, history_cache=0)
        job = session.next_work()
        candidate = replace(session.evaluate(job), records=(journal,))
        with patch.object(Changes, "__getitem__", side_effect=AssertionError("expanded public journal")), \
                patch.object(native, "archive_result", wraps=native.archive_result) as archive:
            entry = session.archive.stage(job.key, job.plan, candidate)
            archive.assert_called_once()
            restored = entry.evaluate(job.plan.schedule)
        self.assertEqual(restored.records[0].fingerprint, record.fingerprint)
        self.assertEqual(restored.fingerprint, candidate.fingerprint)
        root, *pages = restored.records[0].changes.blocks()
        with self.assertRaises(ValueError):
            restore((root, *reversed(pages)))
