"""Memory limits follow the original representation through planning and replay."""
import gc
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch
from weakref import ref

from costmodel.planning.columns import (COLUMN_BYTES, COMPACT_BYTES, MemoryLimit, admit,
                                        holding, memory_budget, native, promise)
from costmodel.planning.ir import DependencyBuilder
from costmodel.simulation import native_run
from costmodel.simulation.run_record import ReplaySequence
from costmodel.simulation.simulator import RunBudget, Simulator
from tests.test_traffic import bind_probe, emit
from tests.native import probes


class GraphBudgetTests(TestCase):
    def test_large_dictionary_budget_and_borrow(self):
        from tests.test_columns import example

        payload = b"abc" * (1 << 20)
        roots = {"item": (payload, payload)}
        limit = native._host_usage()["rss"] + (1 << 20)
        failure = native.PlanDraft(limit=limit, reserve=0).seal(roots, (None,))
        self.assertEqual((failure.reason, failure.actual), ("host_memory", limit))
        self.assertGreaterEqual(failure.required, limit)

        details = native.PlanDraft().seal(roots, (None,))
        base = native.seal_base(example(1), details=details)
        self.assertEqual(probes.root(base, "item"), roots["item"])
        view = memoryview(base.column("value_bytes"))
        layout = base.layout()["value_bytes"]
        self.assertGreaterEqual(layout["capacity"], len(view))
        self.assertEqual(layout["bytes"], len(view))
        del base, details
        with ThreadPoolExecutor(1) as pool:
            self.assertEqual(pool.submit(bytes, view).result().count(payload), 1)
        view.release()

    def test_native_prediction_releases_temporary_state(self):
        from costmodel.prediction import predict
        from tests.test_traffic import f5

        raw = f5()
        raw["budget"] = dict(candidates=1)
        enabled = gc.isenabled()
        gc.disable()
        try:
            prediction = predict(raw, allow_static=True)
            self.assertEqual(prediction.status, "ESTIMATED")
            base = ref(prediction.plan.base)
            graph = ref(prediction.prepared.graph)
            boundary = ref(prediction.evaluation.records[0].boundaries[0])
            del prediction
            self.assertIsNone(base())
            self.assertIsNone(graph())
            self.assertIsNone(boundary())
        finally:
            if enabled:
                gc.enable()

    def test_defaults_and_lower_limits(self):
        self.assertEqual(COMPACT_BYTES, RunBudget().rss_bytes)
        self.assertEqual(COMPACT_BYTES, 8 * 2**30)
        self.assertEqual(COLUMN_BYTES, 1_024_000_000)
        self.assertEqual(native.admit("probe", COLUMN_BYTES).actual, COLUMN_BYTES)
        for ordinary, limit in ((True, COMPACT_BYTES), (False, COLUMN_BYTES)):
            with self.assertRaises(MemoryLimit) as caught:
                admit("probe", limit, ordinary=ordinary)
            self.assertEqual(caught.exception.failure.actual, limit)
            with memory_budget(1), self.assertRaises(MemoryLimit) as caught:
                admit("probe", ordinary=ordinary)
            self.assertEqual(caught.exception.failure.actual, 1)
        self.assertGreater(admit("probe", COLUMN_BYTES, ordinary=True), COLUMN_BYTES)
        with self.assertRaises(MemoryLimit):
            admit("probe", COLUMN_BYTES)

    def test_only_retry_a_default_budget_rss_refusal(self):
        from costmodel.common.contracts import Failure

        failure = Failure("INCOMPLETE", "host_memory", "probe", actual=COLUMN_BYTES, required=COLUMN_BYTES)
        usage = dict(rss=COLUMN_BYTES, promises=0)
        with patch.object(native, "_host_usage", return_value=usage), \
                patch.object(native, "_collect_garbage") as collect, \
                patch.object(native, "admit", return_value=failure) as attempt:
            with memory_budget(COLUMN_BYTES), self.assertRaises(MemoryLimit):
                promise("probe", 1)
            with self.assertRaises(MemoryLimit):
                admit("probe", COLUMN_BYTES)
            usage["promises"] = 1
            with self.assertRaises(MemoryLimit):
                admit("probe", 1)
            collect.assert_not_called()
            self.assertEqual(attempt.call_count, 3)

            usage["promises"] = 0
            attempt.reset_mock()
            attempt.side_effect = [failure, 1]
            with patch.object(gc, "isenabled", return_value=True):
                self.assertEqual(admit("probe", 1), 1)
            collect.assert_called_once_with()
            self.assertEqual(attempt.call_count, 2)
            self.assertEqual(attempt.call_args_list[0], attempt.call_args_list[1])

    def test_expansion_before_first_template(self):
        builder = DependencyBuilder()
        with memory_budget(1), self.assertRaises(MemoryLimit):
            emit(builder, "first", 0, 1)
        self.assertFalse(builder.templates)
        emit(builder, "first", 0, 1)
        plan = bind_probe(builder)
        base = replace(plan.base)
        with memory_budget(1), self.assertRaises(MemoryLimit):
            _ = base.fingerprint
        self.assertEqual(base.fingerprint, plan.base.fingerprint)

    def test_native_and_detached_pages(self):
        builder = DependencyBuilder()
        emit(builder, "first", 0, 1)
        with patch.object(native, "seal_base", wraps=native.seal_base) as seal, \
                patch.object(native, "bind_view", wraps=native.bind_view) as bind:
            plan = bind_probe(builder)
        self.assertEqual(seal.call_args.kwargs["limit"], COMPACT_BYTES)
        self.assertEqual(bind.call_args.kwargs["limit"], COMPACT_BYTES)
        sim = Simulator(compact=True)
        sequence = ReplaySequence()
        job = native_run.prepare(sim, plan, sequence, None, None)
        self.assertEqual(job["options"]["budget"]["limit"], COMPACT_BYTES)
        weak = ref(job["documents"]["sequence"])
        del job, sequence
        self.assertIsNone(weak())
        with memory_budget(COLUMN_BYTES, pending=1234, reserve=5678):
            job = native_run.prepare(sim, plan, ReplaySequence(), None, None)
            self.assertEqual(job["options"]["budget"], dict(limit=COLUMN_BYTES, pending=1234, reserve=5678))
        record = sim.run(plan)
        self.assertEqual(record.status, "COMPLETE")
        first = record.changes[0]
        with memory_budget(1):
            with self.assertRaises(MemoryLimit):
                record.changes[0]
            self.assertEqual(sim.run(plan).failure.reason, "host_memory")
        self.assertEqual(record.changes[0], first)
        self.assertEqual(sim.run(plan).fingerprint, record.fingerprint)

    def test_one_atomic_reservation_and_release(self):
        start, finish = Barrier(2), Barrier(2)
        growth = 32 << 20
        limit = native._host_usage()["rss"] + growth + (16 << 20)

        def worker():
            with memory_budget(limit, pending=4096):
                start.wait(timeout=10)
                try:
                    token = promise("test.dispatch", growth)
                except MemoryLimit as exc:
                    finish.wait(timeout=10)
                    return exc.failure
                try:
                    finish.wait(timeout=10)
                    return None
                finally:
                    token.close()

        before = native._host_usage()["promises"]
        with ThreadPoolExecutor(2) as pool:
            attempts = [pool.submit(worker) for _ in range(2)]
            results = [attempt.result() for attempt in attempts]
        failure, = [item for item in results if item is not None]
        self.assertEqual((failure.status, failure.reason, failure.actual), ("INCOMPLETE", "host_memory", limit))
        self.assertGreaterEqual(failure.required, limit)
        self.assertEqual(native._host_usage()["promises"], before)
        with self.assertRaisesRegex(RuntimeError, "aborted"):
            with holding("test.dispatch", growth):
                raise RuntimeError("aborted")
        self.assertEqual(native._host_usage()["promises"], before)

    def test_reservation_ownership_and_limit(self):
        limit = native._host_usage()["rss"] + (64 << 20)
        with memory_budget(limit):
            token = promise("reserve", 1024)
        self.addCleanup(token.close)
        with token, ThreadPoolExecutor(1) as pool:
            with self.assertRaises(RuntimeError):
                pool.submit(token.__exit__, None, None, None).result()
            with self.assertRaises(RuntimeError):
                pool.submit(token.shrink, 0).result()
            pool.submit(token.close).result()
            self.assertEqual(native.admit("grow", 128 << 20, limit=2**64-1).actual, limit)
        with self.assertRaises(RuntimeError):
            token.__enter__()

    def test_cached_and_pinned_windows(self):
        from tests.test_native_records import sample

        initial = native._host_usage()["windows"]
        run = sample(800)
        handle = run.changes.handle
        view = memoryview(handle.column(1, "time_ns"))
        saved = bytes(view)
        handle.block(2)
        self.assertEqual(native._host_usage()["windows"], initial + 3)
        with memory_budget(1), self.assertRaises(MemoryLimit):
            run.changes[256]
        self.assertEqual(native._host_usage()["windows"], initial + 2)
        with memory_budget(1), self.assertRaises(MemoryError):
            handle.column(3, "time_ns")
        self.assertEqual(run.changes[256].time_ns, 256)
        del run, handle
        self.assertEqual(native._host_usage()["windows"], initial + 1)
        with ThreadPoolExecutor(1) as pool:
            self.assertEqual(pool.submit(bytes, view).result(), saved)
        view.release()
        self.assertEqual(native._host_usage()["windows"], initial)
