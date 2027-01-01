"""Exercise thread teardown inside the Python extension's allocation boundary."""

import gc
import os
import struct
import subprocess
import sys
import unittest
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory

from costmodel import native

from tests.modules.scenarios import two_rank_step


def observation(row):
    events = [
        (e.at_ns, e.rank, e.phase, e.kind, e.resource, e.allocation, e.amount)
        for e in row.timeline
    ]
    return row.status, row.step_ns, list(row.peak_bytes), row.diagnostic, events


class SimulationThreads(unittest.TestCase):
    def test_blocked_diagnostic_releases_storage(self):
        # A dependency crosses ranks twice. Queueing C before A blocks the stream.
        graph = native.DistributedIR(
            "chain",
            "pp2",
            [native.Rank("gpu0", 128), native.Rank("gpu1", 128)],
            profiles=[native.RankWorkProfile(0, 0, [])],
            phases=[
                native.RankPhase(0, "A", 0, []),
                native.RankPhase(1, "B", 0, [], [0]),
                native.RankPhase(0, "C", 0, [], [1]),
            ],
        )
        rows = [native.Submission(i, 0) for i in (2, 1, 0)]
        blocked = native.ExecutablePlan(graph, "reversed", "fifo", rows)
        backend = native._sim()

        def run():
            (row,) = backend.run_batch([blocked])
            self.assertEqual(row.status, native.Status.BLOCKED)
            self.assertIn(" predecessors", row.diagnostic)
            return row.diagnostic

        expected = run()
        gc.collect()
        before = native._host_usage()[1:3]
        self.assertEqual(run(), expected)
        gc.collect()
        self.assertEqual(native._host_usage()[1:3], before)

    def check_release(self):
        quota = Path(os.environ["COSTMODEL_HOST_QUOTA"])

        def used():
            return struct.unpack("QQ", quota.read_bytes())[1]

        backend = native._sim()
        plan = two_rank_step()
        batch = [plan, two_rank_step(79), plan]
        expected = [observation(backend.run_batch([p])[0]) for p in batch]
        self.assertEqual(expected[0][:3], (native.Status.FEASIBLE, 77, [56, 80]))
        self.assertEqual(expected[1][:3], (native.Status.OUT_OF_MEMORY, None, [56, 64]))
        self.assertEqual(expected[1][3].splitlines()[0], "oom 33/1 1 12 64 16 79")
        self.assertEqual([len(row[-1]) for row in expected], [243, 140, 243])

        def check(rows):
            self.assertEqual(len(rows), len(batch))
            self.assertIsNot(rows[0], rows[2])
            for i, row in enumerate(rows):
                self.assertIs(row.plan, batch[i])
                self.assertEqual(observation(row), expected[i])

        check(backend.run_batch(batch))
        before = used()
        for _ in range(8):
            rows = backend.run_batch(batch)
            self.assertEqual([row.step_ns for row in rows], [77, None, 77])
            check(rows)
            self.assertGreater(used(), before)
            del rows
            gc.collect()
            self.assertEqual(used(), before)

    def test_standalone_budget_covers_conversion_and_retained_results(self):
        class Callback(native.Simulator):
            called = False

            def run_batch(self, plans):
                self.called = True
                return []

        callback = Callback()
        plan = two_rank_step()
        limit, live, pending, _ = native._host_usage()
        held = native._hold(limit - live - pending - 8192)
        try:
            with self.assertRaises(MemoryError):
                native.Simulator.run_batch(callback, [plan] * 2048)
        finally:
            del held
        self.assertFalse(callback.called)
        self.assertEqual(native._host_usage()[1:3], (live, pending))

        empty = native.ExecutablePlan(native.DistributedIR("a", "b"), "empty", "fifo")
        backend = native._sim()
        # Warm the Python instance registry before measuring retained bytes.
        backend.run_batch([empty] * 1024)
        before = native._host_usage()[1:3]
        rows = backend.run_batch([empty] * 1024)
        self.assertEqual(len({id(row) for row in rows}), 1024)
        self.assertGreater(native._host_usage()[1] - before[0], sys.getsizeof(rows))
        last = rows[-1]
        del rows
        self.assertIs(last.plan, empty)
        self.assertGreater(native._host_usage()[1], before[0])
        del last
        self.assertEqual(native._host_usage()[1:3], before)

    def test_retained_callback_tuple_outlives_returned_rows(self):
        plan = two_rank_step()
        row = native.SimulationResult(plan, native.Status.FEASIBLE, 77)

        class Callback(native.Simulator):
            def run_batch(self, plans):
                self.saved = plans
                return [row] * len(plans)

        callback = Callback()
        rows = native.Simulator.run_batch(callback, [plan] * 2048)
        self.assertEqual(len(rows), 2048)
        del rows
        self.assertIsInstance(callback.saved, tuple)
        self.assertTrue(all(item is plan for item in callback.saved))
        size = sys.getsizeof(callback.saved)
        live = native._host_usage()[1]
        del callback.saved
        self.assertGreaterEqual(live - native._host_usage()[1], size)

    def test_callback_preserves_transferred_and_shared_plan_identity(self):
        class Plan(native.ExecutablePlan):
            pass

        class Callback(native.Simulator):
            def run_batch(self, plans):
                self.saved = plans
                return [native.SimulationResult(p, native.Status.FEASIBLE, 1) for p in plans]

        graph = two_rank_step().graph
        callback = Callback()

        def transfer(count):
            plans = (native.ExecutablePlan(graph, str(i), "fifo") for i in range(count))
            rows = native.Simulator.run_batch(callback, plans)
            self.assertIs(type(callback.saved), tuple)
            self.assertEqual(len(rows), count)
            self.assertTrue(all(row.plan is p for row, p in zip(rows, callback.saved)))
            del callback.saved

        transfer(0)
        transfer(16)
        plan = Plan(graph, "repeated", "fifo")
        ref = weakref.ref(plan)
        native.Simulator.run_batch(callback, [native.ExecutablePlan(graph, "other", "fifo"), plan, plan])
        self.assertIs(callback.saved[1], plan)
        self.assertIs(callback.saved[2], plan)
        plan.batch = callback.saved
        del callback.saved, plan
        gc.collect()
        self.assertIsNone(ref())

    def test_completed_batches_release_worker_allocations(self):
        # The native process ledger attaches to its shared quota on first use.
        with TemporaryDirectory() as directory:
            quota = Path(directory, "quota")
            quota.write_bytes(struct.pack("QQ", 64 << 20, 0))
            process = subprocess.run(
                [sys.executable, "-B", "-Werror", "-m", "tests.test_simulation_threads"],
                cwd=Path(__file__).resolve().parents[1],
                env=dict(os.environ, COSTMODEL_HOST_QUOTA=str(quota), COSTMODEL_WORKERS="3"),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(struct.unpack("QQ", quota.read_bytes())[1], 0)


if __name__ == "__main__":
    SimulationThreads().check_release()
