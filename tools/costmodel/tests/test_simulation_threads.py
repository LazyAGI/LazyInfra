"""Exercise thread teardown inside the Python extension's allocation boundary."""

import gc
import os
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from costmodel import native
from tests.modules.scenarios import two_rank_step


class SimulationThreads(unittest.TestCase):
    def check_release(self):
        quota = Path(os.environ["COSTMODEL_HOST_QUOTA"])

        def used():
            return struct.unpack("QQ", quota.read_bytes())[1]

        backend = native._sim()
        plan = two_rank_step()
        batch = [plan, two_rank_step(79), plan]
        before = used()
        for _ in range(8):
            rows = backend.run_batch(batch)
            self.assertEqual([row.step_ns for row in rows], [77, None, 77])
            self.assertGreater(used(), before)
            del rows
            gc.collect()
            self.assertEqual(used(), before)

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
