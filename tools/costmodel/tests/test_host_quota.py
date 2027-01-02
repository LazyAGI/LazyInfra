import fcntl
import os
import select
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from costmodel import native


class HostQuotaTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.quota = Path(directory.name, "quota")
        self.limit = 4 << 20
        self.quota.write_bytes(struct.pack("=QQ", self.limit, 0))
        self.env = dict(os.environ, COSTMODEL_HOST_QUOTA=str(self.quota))
        self.env.pop("COSTMODEL_HOST_QUOTA_DYNAMIC", None)

    def used(self):
        return struct.unpack("=QQ", self.quota.read_bytes())[1]

    def command(self, body):
        return [
            sys.executable,
            "-B",
            "-c",
            "import os; from costmodel import native as n\n" + body,
        ]

    def run_worker(self, body, env=None):
        result = subprocess.run(
            self.command(body),
            env=self.env if env is None else env,
            timeout=15,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_recover_live_and_pending_after_exit(self):
        self.run_worker("held = n._hold(1 << 20)\nos._exit(0)")
        self.run_worker("n._convert_reserved(4 << 20, lambda: os._exit(0))")
        self.run_worker("held = n._hold(4 << 20)")
        self.assertEqual(self.used(), 0)

    def test_attaching_existing_allocations_once_and_changing_an_idle_limit(self):
        env = self.env.copy()
        path = env.pop("COSTMODEL_HOST_QUOTA")
        body = (
            "held = n._hold(5 << 20)\n"
            "try:\n"
            "    n._enable_host_quota(path)\n"
            "except MemoryError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('live allocations were omitted')\n"
            "n._enable_host_quota(path, True)\n"
            "n._enable_host_quota(path, True)\n"
            "other = n._hold(1 << 20)\n"
            "n._reap_host_quota(path)\n"
            "import struct, pathlib\n"
            "assert struct.unpack('=QQ', pathlib.Path(path).read_bytes()) == (6 << 20, 6 << 20)"
        )
        self.run_worker(
            f"path = {path!r}\n" + body,
            env=dict(env, COSTMODEL_HOST_BYTES=str(6 << 20)),
        )
        self.assertEqual(self.used(), 0)

    def test_reaping_only_dead_owners_and_retrying_in_a_live_process(self):
        body = (
            "held = n._hold(3 << 20)\n"
            "print('ready', flush=True)\n"
            "input()\n"
            "other = n._hold(1 << 20)"
        )
        with subprocess.Popen(
            self.command(body),
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as worker:
            try:
                self.assertTrue(select.select([worker.stdout], [], [], 15)[0])
                self.assertEqual(worker.stdout.readline(), "ready\n")
                self.run_worker(
                    "try:\n"
                    "    n._hold(2 << 20)\n"
                    "except MemoryError as error:\n"
                    "    assert 'shared_used=3145728' in str(error)\n"
                    "else:\n"
                    "    raise AssertionError('granted too much')\n"
                    "held = n._hold(1 << 20)\n"
                    "os._exit(0)"
                )
                worker.communicate("\n", timeout=15)
                self.assertEqual(worker.returncode, 0)
            finally:
                if worker.poll() is None:
                    worker.kill()
        self.assertEqual(self.used(), 0)

    def test_supervisor_reaping_is_idempotent(self):
        with subprocess.Popen(
            self.command("held = n._hold(1024)\nprint('ready', flush=True)\ninput()"),
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as worker:
            try:
                self.assertTrue(select.select([worker.stdout], [], [], 15)[0])
                self.assertEqual(worker.stdout.readline(), "ready\n")
                # A live owner keeps its byte-range lock, but must release the
                # header lock so another process can attach without waiting.
                with self.quota.open("r+b") as header:
                    fcntl.flock(header, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(header, fcntl.LOCK_UN)
                native._reap_host_quota(str(self.quota))
                self.assertEqual(self.used(), 1024)
            finally:
                if worker.poll() is None:
                    worker.kill()
        for _ in range(2):
            native._reap_host_quota(str(self.quota))
            self.assertEqual(self.used(), 0)
