"""Complete supervision transactions, including lost owners and output tails."""

import errno
import fcntl
import json
import os
import select
import signal
import socket
import struct
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from costmodel import CostModel, extraction, load_request
from costmodel import native as n
from costmodel import supervision as s
from tests.modules.backends.test_extraction import PROJECTION
from tests.test_predict import CONFIG, FLOW, request

PREDICT = (
    "from tests.test_predict import CostModel, request\n"
    "CostModel.mock().predict(request(batch_size=3))\n"
)


def command(code):
    return [sys.executable, "-B", "-c", code]


class Publication(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name).resolve()

    def first_version(self):
        self.assertEqual(s.supervise(command(PREDICT), self.output), 0)
        return s.latest(self.output)

    @contextmanager
    def launch(self, parent):
        start = n._clock_ns()
        control, peer = socket.socketpair(type=socket.SOCK_DGRAM)
        with control, peer:
            owner = s._Owner(control, start, parent, self.output)
            owner.start(peer)
            peer.close()
            try:
                yield owner, start
            finally:
                owner.state.decide(True, False, False)
                owner.reap()
                if owner.lock is not None:
                    os.close(owner.lock)

    def test_worker_exit_is_required_even_when_parent_returns_zero(self):
        accepted = self.first_version()
        for launch in ("run", "Popen"):
            for status in (0, 7):
                child = command(PREDICT + f"raise SystemExit({status})")
                parent = command(f"import subprocess; subprocess.{launch}({child!r})")
                self.assertEqual(s.supervise(parent, self.output), int(status != 0))
                run = next(s.runs(self.output))
                self.assertEqual((run["requested"], run["confirmed"]), (1, 1))
                self.assertGreaterEqual(run["reaped_ns"], run["start_ns"])
                self.assertEqual(run["status"], "failed" if status else "complete")
                if not status:
                    accepted = run["directory"]
                self.assertEqual(s.latest(self.output), accepted)

    def test_other_session_must_drain(self):
        marker = self.output / "finished"
        child = command(
            f"import time; time.sleep(.2); open({str(marker)!r}, 'w').close()"
        )
        parent = command(
            PREDICT
            + f"import subprocess; subprocess.Popen({child!r}, start_new_session=True)"
        )
        self.assertEqual(s.supervise(parent, self.output), 0)
        self.assertTrue(marker.exists())
        version = s.latest(self.output)
        records = [
            json.loads(line)
            for line in (version / "config-000000.jsonl").read_text().splitlines()
        ]
        self.assertEqual(records[0][0:3], ["request", 3, True])
        self.assertEqual(
            [row[1] for row in records if row[0] == "strategy"], ["mock-a", "mock-b"]
        )
        self.assertEqual(
            [row[1] for row in records if row[0] == "candidate"], ["tp2", "tp2-sp"]
        )
        receipts = (version / "processes.tsv").read_text().splitlines()
        self.assertEqual(sum(row.endswith("\t0") for row in receipts), 2)

    def test_timeout_collects_registered_session_and_keeps_prior_output(self):
        prior = self.first_version()
        marker = self.output / "renaming"
        child = command(f"""from pathlib import Path
from unittest.mock import patch
import time
from tests.test_predict import CostModel, request
def stall(source, target):
    Path({str(marker)!r}).touch()
    time.sleep(12)
with patch.object(Path, 'replace', stall):
    CostModel.mock().predict(request(batch_size=3))
""")
        parent = command(
            PREDICT
            + f"import subprocess; subprocess.Popen({child!r}, start_new_session=True)"
        )
        with self.launch(parent) as (owner, start):
            while n._clock_ns() - start < 5_000_000_000:
                owner.receive()
                if len(owner.members) >= 2 and marker.exists():
                    break
                time.sleep(0.002)
            self.assertTrue(marker.exists())
            self.assertEqual(len(owner.members), 2)
            self.assertEqual(owner.state.snapshot()[2:4], (2, 1))
            self.assertEqual(
                owner.state.decide(False, False, False, 599_900_000_000),
                s._RUNNING,
            )
            self.assertEqual(s.latest(self.output), prior)
            self.assertEqual(
                s._watch(
                    owner,
                    owner.state,
                    start,
                    owner=owner,
                    elapsed_floor=600_000_000_001,
                ),
                s._TIMEOUT,
            )
        for pid, born in owner.members.items():
            self.assertNotEqual(n._birth(pid), born)
        self.assertEqual(s.latest(self.output), prior)
        run = next(s.runs(self.output))
        self.assertEqual(run["status"], "timeout")
        self.assertGreaterEqual(run["reaped_ns"], run["start_ns"])
        self.assertFalse((run["directory"] / "prediction-000001.jsonl").exists())

    def test_quota_setup_failure_is_terminal_and_retryable(self):
        private = self.output / f"costmodel-{os.getuid()}"
        private.mkdir()
        private.chmod(0o755)
        with patch.dict(os.environ, TMPDIR=str(self.output)):
            os.environ.pop("COSTMODEL_HOST_QUOTA", None)
            with self.assertRaisesRegex(RuntimeError, "host quota directory"):
                s.supervise(command(PREDICT), self.output)
            run = next(s.runs(self.output))
            self.assertEqual((run["status"], run["requested"]), ("failed", 0))
            private.chmod(0o700)
            self.first_version()

    @unittest.skipUnless(hasattr(n, "_reap_host_quota"), "requires shared host budget")
    def test_shared_quota_live_across_output_directories(self):
        ready = self.output / "ready"
        release = self.output / "release"
        first = self.output / "one"
        second = self.output / "two"
        hold = "from costmodel import native as n\nheld = n._hold(10 << 20)\n"
        worker = command(
            hold
            + PREDICT
            + f"""
from pathlib import Path
import time
Path({str(ready)!r}).touch()
until=time.monotonic()+10
while time.monotonic()<until and not Path({str(release)!r}).exists():
    time.sleep(.01)
"""
        )
        env = {"TMPDIR": str(self.output), "COSTMODEL_HOST_BYTES": str(16 << 20)}
        with patch.dict(os.environ, env), ThreadPoolExecutor(1) as pool:
            os.environ.pop("COSTMODEL_HOST_QUOTA", None)
            future = pool.submit(s.supervise, worker, first)
            try:
                until = time.monotonic() + 5
                while not ready.exists() and time.monotonic() < until:
                    time.sleep(0.01)
                self.assertTrue(ready.exists())
                with self.assertRaisesRegex(RuntimeError, "already running"):
                    s.supervise(command(PREDICT), first)
                self.assertEqual(s.supervise(command(hold + PREDICT), second), 1)
                failed = next(s.runs(second))["directory"]
                self.assertIn("shared_used", (failed / "stderr").read_text())
            finally:
                release.touch()
            self.assertEqual(future.result(), 0)
            quota = self.output / f"costmodel-{os.getuid()}" / "quota"
            self.assertEqual(struct.unpack("=QQ", quota.read_bytes()), (16 << 20, 0))
            self.assertEqual(s.supervise(command(hold + PREDICT), second), 0)
            self.assertEqual(struct.unpack("=QQ", quota.read_bytes()), (16 << 20, 0))

    def test_read_only_history_and_order_on_wall_clock_rollback(self):
        first = self.first_version()
        path = first / "state"
        # Simulate a legacy archive with a 4 KiB page and no birth stamp.
        with path.open("r+b") as stream:
            stream.seek(7 * 8)
            stream.write(bytes(16))
            stream.truncate(4096)
        path.chmod(0o444)
        self.assertEqual(s.latest(self.output), first)
        self.assertIsNone(next(s.runs(self.output))["reaped_ns"])
        with self.assertRaisesRegex(ValueError, "read-only"):
            s._state(first, readonly=True).fail()
        with patch.object(time, "time_ns", return_value=0):
            second = s._reserve(self.output)
        self.assertGreater(second.name, first.name)
        state = s._state(second, create=True)
        state.begin(n._clock_ns())
        state.submit()
        state.confirm()
        self.assertEqual(state.decide(True, True, True), s._COMPLETE)
        self.assertEqual(s.latest(self.output), second)
        self.assertEqual(s.supervise(command(PREDICT), self.output), 0)
        self.assertNotIn(s.latest(self.output), (first, second))

    def test_startup_failure_and_progress_error_leave_previous_version(self):
        quota = self.output / f"costmodel-{os.getuid()}" / "quota"

        def check_failure(requested):
            run = next(s.runs(self.output))
            self.assertEqual(run["status"], "failed")
            self.assertEqual((run["requested"], run["confirmed"]), (requested, 0))
            self.assertGreaterEqual(run["reaped_ns"], run["start_ns"])
            self.assertFalse(s._alive(run["process_group"]))
            self.assertEqual(s.latest(self.output), prior)
            self.assertEqual(struct.unpack("=QQ", quota.read_bytes())[1], 0)
            lock = os.open(self.output, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(lock)
            return run["directory"]

        with patch.dict(os.environ, TMPDIR=str(self.output)):
            os.environ.pop("COSTMODEL_HOST_QUOTA", None)
            prior = self.first_version()
            # Search a private PATH to force an actual launcher exception.
            with patch.dict(os.environ, PATH=str(self.output)):
                with self.assertRaises(FileNotFoundError) as expected:
                    subprocess.run(["missing"], check=True, timeout=5)
                with self.assertRaises(RuntimeError) as caught:
                    s.supervise(["missing"], self.output)
                self.assertEqual(str(caught.exception), str(expected.exception))
            check_failure(0)

            # For an absolute path, POSIX spawn may report exec failure in the child.
            missing = [str(self.output / "missing")]
            try:
                probe = subprocess.Popen(
                    missing, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
            except FileNotFoundError as error:
                self.assertEqual(error.errno, errno.ENOENT)
                with self.assertRaises(RuntimeError) as caught:
                    s.supervise(missing, self.output)
                self.assertEqual(str(caught.exception), str(error))
            else:
                probe.communicate(timeout=5)
                self.assertEqual(probe.returncode, 127)
                self.assertEqual(s.supervise(missing, self.output), 1)
            check_failure(0)

            exits = command("print('started')\nraise SystemExit(127)")
            self.assertEqual(s.supervise(exits, self.output), 1)
            self.assertEqual((check_failure(0) / "stdout").read_text(), "started\n")
            code = "import os; os.environ['COSTMODEL_PROGRESS'] = '/'\n" + PREDICT
            self.assertEqual(s.supervise(command(code), self.output), 1)
            check_failure(1)
            latest = self.first_version()
            history = list(s.runs(self.output))
            self.assertEqual(len(history), 6)
            self.assertNotEqual(latest, prior)
            self.assertEqual(history[0]["directory"], latest)
            self.assertEqual(history[0]["confirmed"], 1)
            self.assertEqual(struct.unpack("=QQ", quota.read_bytes())[1], 0)
        with patch.dict(os.environ, COSTMODEL_PROGRESS="/"):
            self.assertRaisesRegex(
                RuntimeError,
                "progress write failed",
                n._progress,
                "probe",
                "start",
                0,
                False,
                0,
                0,
            )
        n._progress("probe", "done", 0, False, 0, 0)

    def test_blocked_startup_precedes_state_handoff(self):
        prior = self.first_version()
        index = self.output / ".current"
        index.unlink()
        os.mkfifo(index)
        with self.launch(command(PREDICT)) as (owner, start):
            writer = None
            try:
                while n._clock_ns() - start < 5_000_000_000:
                    try:
                        writer = os.open(index, os.O_WRONLY | os.O_NONBLOCK)
                        break
                    except OSError as error:
                        if error.errno != errno.ENXIO:
                            raise
                        time.sleep(0.002)
                self.assertIsNotNone(writer)
                self.assertIsNone(owner.lock)
                self.assertEqual(
                    s._watch(
                        owner,
                        owner.state,
                        start,
                        owner=owner,
                        elapsed_floor=600_000_000_001,
                    ),
                    s._TIMEOUT,
                )
            finally:
                if writer is not None:
                    os.close(writer)
        self.assertEqual(owner.code, -signal.SIGKILL)
        self.assertEqual(s.latest(self.output), prior)
        index.unlink()
        self.assertNotEqual(self.first_version(), prior)

    def test_timeout_during_state_handoff_closes_both_pages(self):
        with self.launch(command(PREDICT)) as (owner, start):
            self.assertTrue(select.select([owner.control], [], [], 5)[0])
            self.assertEqual(
                owner.state.decide(False, False, False, 600_000_000_001), s._TIMEOUT
            )
        run = next(s.runs(self.output))
        self.assertEqual(run["start_ns"], start)
        self.assertEqual((run["status"], run["requested"]), ("timeout", 0))
        self.assertGreaterEqual(run["reaped_ns"], start)
        self.first_version()

    def test_recover_with_original_deadline(self):
        directory = s._reserve(self.output)
        job = s._state(directory, create=True)
        start = n._clock_ns()
        job.begin(start)
        child = subprocess.Popen(
            command("import time; time.sleep(10)"), start_new_session=True
        )
        try:
            job.attach(child.pid)
            with patch.object(os, "killpg", side_effect=PermissionError):
                self.assertTrue(s._alive(child.pid))
            # A concurrent waiter is the original process's parent.
            with ThreadPoolExecutor(1) as pool:
                status = pool.submit(child.wait, 3)
                s._recover(next(s.runs(self.output)), elapsed_floor=600_000_000_001)
                self.assertEqual(status.result(), -signal.SIGKILL)
            run = next(s.runs(self.output))
            self.assertEqual(run["start_ns"], start)
            self.assertGreaterEqual(run["reaped_ns"], start)
            self.assertEqual((run["status"], run["bug"]), ("timeout", True))
        finally:
            child.kill()
            child.wait()

    def test_cumulative_deadline_before_output_confirmation(self):
        prior = self.first_version()
        for before, after in [
            (310_000_000_000, 620_000_000_000),
            (599_900_000_000, 600_000_000_001),
        ]:
            directory = s._reserve(self.output)
            job = s._state(directory, create=True)
            start = n._clock_ns()
            job.begin(start)
            job.submit()
            job.confirm()
            self.assertEqual(job.decide(False, False, False, before), s._RUNNING)
            self.assertTrue(job.snapshot()[4])
            job.submit()
            tail = command("import time; time.sleep(10)")
            child = subprocess.Popen(
                command(f"import subprocess; subprocess.Popen({tail!r})"),
                start_new_session=True,
            )
            job.attach(child.pid)
            try:
                self.assertEqual(child.wait(3), 0)
                self.assertTrue(s._alive(child.pid))
                self.assertEqual(s.latest(self.output), prior)
                self.assertEqual(
                    s._watch(child, job, start, elapsed_floor=after), s._TIMEOUT
                )
                # Check the decision's signal before fallback cleanup can help.
                for _ in range(100):
                    if not s._alive(child.pid):
                        break
                    time.sleep(0.01)
                self.assertFalse(s._alive(child.pid))
            finally:
                s._reap(child)
            with self.assertRaisesRegex(ValueError, "closed"):
                job.confirm()
            self.assertEqual(job.snapshot()[-1], after)
            self.assertEqual(s.latest(self.output), prior)

    def test_direct_deadline_only_targets_its_active_caller(self):
        code = """import time
from costmodel.supervision import _direct
_direct(lambda: time.sleep(8), timeout_ns=150_000_000)
"""
        process = subprocess.run(
            command(code), check=False, start_new_session=True, timeout=5
        )
        self.assertEqual(process.returncode, -signal.SIGKILL)
        code = """import time
from costmodel.supervision import _direct
from tests.test_predict import CostModel, request
_direct(lambda: CostModel.mock()._driver.predict(request()), timeout_ns=500_000_000)
time.sleep(.55)
"""
        subprocess.run(command(code), start_new_session=True, timeout=5, check=True)

    def test_nested_request_returns_without_a_second_publication(self):
        code = """from costmodel import native as n
from tests.test_predict import CostModel, request
class Nested(n.ScheduleStrategy):
    def schedule(self, graph):
        report = CostModel.mock().predict(request())
        assert len(report.outcomes) == 4
        raise n.StrategyRejected('nested')
report = CostModel.mock().predict(request(strategies=[Nested()]))
assert [row.reason for row in report.outcomes] == ['nested', 'nested']
"""
        self.assertEqual(s.supervise(command(code), self.output), 0)
        run = next(s.runs(self.output))
        self.assertEqual((run["requested"], run["confirmed"]), (1, 1))
        self.assertEqual(len(list(run["directory"].glob("prediction-*.jsonl"))), 1)

    def test_cli_preparation_and_failed_input_are_archived(self):
        source = self.output / "mock.flow"
        config = self.output / "mock.json"
        source.write_text(FLOW)
        config.write_text(json.dumps(CONFIG))
        cli = [
            sys.executable,
            "-B",
            "-m",
            "costmodel",
            "predict",
            str(source),
            str(config),
            "--mock",
        ]
        self.assertEqual(s.supervise(cli, self.output), 0)
        prior = s.latest(self.output)
        header = json.loads(
            (prior / "prediction-000000.jsonl").read_text().splitlines()[0]
        )
        summary = json.loads((prior / "stdout").read_text())
        self.assertGreater(header[2]["prepare"], 0)
        self.assertEqual(header[2], summary["stage_ns"])
        self.assertGreaterEqual(header[1], header[2]["prepare"])
        progress = [
            row.split("\t") for row in (prior / "progress.tsv").read_text().splitlines()
        ]
        self.assertEqual(
            [row[4] for row in progress if row[3] == "prepare"], ["start", "done"]
        )
        self.assertEqual(
            [int(row[9]) for row in progress], list(range(1, len(progress) + 1))
        )
        self.assertEqual(progress[-1][3], "elapsed_ns")
        self.assertGreaterEqual(int(progress[-1][5]), header[1])
        config.write_bytes(b'{"broken":')
        self.assertEqual(s.supervise(cli, self.output), 1)
        failed = next(s.runs(self.output))["directory"]
        self.assertEqual(
            (failed / "config-000000.json").read_bytes(), config.read_bytes()
        )
        self.assertEqual(
            (failed / "source-000000.flow").read_bytes(), source.read_bytes()
        )
        self.assertTrue(json.loads((failed / "host-000000.json").read_text())["error"])
        self.assertEqual(s.latest(self.output), prior)

    def test_prebuilt_model_bodies_are_shared_in_the_output(self):
        driver = CostModel.mock()
        model = driver.predict(request()).models[0]
        config = {**CONFIG, "microbatches": [{}] * 8}
        report = driver.predict(load_request(model, config, mock=True, cache=False))
        self.assertEqual(len(report.models), 8)
        self.assertTrue(all(item is model for item in report.models))
        target = self.output / "report"
        s.write_prediction(report, target)
        records = [json.loads(line) for line in target.read_text().splitlines()]
        self.assertEqual(records[0][7], list(range(8)))
        models = [row for row in records if row[0] == "model"]
        self.assertEqual(models[0][3], model.portable())
        self.assertEqual(models[1:], [["model", i, 0, None] for i in range(1, 8)])

    @unittest.skipUnless(
        hasattr(extraction, "_real")
        and all(hasattr(n, key) for key in ("_rank", "_sched", "_search", "_sim")),
        "requires all native prediction backends",
    )
    def test_repeated_real_extraction_and_request_scoped_caches(self):
        source = self.output / "net.py"
        source.write_text(PROJECTION)
        script = f"""from pathlib import Path
from costmodel import api, native as n
from tests.modules.scenarios import devices
for cache in (True, True, False):
    report = api._predict_real(
        Path({str(source)!r}),
        {{"inputs": {{"x": {{"shape":[1,2,4]}}}}, "training":{{"targets":[]}}}},
        structure={{"width":4}}, hardware=devices(), candidates=[n.Mesh(),n.Mesh()],
        strategies=[n._sched(False),n._sched(False)], batch_size=3, cache=cache,
    )
    assert len(report.ranking.feasible) == 4
"""
        self.assertEqual(s.supervise(command(script), self.output), 0)
        version = s.latest(self.output)
        headers = [
            json.loads(path.read_text().splitlines()[0])
            for path in sorted(version.glob("prediction-*.jsonl"))
        ]
        self.assertEqual(len(headers), 3)
        self.assertEqual([row[8] for row in headers], [[3, 1]] * 3)
        self.assertEqual([row[3]["extract"] for row in headers], [0, 1, 0])
        self.assertEqual([row[4]["extract"] for row in headers], [1, 0, 0])
        self.assertEqual([row[9]["partition"] for row in headers], [1, 1, 4])
        self.assertEqual([row[3]["partition"] for row in headers], [3, 3, 0])
        self.assertEqual([row[4]["partition"] for row in headers], [1, 1, 4])
        rows = [
            line.split("\t")
            for line in (version / "progress.tsv").read_text().splitlines()
        ]
        outputs = [row for row in rows if row[3:5] == ["output", "done"]]
        self.assertEqual(len(outputs), 3)
        for header, row in zip(headers, outputs):
            for column, counts in enumerate(header[3:5], 7):
                details = sum(
                    v for k, v in counts.items() if k.startswith(("price.", "pattern."))
                )
                alias = counts.get("partitioned_ir", 0)
                self.assertEqual(alias, counts["partition"])
                expected = sum(counts.values()) - alias - details
                self.assertEqual(int(row[column]), expected)
