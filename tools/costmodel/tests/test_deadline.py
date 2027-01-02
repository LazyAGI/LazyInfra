"""Process ownership at the direct-call and supervisor recovery boundaries."""

import cProfile
import ctypes
import os
import signal
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from costmodel import api
from costmodel import native as n
from costmodel import supervision as s
from tests.test_predict import request
from tests.test_supervision import PREDICT, command


def wait_for(check):
    until = time.monotonic() + 5
    while not check():
        if time.monotonic() >= until:
            raise AssertionError("process transition did not complete")
        time.sleep(0.01)


class Recovery(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name).resolve()

    def test_recover_registered_session_after_both_owners_exit(self):
        self.assertEqual(s.supervise(command(PREDICT), self.output), 0)
        prior = s.latest(self.output)
        child = command("import time; time.sleep(10)")
        parent = command(
            PREDICT
            + f"import subprocess; subprocess.Popen({child!r}, start_new_session=True)"
        )
        launch = command(
            "from costmodel.supervision import supervise\n"
            f"supervise({parent!r}, {str(self.output)!r})"
        )
        with subprocess.Popen(launch, start_new_session=True) as owner:
            wait_for(lambda: next(s.runs(self.output))["status"] == "running")
            run = next(s.runs(self.output))
            path = run["directory"]
            log = path / "processes.tsv"

            def registered():
                if not log.exists():
                    return False
                rows = log.read_text().splitlines()
                return sum(r.endswith("\tstart") for r in rows) == 2 and any(
                    r.endswith("\t0") for r in rows
                )

            wait_for(registered)
            group = next(s.runs(self.output))["process_group"]
            [worker] = [
                (int(pid), int(born))
                for _, pid, born, event in (
                    row.split("\t") for row in log.read_text().splitlines()
                )
                if event == "start" and n._birth(int(pid)) == int(born)
            ]
            pid, born = worker
            self.assertNotEqual(os.getpgid(pid), group)
            try:
                # Stop the timer before its launcher, so neither can perform
                # normal cleanup. Only signal the isolated test processes.
                owner.send_signal(signal.SIGSTOP)
                try:
                    self.assertTrue(s._state(path, readonly=True).managed())
                    os.kill(group, signal.SIGKILL)
                finally:
                    owner.kill()
                    owner.wait(3)
                wait_for(lambda: not s._alive(group))
                self.assertEqual(n._birth(pid), born)
                self.assertEqual(s.supervise(command(PREDICT), self.output), 0)
                latest, failed, first = s.runs(self.output)
                self.assertEqual(first["directory"], prior)
                self.assertEqual(failed["status"], "failed")
                self.assertEqual(failed["start_ns"], run["start_ns"])
                self.assertGreaterEqual(failed["reaped_ns"], run["start_ns"])
                self.assertNotEqual(n._birth(pid), born)
                self.assertEqual(s.latest(self.output), latest["directory"])
            finally:
                if n._birth(pid) == born:
                    os.kill(pid, signal.SIGKILL)

    def test_recovery_retains_unfinished_work_and_rejects_reused_pid(self):
        directory = s._reserve(self.output)
        state = s._state(directory, create=True)
        state.begin(n._clock_ns())
        sleeper = command("import time; time.sleep(10)")
        with (
            subprocess.Popen(sleeper, start_new_session=True) as worker,
            subprocess.Popen(sleeper, start_new_session=True) as other,
            ThreadPoolExecutor(1) as pool,
        ):
            try:
                waiting = pool.submit(worker.wait, 4)
                (directory / "processes.tsv").write_text(
                    f"1\t{worker.pid}\t{n._birth(worker.pid)}\tstart\n"
                    f"2\t{other.pid}\t{n._birth(other.pid) + 1}\tstart\n"
                )
                with (
                    patch.object(s, "_stop_members"),
                    self.assertRaisesRegex(RuntimeError, "did not drain"),
                ):
                    s._recover(next(s.runs(self.output)), elapsed_floor=600_000_000_001)
                self.assertIsNone(next(s.runs(self.output))["reaped_ns"])
                self.assertEqual(s.supervise(command(PREDICT), self.output), 0)
                self.assertEqual(waiting.result(), -signal.SIGKILL)
                retry, old = s.runs(self.output)
                self.assertEqual(retry["status"], "complete")
                self.assertEqual(old["status"], "timeout")
                self.assertIsNotNone(old["reaped_ns"])
                self.assertIsNone(other.poll())
            finally:
                worker.kill()
                other.kill()


def block_prediction(path, real):
    """Run in a disposable interpreter. No process-group signal is expected."""
    root = Path(path)
    sleep = ["/bin/sleep", "12"]

    def launch(name, argv, *, separate=False):
        p = subprocess.Popen(argv, start_new_session=separate)
        (root / name).write_text(f"{p.pid} {n._birth(p.pid)}")
        return p

    # These two processes share the caller's group but belong to other work.
    earlier = launch("earlier", sleep)
    pool = ThreadPoolExecutor(1)
    callback_started = Event()

    def independent():
        callback_started.wait(5)
        return launch("parallel", sleep)

    unrelated = pool.submit(independent)
    s._direct = partial(s._direct, timeout_ns=1_500_000_000)

    def stall():
        callback_started.set()
        other = unrelated.result()
        common = launch("common", sleep)
        if real:
            worker = get_context("spawn").Process(target=time.sleep, args=(12,))
            worker.start()
            (root / "spawn").write_text(f"{worker.pid} {n._birth(worker.pid)}")
            time.sleep(10)
        else:
            code = f"""import subprocess
from pathlib import Path
from costmodel import native as n
child = subprocess.Popen({sleep!r}, start_new_session=True)
Path({str(root / "leaf")!r}).write_text(f'{{child.pid}} {{n._birth(child.pid)}}')
child.wait()
"""
            worker = launch("separate", command(code), separate=True)
            # Hold the GIL across the direct deadline in a native call.
            ctypes.PyDLL(None).sleep(10)
        raise AssertionError((earlier.pid, other.pid, common.pid, worker.pid))

    if real:
        from tests.modules.scenarios import devices
        from tests.test_architecture import CONFIG, PROGRAM

        class Planner(n.ParallelPlanner):
            def search(self, graphs, workload, hardware, space):
                stall()

        api._predict_real(
            PROGRAM,
            CONFIG,
            hardware=devices(),
            candidates=[],
            strategies=[],
            backends={
                "planner": Planner(),
                "make_evaluator": lambda w, h: n.PlanEvaluator(),
            },
        )
    else:

        class Strategy(n.ScheduleStrategy):
            def schedule(self, graph):
                stall()

        api.CostModel.mock().predict(request(strategies=[Strategy()]))


class Direct(unittest.TestCase):
    def test_deadline_follows_only_the_active_callback_workers(self):
        for real in (False, True):
            with self.subTest(real=real):
                self.check_workers(real)

    def check_workers(self, real):
        with TemporaryDirectory() as directory:
            code = "from tests.test_deadline import block_prediction\n"
            code += f"block_prediction({directory!r}, {real!r})"
            result = subprocess.run(
                command(code), check=False, start_new_session=True, timeout=8
            )
            jobs = {
                row.name: tuple(map(int, row.read_text().split()))
                for row in Path(directory).iterdir()
            }

            def alive(name):
                pid, born = jobs[name]
                return born and n._birth(pid) == born

            try:
                self.assertEqual(result.returncode, -signal.SIGKILL)
                workers = (
                    {"common", "spawn"} if real else {"common", "separate", "leaf"}
                )
                self.assertEqual(jobs.keys(), workers | {"earlier", "parallel"})
                self.assertTrue(all(stamp for _, stamp in jobs.values()))
                wait_for(lambda: not any(alive(name) for name in workers))
                self.assertTrue(alive("earlier"))
                self.assertTrue(alive("parallel"))
            finally:
                s._stop_members(dict(jobs.values()))

    def test_observation_preserves_existing_profilers_and_launch_failures(self):
        # Isolate both the profiler and the simulated pre-3.12 fallback.
        code = "from tests.test_deadline import Direct\nDirect().check_profilers()"
        subprocess.run(command(code), start_new_session=True, check=True, timeout=12)

    def check_profilers(self):
        from costmodel import _launches

        def nested():
            self.assertIs(sys.getprofile(), installed)
            subprocess.run(["/usr/bin/true"], check=True)
            self.assertEqual(len(api.CostModel.mock().predict(request()).outcomes), 4)

        class Strategy(n.ScheduleStrategy):
            def schedule(self, graph):
                nested()
                raise n.StrategyRejected("nested")

        def predict():
            report = api.CostModel.mock().predict(request(strategies=[Strategy()]))
            self.assertEqual([row.reason for row in report.outcomes], ["nested"] * 2)
            self.assertIs(sys.getprofile(), installed)

        events = []

        def listen(frame, event, arg):
            if frame.f_code is nested.__code__ and event == "call":
                events.append(event)

        def broken(frame, event, arg):
            if frame.f_code is nested.__code__ and event == "call":
                raise ValueError("profile failure")

        for monitor in (_launches._monitor, None):
            with patch.object(_launches, "_monitor", monitor):
                sys.setprofile(listen)
                try:
                    events.clear()
                    installed = sys.getprofile()
                    predict()
                    self.assertEqual(events, ["call"] * 2)
                    with self.assertRaises(subprocess.CalledProcessError):
                        s._direct(
                            lambda: subprocess.run(
                                command("raise SystemExit(127)"), check=True
                            )
                        )
                    self.assertIs(sys.getprofile(), installed)
                finally:
                    sys.setprofile(None)

                profiler = cProfile.Profile()
                profiler.enable()
                try:
                    installed = sys.getprofile()
                    predict()
                finally:
                    profiler.disable()
                stats = [
                    r for r in profiler.getstats() if r.code is subprocess.run.__code__
                ]
                self.assertEqual(sum(r.callcount for r in stats), 2)

                sys.setprofile(broken)
                try:
                    installed = sys.getprofile()
                    with self.assertRaisesRegex(ValueError, "profile failure"):
                        predict()
                finally:
                    sys.setprofile(None)
                installed = sys.getprofile()
                predict()
                self.assertFalse(_launches._observers)
                self.assertIsNone(_launches._tool)
