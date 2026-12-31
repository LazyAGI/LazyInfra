"""Run a complete prediction command with a separate deadline owner."""

from __future__ import annotations

import argparse
import fcntl
import mmap
import os
import signal
import struct
import subprocess
import time
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

from . import native as n

_RUNNING, _COMPLETE, _FAILED, _TIMEOUT = range(4)
_BUG_NS, _TIMEOUT_NS = 300_000_000_000, 600_000_000_000
_NESTED = ContextVar("inside_prediction", default=False)


def _state(directory, create=False):
    with (directory / "state").open("xb+" if create else "rb+") as stream:
        if create:
            stream.truncate(mmap.PAGESIZE)
        return n._Run(mmap.mmap(stream.fileno(), mmap.PAGESIZE))


def runs(output):
    """Return version metadata in descending launch order, including failed attempts."""
    for path in sorted(Path(output).glob("run-*/state"), reverse=True):
        if path.stat().st_size < mmap.PAGESIZE:
            continue
        start, group, requested, confirmed, bug, status, elapsed = _state(
            path.parent
        ).snapshot()
        yield {
            "directory": path.parent,
            "start_ns": start,
            "process_group": group,
            "requested": requested,
            "confirmed": confirmed,
            "bug": bool(bug),
            "status": ("running", "complete", "failed", "timeout")[status],
            "elapsed_ns": elapsed,
        }


def latest(output):
    """Only a successful terminal word makes the version's reports visible."""
    for run in runs(output):
        if run["status"] == "complete":
            return run["directory"]
    return None


def _alive(group):
    if group <= 1:
        return False
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def _watch(child, state, start):
    while True:
        code = child.poll()
        drained = code is not None and not _alive(child.pid)
        status = state.decide(code is not None, code == 0, drained)
        if status != _RUNNING:
            return status
        elapsed = n._clock_ns() - start
        next_due = _BUG_NS + 1 if elapsed <= _BUG_NS else _TIMEOUT_NS + 1
        delay = min(5_000_000, next_due - elapsed)
        if delay > 0:
            time.sleep(delay / 1_000_000_000)


def _reap(child):
    child.wait(timeout=2)
    for _ in range(100):
        if not _alive(child.pid):
            return
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        time.sleep(0.01)
    raise RuntimeError(f"prediction process group {child.pid} did not drain")


def supervise(command: list[str], output: Path) -> int:
    """Time the interpreter launch through the last readback, rename and child exit."""
    start = n._clock_ns()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Check and launch under one lock. A second launcher must see the first
    # version even if it arrives before the working process has a group id.
    descriptor = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"prediction already running for {output}") from error
        return _launch(command, output, start)
    finally:
        os.close(descriptor)


def _launch(command, output, start):
    for run in runs(output):
        if run["status"] == "running" and _alive(run["process_group"]):
            raise RuntimeError(
                f"prediction already running for {output} since {run['start_ns']}"
            )
    directory = output / f"run-{time.time_ns():020d}-{uuid4().hex}"
    directory.mkdir(parents=True)
    state = _state(directory, create=True)
    state.begin(start)
    progress = directory / "progress.tsv"
    progress.touch()
    quota = directory / "quota"
    quota.write_bytes(struct.pack("=QQ", n._host_usage()[0], 0))
    env = dict(
        os.environ,
        COSTMODEL_RUN=str(directory),
        COSTMODEL_PROGRESS=str(progress),
        COSTMODEL_HOST_QUOTA=str(quota),
    )
    child = None
    try:
        with (
            (directory / "stdout").open("xb") as out,
            (directory / "stderr").open("xb") as err,
        ):
            child = subprocess.Popen(
                command, stdout=out, stderr=err, env=env, start_new_session=True
            )
            state.attach(child.pid)
            status = _watch(child, state, start)
    except BaseException:
        state.fail()
        state.decide(False, False, child is None)
        if child is not None:
            if child.poll() is None:
                child.kill()
            _reap(child)
        raise
    if status == _COMPLETE:
        return 0
    _reap(child)
    return 124 if status == _TIMEOUT else 1


def write_prediction(report, output):
    """Store exact fractions and validate every record before the final rename."""
    target = Path(output)
    temporary = target.with_name(target.name + "." + uuid4().hex + ".partial")
    try:
        n._write_prediction(report, str(temporary))
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def execute(call):
    """The command owns computation, output I/O and per-segment progress."""
    path = os.getenv("COSTMODEL_RUN")
    if not path or _NESTED.get():
        return call()
    directory = Path(path)
    state = _state(directory)
    index = state.submit()
    token = _NESTED.set(True)
    try:
        start = n._clock_ns()
        n._progress("request", "start", index, False, 0, 0)
        report = call()
        n._progress("output", "start", index, report.cache, 0, 0)
        target = directory / f"prediction-{index:06d}.jsonl"
        write_prediction(report, target)
        elapsed = n._clock_ns() - start
        n._progress(
            "output",
            "done",
            index,
            report.cache,
            sum(report.cache_hits.values()),
            sum(report.cache_misses.values()),
        )
        n._progress("elapsed_ns", "done", elapsed, report.cache, 0, 0)
        state.confirm()
        return report
    except BaseException:
        state.fail()
        raise
    finally:
        _NESTED.reset(token)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    raise SystemExit(supervise(args.command, args.output))
