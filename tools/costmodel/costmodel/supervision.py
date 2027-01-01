"""Run a complete prediction command with a separate deadline owner."""

from __future__ import annotations

import argparse
import fcntl
import json
import mmap
import os
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from contextvars import ContextVar
from pathlib import Path
from threading import get_ident
from uuid import uuid4

from . import native as n

_RUNNING, _COMPLETE, _FAILED, _TIMEOUT = range(4)
_BUG_NS, _TIMEOUT_NS = 300_000_000_000, 600_000_000_000
_NESTED = ContextVar("inside_prediction", default=False)


def _state(directory, create=False, *, readonly=False):
    mode = "xb+" if create else ("rb" if readonly else "rb+")
    access = mmap.ACCESS_READ if readonly else mmap.ACCESS_WRITE
    with (directory / "state").open(mode) as stream:
        if create:
            stream.truncate(mmap.PAGESIZE)
        size = min(mmap.PAGESIZE, os.fstat(stream.fileno()).st_size)
        return n._Run(mmap.mmap(stream.fileno(), size, access=access))


def runs(output):
    """Return version metadata in descending launch order, including failed attempts."""
    for path in sorted(Path(output).glob("run-*/state"), reverse=True):
        # Historic Linux and macOS archives use different system page sizes.
        if path.stat().st_size < 4096:
            continue
        yield _metadata(path.parent)


def _metadata(directory):
    page = _state(directory, readonly=True)
    start, group, requested, confirmed, bug, status, elapsed = page.snapshot()
    return {
        "directory": directory,
        "start_ns": start,
        "process_group": group,
        "requested": requested,
        "confirmed": confirmed,
        "bug": bool(bug),
        "status": ("running", "complete", "failed", "timeout")[status],
        "elapsed_ns": elapsed,
        "reaped_ns": page.reaped_ns or None,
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
    except PermissionError:
        # Darwin can return EPERM between SIGKILL and the parent's wait.
        # Only ESRCH proves that the group has drained.
        return True
    return True


def _watch(child, state, start, *, elapsed_floor=0, owner=None):
    while True:
        if owner:
            owner.receive()
            state = owner.state
        code = child.poll()
        drained = code is not None and not _alive(child.pid)
        status = state.decide(code is not None, code == 0, drained, elapsed_floor)
        if status != _RUNNING:
            return status
        elapsed = n._clock_ns() - start
        next_due = _BUG_NS + 1 if elapsed <= _BUG_NS else _TIMEOUT_NS + 1
        delay = min(5_000_000, next_due - elapsed)
        if delay > 0:
            if owner:
                select.select([owner.control], [], [], delay / 1_000_000_000)
            else:
                time.sleep(delay / 1_000_000_000)


def _stop_members(members):
    for pid, born in members.items():
        if born and n._birth(pid) == born:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def _reap(child, members=None):
    if members:
        _stop_members(members)
    child.wait(timeout=2)
    _wait_drained(child.pid, members or {}, launched=True)


def _wait_drained(group, members, *, launched=False):
    for _ in range(100):
        # A reaped leader's PID may now refer to a different group. During
        # recovery we have authority over birth-stamped participants only.
        active = _alive(group) and not (launched and n._birth(group))
        if not active and not any(n._birth(p) == born for p, born in members.items()):
            return
        if launched and active:
            try:
                os.killpg(group, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        time.sleep(0.01)
    raise RuntimeError(f"prediction process group {group} did not drain")


def _quota():
    configured = os.getenv("COSTMODEL_HOST_QUOTA")
    if configured:
        return Path(configured).resolve()
    root = Path(tempfile.gettempdir()) / f"costmodel-{os.getuid()}"
    root.mkdir(mode=0o700, exist_ok=True)
    info = root.lstat()
    if root.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(f"unsafe host quota directory {root}")
    path = root / "quota"
    if not path.exists():
        # Publish only a complete initial page. Never truncate a live ledger.
        with tempfile.NamedTemporaryFile(dir=root) as initial:
            initial.write(struct.pack("=QQ", n._host_usage()[0], 0))
            initial.flush()
            try:
                os.link(initial.name, path)
            except FileExistsError:
                pass
    return path


def _recover(run, *, elapsed_floor=0):
    from ._participants import unfinished

    if run.get("reaped_ns") or run.get("status") == "complete":
        return
    directory = run["directory"]
    if run.get("status", "running") != "running" and not unfinished(directory):
        return  # archived terminal pages may be read-only
    group = run["process_group"]
    state = _state(directory)
    if _alive(group) and n._birth(group):
        if not state.adopt() or run["start_ns"] > n._clock_ns():
            raise RuntimeError(f"cannot verify active process group {group}")
        # The original launcher lost its lock. Retain the original clock and
        # never infer a successful exit from a vanished group.
        while state.managed():
            if state.decide(False, False, False, elapsed_floor) != _RUNNING:
                break
            time.sleep(0.002)
    state.decide(True, False, False, elapsed_floor)
    # The original group can be empty while a registered worker still owns
    # an independent session. Re-read after the launcher has stopped.
    members = unfinished(directory)
    _stop_members(members)
    _wait_drained(group, members)
    state.mark_reaped()


def _reserve(output):
    # Under the output lock an earlier launcher can only have left one
    # unfinished version. Import all legacy pages on the first launch.
    current = output / ".current"
    previous = 0
    if current.exists():
        name = current.read_text(encoding="ascii")
        if Path(name).name != name or not name.startswith("run-"):
            raise ValueError("invalid run index")
        previous = int(name.split("-")[1])
        path = output / name
        page = path / "state"
        if page.exists() and page.stat().st_size >= 4096:
            _recover(_metadata(path))
    else:
        for run in runs(output):
            _recover(run)
            number = run["directory"].name.split("-")[1]
            if number.isdigit():
                previous = max(previous, int(number))
    number = max(time.time_ns(), previous + 1)
    name = f"run-{number:020d}-{uuid4().hex}"
    pending = output / f".{name}.pending"
    pending.write_text(name, encoding="ascii")
    pending.replace(current)
    directory = output / name
    directory.mkdir(mode=0o700)
    return directory


def _launch(command, output, start, control, lock):
    from ._participants import Participants

    directory = _reserve(output)
    with (directory / "state").open("xb+") as stream:
        stream.truncate(mmap.PAGESIZE)
        state = n._Run(mmap.mmap(stream.fileno(), mmap.PAGESIZE))
        state.begin(start)
        try:
            state.attach(os.getpid())
            socket.send_fds(control, [b"state"], [stream.fileno(), lock])
            if control.recv(8) != b"ready":
                raise RuntimeError("missing deadline owner")
        except BaseException:
            state.decide(True, False, True)
            raise
    progress = directory / "progress.tsv"
    progress.touch()
    inputs = {"command": command, "cwd": os.getcwd(), "start_ns": start}
    (directory / "command.json").write_text(json.dumps(inputs), encoding="utf8")
    members = Participants(directory, control)
    members.events.touch()
    quota = _quota()
    control.send(b"quota " + os.fsencode(quota))
    paths = [str(Path(__file__).with_name("_supervised"))]
    if os.getenv("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = dict(
        os.environ,
        COSTMODEL_RUN=str(directory),
        COSTMODEL_PROGRESS=str(progress),
        COSTMODEL_HOST_QUOTA=str(quota),
        COSTMODEL_PARTICIPANTS=str(members.events),
        PYTHONPATH=os.pathsep.join(paths),
    )
    if "COSTMODEL_HOST_QUOTA" not in os.environ:
        env["COSTMODEL_HOST_QUOTA_DYNAMIC"] = "1"
    stdout, stderr = directory / "stdout", directory / "stderr"
    with stdout.open("xb") as out, stderr.open("xb") as err:
        child = subprocess.Popen(command, stdout=out, stderr=err, env=env)
        try:
            success = members.wait(child)
        finally:
            if os.getppid() != members.owner and os.getpid() == os.getpgrp():
                # The controller is the isolated leader. An unexpected owner
                # exit must not leave a locked, unmonitored job behind.
                state.decide(True, False, False)
                _stop_members(members.live)
                os.killpg(os.getpid(), signal.SIGKILL)
    reap = getattr(n, "_reap_host_quota", None)
    if reap:
        reap(str(quota))
    return int(not success)


def _controller(control, start, output, command):
    # Only this isolated group touches paths, versions, logs or subprocess I/O.
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"prediction already running for {output}") from error
        return _launch(command, output, start, control, lock)
    finally:
        os.close(lock)


def _entry():
    with socket.socket(fileno=3) as control:
        try:
            return _controller(control, int(sys.argv[1]), sys.argv[2], sys.argv[3:])
        except (
            OSError,
            ValueError,
            RuntimeError,
            MemoryError,
            subprocess.SubprocessError,
        ) as error:
            control.send(b"error " + str(error).encode("utf8", "replace")[:2048])
            return 1


class _Owner:
    """Independent timer. File descriptors arrive already opened by the worker."""

    def __init__(self, control, start, command, output):
        self.control = control
        self.control.setblocking(False)
        self.state = n._Run(mmap.mmap(-1, mmap.PAGESIZE))
        self.state.begin(start)
        self.lock = None
        self.members = {}
        self.error = None
        self.quota = None
        self.code = None
        code = (
            "import sys; sys.path.insert(0, sys.argv.pop(1)); "
            "from costmodel.supervision import _entry; raise SystemExit(_entry())"
        )
        self.args = [
            sys.executable,
            "-B",
            "-c",
            code,
            str(Path(__file__).parent.parent),
            str(start),
            str(output),
            *command,
        ]

    def start(self, peer):
        # The first child is the isolated group leader. All Popen work,
        # including exec failure handling, runs behind the timer.
        self.pid = os.posix_spawn(
            sys.executable,
            self.args,
            os.environ,
            file_actions=[(os.POSIX_SPAWN_DUP2, peer.fileno(), 3)],
            setpgroup=0,
        )
        self.state.attach(self.pid)

    def poll(self):
        if self.code is None:
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                self.code = os.waitstatus_to_exitcode(status)
                self.receive()
        return self.code

    def wait(self, timeout):
        end = time.monotonic() + timeout
        while self.poll() is None:
            if time.monotonic() >= end:
                raise TimeoutError("prediction launcher did not exit")
            time.sleep(0.001)
        return self.code

    def receive(self):
        for _ in range(64):
            try:
                data, fds, _, _ = socket.recv_fds(self.control, 4096, 2)
            except (BlockingIOError, ConnectionResetError):
                return
            if data == b"state":
                fd, self.lock = fds
                status, elapsed = self.state.snapshot()[-2:]
                try:
                    os.set_inheritable(self.lock, False)
                    self.state = n._Run(mmap.mmap(fd, mmap.PAGESIZE))
                finally:
                    os.close(fd)
                if status != _RUNNING:
                    # A page may already have been queued when the anonymous
                    # startup clock expired. Close it without resuming launch.
                    self.state.decide(True, False, False, elapsed)
                    continue
                if not self.state.adopt() or self.state.snapshot()[1] != self.pid:
                    raise RuntimeError("prediction group identity changed")
                self.control.send(b"ready")
            elif data.startswith(b"member "):
                _, pid, born = data.split()
                self.members[int(pid)] = int(born)
            elif data.startswith(b"quota "):
                self.quota = os.fsdecode(data[6:])
            elif data.startswith(b"error "):
                self.error = data[6:].decode("utf8", "replace")
            else:
                return

    def reap(self):
        self.receive()
        _reap(self, self.members)
        self.state.mark_reaped()
        # An early failure or timeout can kill the group before the launcher
        # sweeps the quota. Do this only after the last member has left.
        reap = getattr(n, "_reap_host_quota", None)
        if self.quota and reap:
            reap(self.quota)


def supervise(command: list[str], output: Path) -> int:
    """Time the interpreter launch through the last readback, rename and child exit."""
    start = n._clock_ns()
    control, peer = socket.socketpair(type=socket.SOCK_DGRAM)
    with control, peer:
        owner = _Owner(control, start, command, output)
        owner.start(peer)
        peer.close()
        try:
            try:
                status = _watch(owner, owner.state, start, owner=owner)
            except BaseException:
                owner.state.decide(True, False, False)
                owner.reap()
                raise
            if status == _COMPLETE:
                owner.state.mark_reaped()
                return 0
            owner.reap()
            if status == _TIMEOUT:
                return 124
            if owner.error:
                raise RuntimeError(owner.error)
            return 1
        finally:
            if owner.lock is not None:
                os.close(owner.lock)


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


def _direct(call, *, timeout_ns=_TIMEOUT_NS):
    # Keep Python callbacks, native handles and return identity in the caller.
    # A private channel arms and cancels exactly one external deadline.
    start = time.monotonic_ns()
    deadline = start + min(timeout_ns, _TIMEOUT_NS)
    caller = os.getpid()
    owner, peer = socket.socketpair()

    def register(frame):
        # A fork can inherit a copy of the observer. Only the caller may
        # register roots. The deadline process follows their descendants.
        if os.getpid() != caller:
            return
        pid = getattr(frame.f_locals["self"], "pid", None)
        if pid and (born := n._birth(pid, caller)):
            owner.sendall(f"{pid} {born}\n".encode("ascii"))

    with owner, peer:
        args = [
            sys.executable,
            "-I",
            "-S",
            "-B",
            str(Path(__file__).with_name("_deadline.py")),
            str(caller),
            str(deadline),
            str(peer.fileno()),
            n.__file__,
        ]
        with subprocess.Popen(
            args, pass_fds=(peer.fileno(),), start_new_session=True
        ) as guard:
            peer.close()
            try:
                if owner.recv(1) != b"R":
                    raise RuntimeError("prediction deadline could not be armed")
                from ._launches import observe

                enable = getattr(n, "_enable_host_quota", None)
                if enable:
                    dynamic = (
                        not os.getenv("COSTMODEL_HOST_QUOTA")
                        or os.getenv("COSTMODEL_HOST_QUOTA_DYNAMIC") == "1"
                    )
                    quota = _quota()
                    owner.sendall(f"quota {os.fsencode(quota).hex()}\n".encode("ascii"))
                    enable(str(quota), dynamic)
                n._progress("request", "start", 0, False, 0, 0)
                report = observe(call, register)
                elapsed = time.monotonic_ns() - start
                n._progress("elapsed_ns", "done", elapsed, report.cache, 0, 0)
                if elapsed > _BUG_NS:
                    n._progress("deadline", "bug", elapsed, report.cache, 0, 0)
                return report
            finally:
                completed = time.monotonic_ns()
                owner.sendall(f"done {completed}\n".encode("ascii"))
                owner.close()
                try:
                    if guard.wait(timeout=2):
                        raise RuntimeError("prediction deadline owner failed")
                except subprocess.TimeoutExpired:
                    guard.kill()
                    raise


def _archive_value(value, stream):
    from .common.snapshot import ValueBudget

    # Stream each ordinary container once. Shared or cyclic configurations
    # must not expand into a tree before normal request validation.
    seen = {}
    budget = ValueBudget()

    def emit(item, depth):
        kind = type(item)
        if kind is int and item.bit_length() > 2000:
            json.dump({"integer_hex": hex(item)}, stream)
        elif kind in (str, int, bool, float, type(None)):
            json.dump(item, stream)
        elif kind not in (dict, list, tuple) or depth > budget.value_limits.depth:
            json.dump({"python_type": kind.__qualname__}, stream)
        elif id(item) in seen:
            json.dump({"container_ref": seen[id(item)]}, stream)
        else:
            budget.retain(256)
            seen[id(item)] = len(seen)
            mapping = kind is dict
            stream.write("{" if mapping else "[")
            rows = item.items() if mapping else enumerate(item)
            for index, (key, child) in enumerate(rows):
                if index:
                    stream.write(",")
                if mapping:
                    json.dump(
                        key if type(key) is str else type(key).__qualname__, stream
                    )
                    stream.write(":")
                emit(child, depth + 1)
            stream.write("}" if mapping else "]")

    emit(value, 1)


def _archive(path, value):
    # Copy file bytes before decoding, including malformed JSON and gzip files.
    # Do not call repr or iterate arbitrary caller-owned objects or generators.
    if isinstance(value, Path):
        (path.parent / (path.name + ".path")).write_text(str(value), encoding="utf8")
        if value.is_file():
            shutil.copyfile(value, path.parent / (path.name + "".join(value.suffixes)))
    elif type(value) is str:
        path.with_suffix(".flow").write_text(value, encoding="utf8")
    elif isinstance(value, n.PredictRequest):
        n._archive_request(value, str(path.with_suffix(".jsonl")))
    elif value is not None:
        with path.with_suffix(".json").open("w", encoding="utf8") as stream:
            if isinstance(value, n.ModelIR):
                json.dump(value.portable(), stream)
            else:
                _archive_value(value, stream)


def _total(counts):
    # The real backend reports a compatibility alias and per-operator detail.
    return sum(
        value
        for name, value in counts.items()
        if not (name == "partitioned_ir" and "partition" in counts)
        and not name.startswith(("pattern.", "price."))
    )


def _record_host(directory, index, error=None):
    limit, live, pending, peak = n._host_usage()
    record = {"limit": limit, "live": live, "pending": pending, "peak": peak}
    if error is not None:
        record["error"] = str(error)
    (directory / f"host-{index:06d}.json").write_text(
        json.dumps(record), encoding="utf8"
    )


def _reported(call, directory, source, config):
    start = n._clock_ns()
    state = _state(directory)
    if not state.managed():
        raise RuntimeError("prediction has no active deadline owner")
    index = state.submit()
    try:
        with (directory / "participants.tsv").open("ab", buffering=0) as stream:
            row = f"{os.getppid()} {os.getpid()} submit\n".encode()
            if stream.write(row) != len(row):
                raise OSError("incomplete prediction process registration")
        n._progress("request", "start", index, False, 0, 0)
        if isinstance(config, str):
            config = Path(config)
        if source is None and isinstance(config, Path):
            source = config.with_suffix(".flow")
        _archive(directory / f"config-{index:06d}", config)
        _archive(directory / f"source-{index:06d}", source)
        report = call()
        n._progress("output", "start", index, report.cache, 0, 0)
        target = directory / f"prediction-{index:06d}.jsonl"
        write_prediction(report, target)
        _record_host(directory, index)
        n._progress(
            "output",
            "done",
            index,
            report.cache,
            _total(report.cache_hits),
            _total(report.cache_misses),
        )
        n._progress("elapsed_ns", "done", n._clock_ns() - start, report.cache, 0, 0)
        state.confirm()
        return report
    except BaseException as error:
        try:
            _record_host(directory, index, error)
        finally:
            state.fail()
        raise


def execute(call, *, source=None, config=None):
    """One supervised output per top-level request, including its nested calls."""
    identity = (os.getpid(), get_ident())
    if _NESTED.get() == identity:
        return call()
    token = _NESTED.set(identity)
    try:
        path = os.getenv("COSTMODEL_RUN")
        if path:
            return _reported(call, Path(path), source, config)
        return _direct(call)
    finally:
        _NESTED.reset(token)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    raise SystemExit(supervise(args.command, args.output))
