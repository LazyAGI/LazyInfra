"""Track the workers of one isolated prediction command."""

from __future__ import annotations

import os
import select
import stat
import sys
import time

from . import native as n


def unfinished(directory):
    """Replay the launcher's birth-stamped receipts after its lock is gone."""
    live = {}
    try:
        fd = os.open(
            directory / "processes.tsv", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        )
    except FileNotFoundError:
        return live  # legacy page or failure before the first participant
    with os.fdopen(fd, encoding="ascii") as stream:
        info = os.fstat(fd)
        parent = directory.stat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or parent.st_uid != os.getuid()
            or parent.st_mode & 0o022
        ):
            raise RuntimeError("cannot verify process registration owner")
        for row in stream:
            if not row.endswith("\n"):
                raise RuntimeError("incomplete process registration")
            _, pid, born, event = row.rstrip().split("\t")
            pid, born = int(pid), int(born)
            if event == "start" and pid > 1 and born:
                live[pid] = born
            elif live.get(pid) == born:
                del live[pid]
    # An old PID may have been reassigned while the launcher was down.
    members = {pid: born for pid, born in live.items() if n._birth(pid) == born}
    if os.getpid() in members or os.getppid() in members:
        raise RuntimeError("invalid prediction owner registration")
    return members


class Participants:
    """Combine parent wait receipts with OS exit events for orphan workers."""

    def __init__(self, directory, control):
        self.control = control
        self.owner = os.getppid()
        self.log = directory / "processes.tsv"
        self.events = directory / "participants.tsv"
        self.live = {}
        self.statuses = {}
        self.failed = False
        self.queue = select.kqueue() if sys.platform == "darwin" else None
        # Linux reparents orphans to this dedicated launcher, never to the
        # interpreter which called supervise() or one of its other threads.
        n._adopt_orphans()

    def _record(self, pid, born, event):
        with self.log.open("a", encoding="ascii") as out:
            out.write(f"{n._clock_ns()}\t{pid}\t{born}\t{event}\n")

    def _join(self, pid):
        if pid in self.live or pid in self.statuses:
            return
        born = n._birth(pid)
        self.live[pid] = born
        if not born:
            return  # an early exit must still have a matching wait receipt
        self._record(pid, born, "start")
        self.control.send(f"member {pid} {born}".encode())
        if self.queue:
            # Darwin's NOTE_EXITSTATUS is absent from some Python versions.
            event = select.kevent(
                pid,
                filter=select.KQ_FILTER_PROC,
                flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                fflags=select.KQ_NOTE_EXIT | 0x04000000,
            )
            try:
                self.queue.control([event], 0)
            except ProcessLookupError:
                pass

    def _exit(self, pid, status):
        if pid in self.statuses:
            if self.statuses[pid] != status:
                raise RuntimeError(f"conflicting exit records for process {pid}")
            return
        self.statuses[pid] = status
        self.failed |= status != 0
        self._record(pid, self.live.pop(pid, 0), status)

    def _read(self, stream):
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line.endswith(b"\n"):
                stream.seek(position)
                return
            parent, child, event = line.split()
            pid = int(child)
            if event == b"submit":
                self._join(pid)
                continue
            if int(parent) not in self.live and int(parent) not in self.statuses:
                raise RuntimeError(f"unknown process parent {parent!r}")
            if event == b"start":
                self._join(pid)
            else:
                self._exit(pid, int(event))

    def _orphans(self, *, final=False):
        if self.queue:
            # Darwin may retire proc_pidinfo just before delivering NOTE_EXIT.
            delay = 0.05 if final else 0
            for event in self.queue.control([], len(self.live) + 1, delay):
                self._exit(event.ident, os.waitstatus_to_exitcode(event.data))
        else:
            while True:
                try:
                    pid, status = os.waitpid(-1, os.WNOHANG)
                except ChildProcessError:
                    return
                if not pid:
                    self._join_linux_orphans()
                    return
                self._exit(pid, os.waitstatus_to_exitcode(status))

    def _join_linux_orphans(self):
        path = "/proc/thread-self/children"
        with open(path, "rb") as children:
            for pid in children.read().split():
                self._join(int(pid))

    def wait(self, command):
        self._join(command.pid)
        try:
            with self.events.open("rb") as stream:
                while os.getppid() == self.owner:
                    self._read(stream)
                    if self.failed:
                        return False
                    code = command.poll()
                    if code is not None:
                        self._exit(command.pid, code)
                        self._orphans()
                        self._read(stream)
                        # Read the parent's last writes after observing exit.
                        if not self.live:
                            return not self.failed
                        if not any(
                            born and n._birth(pid) == born
                            for pid, born in self.live.items()
                        ):
                            self._orphans(final=True)
                            self._read(stream)
                            if self.live:
                                self._record(next(iter(self.live)), 0, "missing exit")
                                return False
                            return not self.failed
                    time.sleep(0.002)
                raise RuntimeError("prediction deadline owner exited")
        finally:
            if self.queue:
                self.queue.close()
