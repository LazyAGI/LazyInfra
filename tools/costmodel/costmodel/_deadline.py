"""Watch one in-process prediction without sharing its GIL or process group."""

import os
import select
import signal
import socket
import sys
import time


def _load_native(path):
    # The isolated (-I -S) interpreter needs only the caller's exact extension.
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location("native", path)
    native = module_from_spec(spec)
    spec.loader.exec_module(native)
    return native


def _follow(native, members):
    # Keep descendants after the original worker exits or changes sessions.
    pending = list(members.items())
    while pending:
        pid, born = pending.pop()
        if native._birth(pid) != born:
            members.pop(pid, None)
            continue
        for child, stamp in native._children(pid, born).items():
            if members.get(child) != stamp:
                members[child] = stamp
                pending.append((child, stamp))


def _terminate(native, members, quota, owner):
    _follow(native, members)
    for pid, born in members.items():
        if native._birth(pid) == born:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if quota:
        # The parent cannot return its live balance after SIGKILL.
        for _ in range(100):
            if os.getppid() != owner and not any(
                native._birth(p) == stamp for p, stamp in members.items()
            ):
                break
            time.sleep(0.01)
        native._reap_host_quota(quota)


def guard(owner, deadline, control, module):
    if os.getppid() != owner:
        return
    control.sendall(b"R")
    members = {}
    quota = None
    native = None
    pending = b""
    while True:
        delay = max(0, deadline + 1 - time.monotonic_ns()) / 1_000_000_000
        if members:
            delay = min(delay, 0.005)
        if select.select([control], [], [], delay)[0]:
            data = control.recv(8192)
            if not data:
                return
            *rows, pending = (pending + data).split(b"\n")
            for row in rows:
                key, value = row.split()
                if key == b"done":
                    if int(value) <= deadline:
                        return
                elif key == b"quota":
                    quota = os.fsdecode(bytes.fromhex(value.decode("ascii")))
                else:
                    members[int(key)] = int(value)
        if time.monotonic_ns() > deadline:
            # No group signal. Only the verified parent and the workers of
            # this specific call may be terminated.
            if os.getppid() == owner:
                os.kill(owner, signal.SIGKILL)
                _terminate(native or _load_native(module), members, quota, owner)
            return
        if members:
            native = native or _load_native(module)
            _follow(native, members)


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[3])) as channel:
        guard(int(sys.argv[1]), int(sys.argv[2]), channel, sys.argv[4])
