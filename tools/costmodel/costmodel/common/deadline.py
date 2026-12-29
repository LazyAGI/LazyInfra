"""One monotonic wall budget, including time in native code and nested calls."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import os
import subprocess
import sys
import time
import warnings

SLOW_SECONDS = 300
HARD_SECONDS = 600
_active = ContextVar("costmodel_deadline", default=None)

# A Python alarm handler cannot interrupt a C extension holding the GIL.
# Reading EOF cancels the timer even if the parent exits abnormally.
_WATCH = """
import os, select, signal, sys, time
pid, end = int(sys.argv[1]), float(sys.argv[2])
if not select.select([0], [], [], max(0, end-time.monotonic()))[0] and os.getppid() == pid:
    os.write(2, b'CostModel: 600 s end-to-end deadline exceeded (severe performance bug)\\n')
    os.kill(pid, signal.SIGKILL)
"""


@contextmanager
def deadline():
    started = _active.get()
    if started is not None:
        yield started
        return
    started = time.monotonic()
    with subprocess.Popen([sys.executable, "-I", "-S", "-c", _WATCH, str(os.getpid()),
                           str(started + HARD_SECONDS)], stdin=subprocess.PIPE) as guard:
        token = _active.set(started)
        try:
            yield started
        finally:
            elapsed = time.monotonic() - started
            _active.reset(token)
            guard.stdin.close()
            if elapsed > SLOW_SECONDS:
                warnings.warn(f"CostModel performance bug: {elapsed:.3f} s end-to-end", RuntimeWarning)


def bounded(function):
    @wraps(function)
    def run(*args, **kwargs):
        with deadline():
            return function(*args, **kwargs)
    return run
