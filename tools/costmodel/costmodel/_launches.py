"""Observe worker creation for a direct call without replacing launch methods."""

import sys
from multiprocessing.process import BaseProcess
from subprocess import Popen
from threading import RLock, get_ident

from . import native as n

_codes = (Popen._execute_child.__code__, BaseProcess.start.__code__)
_monitor = getattr(sys, "monitoring", None)
_lock = RLock()
_observers = {}
_tool = None


def _launched(code, offset, result):
    notify = _observers.get(get_ident())
    if notify is not None:
        notify(sys._getframe(1))


def _release(tool):
    for code in _codes:
        _monitor.set_local_events(tool, code, 0)
    _monitor.register_callback(tool, _monitor.events.PY_RETURN, None)
    _monitor.free_tool_id(tool)


def _subscribe():
    # Python 3.12+ can observe just these two returns. Share one temporary
    # slot between simultaneous predictions, leaving existing tools alone.
    for tool in (3, 4):
        try:
            _monitor.use_tool_id(tool, "costmodel")
        except ValueError:  # another tool owns the slot
            continue
        try:
            event = _monitor.events.PY_RETURN
            _monitor.register_callback(tool, event, _launched)
            for code in _codes:
                _monitor.set_local_events(tool, code, event)
        except BaseException:
            _release(tool)
            raise
        return tool
    return None


def observe(call, notify):
    global _tool
    thread = get_ident()
    if thread in _observers:
        return call()
    with _lock:
        if _monitor and not _observers:
            _tool = _subscribe()
        if _tool is not None:
            _observers[thread] = notify
    if thread not in _observers:
        # Older runtimes or busy monitoring slots need a thread-local observer.
        return n._observe_launch(call, *_codes, notify)
    try:
        return call()
    finally:
        with _lock:
            del _observers[thread]
            if not _observers:
                _release(_tool)
                _tool = None
