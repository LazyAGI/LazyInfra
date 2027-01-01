"""Forward subprocess creation and wait results only inside a supervised command."""

import os
import sys


def _install(path):
    import subprocess

    def record(pid, status):
        data = f"{os.getpid()} {pid} {status}\n".encode()
        with open(path, "ab", buffering=0) as out:
            if out.write(data) != len(data):
                raise OSError("incomplete participant notification")

    # The parent is the only portable source of a child's wait status once
    # waitpid has consumed it. Keep the original Popen class and call semantics.
    launch = subprocess.Popen.__init__
    waited = subprocess.Popen._handle_exitstatus

    def start(self, *args, **kwargs):
        launch(self, *args, **kwargs)
        try:
            record(self.pid, "start")
        except BaseException:
            self.kill()
            self.wait()
            raise

    def finish(self, status, *args, **kwargs):
        waited(self, status, *args, **kwargs)
        record(self.pid, self.returncode)

    subprocess.Popen.__init__ = start
    subprocess.Popen._handle_exitstatus = finish


def _startup():
    from importlib.machinery import PathFinder

    # Drop this one launch-only path, then run the application's normal hook.
    location = os.path.dirname(__file__)
    sys.path[:] = [p for p in sys.path if p != location]
    spec = PathFinder.find_spec("sitecustomize", sys.path)
    if spec and spec.loader:
        import importlib.util

        module = importlib.util.module_from_spec(spec)
        sys.modules["sitecustomize"] = module
        spec.loader.exec_module(module)
    _install(os.environ["COSTMODEL_PARTICIPANTS"])


if os.environ.get("COSTMODEL_PARTICIPANTS"):
    _startup()
