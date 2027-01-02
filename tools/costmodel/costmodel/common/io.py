"""Read JSON or gzip and atomically replace complete artifacts."""

import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


def read(path):
    path = Path(path)
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return json.loads(data)


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    packed = path.suffix == ".gz"
    data = (
        obj._dump().encode()
        if hasattr(obj, "_dump")
        else json.dumps(
            obj,
            ensure_ascii=False,
            allow_nan=False,
            indent=None if packed else 2,
            separators=(",", ":") if packed else None,
        ).encode()
    )
    if packed:
        data = gzip.compress(data, compresslevel=3, mtime=0)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_pair(path, model, target, ir):
    """Stage both artifacts before replacing either. Roll back on publication failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as stage:
        temp = Path(stage)
        write(temp / path.name, model)
        write(temp / target.name, ir)
        backup = temp / "previous"
        directory = os.open(path.parent, os.O_RDONLY) if os.name == "posix" else None
        try:
            if directory is not None:
                import fcntl

                fcntl.flock(directory, fcntl.LOCK_EX)
            if path.exists():
                os.link(path, backup)
            (temp / path.name).replace(path)
            try:
                (temp / target.name).replace(target)
            except BaseException:
                if backup.exists():
                    backup.replace(path)
                else:
                    path.unlink()
                raise
        finally:
            if directory is not None:
                os.close(directory)
