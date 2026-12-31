"""Read JSON or gzip and atomically replace complete artifacts."""

import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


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
