"""One atomic local publication per typed Model IR signature."""
from collections import OrderedDict
from functools import lru_cache
import json
import os
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from threading import Lock

from ..common.contracts import digest
from .compiler import compile_ir
from .model import ModelBundle, _read, _revision, publish


_memory = OrderedDict()
_guard = Lock()


@lru_cache
def _implementation():
    root = Path(__file__).parent
    files = [root / name for name in ("ir.py", "compiler.py", "builder.py", "graph.py", "model.py")]
    for folder in ("operators", "layers", "capture"):
        files.extend(sorted((root / folder).glob("*.py")))
    return digest(tuple(p.read_bytes() for p in files))


@lru_cache
def _operator(cls):
    return _revision(cls), _revision(cls.work)


def _disk(folder, key, manifest, registry):
    try:
        meta = json.loads((folder / "manifest.json").read_bytes())
        entry, = meta["variants"]
        path = folder / "graph.jsonl"
        if (meta["cache_key"] != key or entry["signature"] != manifest["variants"][0]["signature"]
                or meta["name"] != manifest["bundle_name"] or meta["version"] != manifest["version"]):
            return
        bundle = _read(path, path.stat().st_ctime_ns, meta["sha256"], entry["root"])
        if (isinstance(bundle, ModelBundle) and bundle.manifest["name"] == manifest["bundle_name"]
                and bundle.manifest["version"] == manifest["version"] and meta["schema"] == bundle.schema
                and entry == bundle.variant(entry["root"])
                and manifest["ir"].get("evidence", {}).get("fingerprint", bundle.fingerprint) == bundle.fingerprint):
            bundle.validate(registry)
            return bundle
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        return None


def _load(root, key, manifest, registry, source):
    folder = root / key
    bundle = _disk(folder, key, manifest, registry)
    if bundle:
        return bundle
    try:
        import fcntl

        root.mkdir(parents=True, exist_ok=True)
        with (root / (key + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            bundle = _disk(folder, key, manifest, registry)
            if bundle:
                return bundle
            for stale in root.glob("." + key + "-*"):
                rmtree(stale, ignore_errors=True)
            bundle = compile_ir(manifest["ir"], registry, source, manifest["blocks"])
            bundle.validate(registry)
            with TemporaryDirectory(dir=root, prefix="." + key + "-") as tmp:
                publish([bundle], Path(tmp), defaults=manifest["defaults"])
                directory = Path(tmp) / manifest["bundle_name"] / manifest["version"]
                index = directory / "manifest.json"
                meta = json.loads(index.read_bytes())
                meta["cache_key"] = key
                index.write_text(json.dumps(meta))
                if folder.exists():
                    folder.rename(Path(tmp) / "invalid")
                directory.rename(folder)
            return bundle
    except (OSError, ImportError):
        return bundle or compile_ir(manifest["ir"], registry, source, manifest["blocks"])


def cached_bundle(source, manifest, registry):
    root = Path(os.environ.get("COSTMODEL_CACHE_DIR", "~/.cache/costmodel")).expanduser().resolve()
    ops = {k: (op.capabilities, _operator(type(op))) for k, op in registry.definitions.items()}
    key = digest((manifest["key"], manifest["schema"], manifest["variants"], _implementation(), ops))
    with _guard:
        if (root, key) in _memory:
            _memory.move_to_end((root, key))
            return _memory[root, key]
    bundle = _load(root, key, manifest, registry, source)
    with _guard:
        _memory[root, key] = bundle
        if len(_memory) > 8:
            _memory.popitem(last=False)
    return bundle
