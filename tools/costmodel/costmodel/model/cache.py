"""One atomic local publication per typed Model IR signature."""
from collections import OrderedDict
from contextlib import ExitStack, suppress
from functools import lru_cache
import json
import os
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from threading import Lock

from ..common.contracts import digest
from .compiler import compile_ir
from .model import _read_variant, _revision, publish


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
    # A variant can inherit infer, vjp or replay_rule while keeping the same work.
    return digest((_revision(cls.work), tuple(_revision(base) for base in cls.__mro__ if base is not object)))


def _disk(folder, key, manifest, registry):
    try:
        meta = json.loads((folder / "manifest.json").read_bytes())
        entry, = meta["variants"]
        path = folder / "graph.jsonl"
        if (meta["cache_key"] != key or entry["signature"] != manifest["variants"][0]["signature"]
                or meta["name"] != manifest["bundle_name"] or meta["version"] != manifest["version"]):
            return
        bundle = _read_variant(path, meta, entry, manifest["bundle_name"], registry)
        expected = manifest["ir"].get("evidence", {}).get("fingerprint")
        if expected is None or expected == entry["digest"]:
            return bundle
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        return None


def _publish(folder, bundle, defaults):
    key = folder.name
    with TemporaryDirectory(dir=folder.parent, prefix="." + key + "-") as tmp:
        directory = publish([bundle], Path(tmp), defaults=defaults, cache_key=key)
        if folder.exists():
            folder.rename(Path(tmp) / ".invalid")
        directory.rename(folder)


def _load(root, key, manifest, registry, source):
    folder = root / key
    bundle = _disk(folder, key, manifest, registry)
    if bundle:
        return bundle
    with ExitStack() as stack:
        try:
            import fcntl

            root.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context((root / (key + ".lock")).open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        except (OSError, ImportError):
            lock = None
        else:
            bundle = _disk(folder, key, manifest, registry)
            if bundle:
                return bundle
            for stale in root.glob("." + key + "-*"):
                rmtree(stale, ignore_errors=True)
        bundle = compile_ir(manifest["ir"], registry, source, manifest["blocks"])
        bundle.validate(registry)
        if lock is not None:
            with suppress(OSError):
                _publish(folder, bundle, manifest["defaults"])
        return bundle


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
