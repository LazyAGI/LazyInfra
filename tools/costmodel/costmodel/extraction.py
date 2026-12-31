"""Optional metadata-only frontend. Handwritten Flow bypasses extraction."""

import re
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from threading import Lock
from typing import NamedTuple

from lark.exceptions import LarkError

from . import _preflight
from ._source import Draft, snapshot, translate


class Evidence(NamedTuple):
    text: str
    ports: Mapping
    origins: Mapping
    counts: _preflight.Counts
    cache_state: str


class _Entry(NamedTuple):
    draft: Draft
    counts: _preflight.Counts
    hold: object
    size: int


class _Cache:
    """Only lookup, publication and removal hold the lock."""

    def __init__(self):
        self.limit = 64 << 20
        self.lock = Lock()
        self.entries = OrderedDict()
        self.size = 0

    def __len__(self):
        with self.lock:
            return len(self.entries)

    def lookup(self, key):
        with self.lock:
            item = self.entries.get(key)
            if item is not None:
                self.entries.move_to_end(key)
                return item.draft, item.counts

    def evict(self):
        with self.lock:
            if not self.entries:
                return False
            _key, item = self.entries.popitem(last=False)
            self.size -= item.size
        return True

    def publish(self, key, draft, counts, hold):
        size = hold.bytes + draft.size + counts.hold.bytes
        if size > self.limit:
            return
        discarded = []
        with self.lock:
            old = self.entries.get(key)
            if old is not None:
                if old.counts.key == counts.key:
                    return
                self.size -= old.size
                self.entries.pop(key)
            while self.size + size > self.limit:
                discarded.append(self.entries.popitem(last=False))
                self.size -= discarded[-1][1].size
            self.entries[key] = _Entry(draft, counts, hold, size)
            self.size += size


def _checked(draft, budget, prior):
    try:
        counts = _preflight.preflight(draft.text, {}, budget, prior)
    except (LarkError, ValueError, TypeError) as exc:
        line = getattr(exc, "line", None)
        if line is None:
            match = re.search(r"line (\d+)", str(exc))
            if match:
                line = int(match[1])
        origin = draft.origins.get(line)
        if origin:
            raise ValueError(f"generated Flow line {line}, {origin}: {exc}") from exc
        raise ValueError(f"generated Flow: {exc}") from exc
    if (counts.N, counts.F, counts.C) != draft.expected:
        raise ValueError("inconsistent extraction counts")
    return counts


class ModelExtractor:
    """Translate a Python model statically, or return a supplied Flow sample."""

    def __init__(self, flow=None):
        self.flow = flow
        self._cache = _Cache()

    def extract(self, source: Path, structure: Mapping[str, object]) -> str:
        if self.flow is not None:
            if not self.flow:
                raise ValueError("mock extraction requires a Flow sample")
            return self.flow
        return self._extract(source, structure, _preflight.Budget(), True).text

    def _extract(self, source, structure, budget, cache):
        if self.flow is not None or not isinstance(source, Path):
            raise ValueError("expected a source path and a real extractor")
        budget.cache = self._cache
        try:
            with budget.temporary(0):
                raw, params = snapshot(source, structure, budget)
                key = (
                    raw,
                    tuple(sorted((k, type(v), v) for k, v in params.items())),
                    _preflight.RULES,
                )
                saved = self._cache.lookup(key) if cache else None
                if saved is None:
                    draft = translate(raw, source, params, budget)
                    prior = None
                    state = "miss" if cache else "disabled"
                else:
                    draft, prior = saved
                    state = "hit"
                counts = _checked(draft, budget, prior)
                if cache and counts is not prior:
                    size = 1024 + len(raw) + sum(384 + 4 * len(k) for k in params)
                    self._cache.publish(key, draft, counts, budget.reserve(size))
                return Evidence(draft.text, draft.ports, draft.origins, counts, state)
        except UnicodeDecodeError as exc:
            raise UnicodeDecodeError(
                exc.encoding, exc.object, exc.start, exc.end, f"{source}: {exc.reason}"
            ) from exc
        except (ValueError, TypeError, NotImplementedError, MemoryError) as exc:
            raise type(exc)(f"{source}: {exc}") from exc
        except RecursionError as exc:
            raise ValueError(f"{source}: source interpreter stack exceeded") from exc


_real = ModelExtractor()
# Handwritten Flow and source requests draw from the same host ledger.
_preflight.Budget.cache = _real._cache
