"""D08 event pages. Keep the public D01 bytes separate from the private page directory."""
from array import array
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import os
from struct import Struct
from tempfile import TemporaryFile
from weakref import finalize

from ..common.contracts import Failure, SnapshotView, _decode, dumps
from ..planning.columns import MemoryLimit, admit, native

PAGE = 256
_HEADER = Struct("<QQQ32s")


class PageWriter(Sequence):
    """Spool encoded archive events. Reads begin only after sealing all pages."""

    def __init__(self):
        self.directory = []
        self.tail = []
        self.count = 0
        self.stream = None
        self.metrics = Counter()
        self.cache = None
        self.sealed = False
        self.terminals = {}

    def __len__(self):
        return self.count

    def append(self, event):
        if self.sealed:
            raise TypeError("sealed D08 journal")
        if len(self.tail) == PAGE:
            self._emit()
        self.tail.append(event)
        self.count += 1

    def _emit(self):
        budget = 256 * 1024
        admit("result.page", budget)
        if self.stream is None:
            self.stream = TemporaryFile()
            finalize(self, self.stream.close)
        body = bytearray()
        offsets = array("Q", [0])
        for data in self.tail:
            if len(body) + len(data) > budget:
                budget = max(2 * budget, len(body) + len(data))
                admit("result.page", budget)
            body.extend(data)
            offsets.append(len(body))
        admit("result.flush", len(body) + len(offsets) * offsets.itemsize)
        body.extend(offsets.tobytes())
        number = len(self.directory)
        header = _HEADER.pack(number, len(self.tail), len(body), sha256(body).digest())
        offset = self.stream.tell()
        self.stream.write(header)
        self.stream.write(body)
        self.directory.append((offset, header))
        self.metrics["written_bytes"] += len(body) + len(header)
        self.metrics["written_pages"] += 1
        self.tail.clear()

    def seal(self, boundaries):
        if self.sealed:
            raise TypeError("sealed D08 journal")
        if self.tail:
            self._emit()
        if self.stream is not None:
            admit("result.sync", 8192)
            self.stream.flush()
            self.metrics["flushes"] += 1
        # The terminal and its publish belong to a single execution, including
        # when they fall on opposite sides of a page boundary.
        self.terminals = {s: s for b in boundaries for s in b.terminals}
        self.sealed = True
        return Changes(self)

    def _read(self, number):
        cached = self.cache
        if cached is not None and cached[0] == number:
            return cached[1:]
        offset, expected = self.directory[number]
        _, rows, size, checksum = _HEADER.unpack(expected)
        admit("result.read", size * 2 + len(expected))
        data = os.pread(self.stream.fileno(), len(expected) + size, offset)
        body = memoryview(data)[len(expected):]
        if data[:len(expected)] != expected or len(body) != size or sha256(body).digest() != checksum:
            raise OSError(f"damaged D08 page {number}")
        offsets = body[-(rows+1)*8:].cast("Q")
        self.metrics["read_pages"] += 1
        self.metrics["read_bytes"] += len(data)
        self.cache = number, body, offsets
        return body, offsets

    def raw(self, index):
        number, slot = divmod(index, PAGE)
        self.metrics["locations"] += 1
        data, offsets = self._read(number)
        return data[offsets[slot]:offsets[slot+1]]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(self.count)))
        index = range(self.count)[index]
        raw = self.raw(index)
        self.metrics["decoded_bytes"] += len(raw)
        event = _decode(json.loads(raw.tobytes()))
        # Numeric equality alone can conflate differently encoded aliases.
        if event.kind == "publish":
            signal = event.detail["signal"]
            target = self.terminals.get(signal)
            if (target is not None and hasattr(target, "execution")
                    and dumps(target) == dumps(signal) and dumps(event.instance) == dumps(target.execution)):
                event = replace(event, instance=target.execution, detail=dict(event.detail, signal=target))
        elif event.kind == "update" and "terminals" in event.detail:
            names = tuple(self.terminals.get(s, s) for s in event.detail["terminals"])
            if dumps(names) == dumps(event.detail["terminals"]):
                event = replace(event, detail=dict(event.detail, terminals=names))
        return event


@dataclass(frozen=True, eq=False)
class Changes(Sequence, SnapshotView):
    _pages: PageWriter

    def __len__(self):
        return len(self._pages)

    def __getitem__(self, key):
        return self._pages[key]

    def __eq__(self, other):
        return (isinstance(other, Sequence) and len(self) == len(other)
                and all(a == b for a, b in zip(self, other)))

    def __hash__(self):
        return hash(self.snapshot())

    def __reduce__(self):
        return tuple, (self.snapshot(),)

    def snapshot(self):
        return tuple(self)

    def view(self, index):
        """Native read-only view retaining the immutable page independently of this run."""
        raw = self._pages.raw(range(len(self))[index])
        return memoryview(native.Column(raw, len(raw)))

    def wire_parts(self):
        yield b'["list",['
        for i in range(len(self)):
            if i:
                yield b','
            yield self._pages.raw(i)
        yield b']]'

    @property
    def metrics(self):
        return dict(self._pages.metrics)


def storage_failure(exc, work):
    if isinstance(exc, MemoryLimit):
        return replace(exc.failure, work=work)
    if isinstance(exc, MemoryError):
        return Failure("INCOMPLETE", "host_memory", "SimulationRun", work=work)
    return Failure("INCOMPLETE", "storage", "D08", actual=str(exc), work=work)
