"""Canonical D08 and D09 export and bounded readback of queues and event arrays."""
from codecs import getincrementaldecoder
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..common.contracts import Failure, _record_key, check
from ..planning.archive import _block_size, _read, _save, signature
from ..planning.columns import MemoryLimit, _budget, admit, budget_options, memory_budget
from ..simulation.result_pages import PageWriter
from ..simulation.native_records import evaluation_digest
from ..simulation.run_record import Change, RunRecord
from .evaluation import Evaluation, is_native


def save_result(path, value):
    if not isinstance(value, (RunRecord, Evaluation)):
        raise TypeError("expected a run or evaluation")
    single = isinstance(value, RunRecord)
    records = (value,) if single else value.records
    if not all(map(is_native, records)):
        return _save(path, value)
    path = Path(path)
    handle = records[0].changes.handle if records else None
    ordinary = not single and bool(value.schedule and value.schedule.ordinary)
    options = getattr(handle, "host_budget", budget_options(ordinary))
    if _budget.get():
        requested = budget_options(ordinary)
        options = dict(requested, limit=min(options["limit"], requested["limit"]))
    with memory_budget(**options):
        _block_size("archive.write", 3, ordinary=ordinary)
        with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as stream:
            if single:
                try:
                    key = handle.signature(stream.fileno(), **options)
                except MemoryError as exc:
                    raise MemoryLimit(Failure("INCOMPLETE", "host_memory", str(exc))) from exc
            else:
                key = evaluation_digest(value, summary=False, fd=stream.fileno())
            stream.close()
            path.hardlink_to(stream.name)
    return key


class _Metadata:
    """Strip D08 changes from the canonical D01 stream, spooling one event at a time."""

    def __init__(self, source, size):
        self.source = source
        self.size = size
        self.digest = sha256()
        self.writers = []
        self.parts = self._parts()

    def read(self, size):
        return next(self.parts, b"")

    def _parts(self):
        decoder = getincrementaldecoder("utf-8")()
        parser = json.JSONDecoder()
        marker = '["changes",["list",['
        record = '["record","' + _record_key(RunRecord) + '",['
        seek = record
        event_key = _record_key(Change)
        pending = ""
        writer = None
        while raw := self.source.read(self.size):
            self.digest.update(raw)
            admit("result.import", 8 * (self.size + len(pending)))
            pending += decoder.decode(raw)
            cursor = 0
            while cursor < len(pending):
                if writer is None:
                    start = pending.find(seek, cursor)
                    if start < 0:
                        cut = max(cursor, len(pending) - len(seek) + 1)
                        if cut > cursor:
                            yield pending[cursor:cut].encode()
                        cursor = cut
                        break
                    end = start + len(seek)
                    yield pending[cursor:end].encode()
                    cursor = end
                    if seek == record:
                        seek = marker
                        continue
                    seek = record
                    writer = PageWriter()
                    self.writers.append(writer)
                elif pending[cursor] == "]":
                    writer = None
                elif pending[cursor] == ",":
                    cursor += 1
                else:
                    try:
                        row, end = parser.raw_decode(pending, cursor)
                    except json.JSONDecodeError:
                        break
                    check(row[:2] == ["record", event_key], "incorrect D08 event")
                    writer.append(pending[cursor:end].encode())
                    cursor = end
            pending = pending[cursor:]
        pending += decoder.decode(b"", final=True)
        check(writer is None, "truncated D08 journal")
        if pending:
            yield pending.encode()


def load_result(path, *, expected=None):
    size = _block_size("result.open", 4)
    with Path(path).open("rb") as source:
        metadata = _Metadata(source, size)
        value = _read(metadata, size)
    checksum = metadata.digest.hexdigest()
    check(expected is None or checksum == expected, "damaged result archive")
    if not isinstance(value, (RunRecord, Evaluation)):
        raise TypeError("expected a run or evaluation")
    records = value.records if isinstance(value, Evaluation) else (value,)
    restored = tuple(replace(r, changes=w.seal(r.boundaries))
                     for r, w in zip(records, metadata.writers, strict=True))
    value = replace(value, records=restored) if isinstance(value, Evaluation) else restored[0]
    check(signature(value) == checksum, "noncanonical result archive")
    return value
