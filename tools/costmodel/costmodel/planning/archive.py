"""D01 schedule snapshots. Never build a base64 string the size of the graph."""
from base64 import b64decode, b64encode
from collections import deque
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..common.contracts import (SCHEMA, FrozenMap, Record, SnapshotView, _compact_json,
                                _encode, _fields, _record_key, loads)
from .columns import admit, MemoryLimit


# A multiple of three keeps every base64 block except the last unpadded.
BLOCK = 3 * 65536
BLOB = b'["bytes","'


def _block_size(point, buffers, *, ordinary=False):
    size = BLOCK
    while True:
        try:
            admit(point, buffers * size, ordinary=ordinary)
            return size
        except MemoryLimit:
            if size <= 3072:
                raise
            size //= 2


def _parts(value, block_size):
    if isinstance(value, SnapshotView) and hasattr(value, "wire_parts"):
        yield from value.wire_parts()
    elif isinstance(value, SnapshotView):
        yield from _parts(value.snapshot(), block_size)
    elif isinstance(value, bytes):
        yield BLOB
        data = memoryview(value)
        for start in range(0, len(data), block_size):
            yield b64encode(data[start:start+block_size])
        yield b'"]'
    elif isinstance(value, (FrozenMap, tuple)):
        mapping = isinstance(value, FrozenMap)
        yield b'["map",[' if mapping else b'["list",['
        items = value._rows() if mapping else value
        for i, item in enumerate(items):
            if i:
                yield b','
            if mapping:
                key, field = item
                yield b'['
                yield from _parts(key, block_size)
                yield b','
                yield from _parts(field, block_size)
                yield b']'
            else:
                yield from _parts(item, block_size)
        yield b']]'
    elif isinstance(value, Record):
        yield b'["record",' + _compact_json(_record_key(type(value))).encode() + b',['
        for i, name in enumerate(_fields(type(value))):
            yield (b',[' if i else b'[') + _compact_json(name).encode() + b','
            yield from _parts(getattr(value, name), block_size)
            yield b']'
        yield b']]'
    else:
        yield _compact_json(_encode(value)).encode()


def _wire(value, block_size):
    yield b'[' + _compact_json(SCHEMA).encode() + b','
    yield from _parts(value, block_size)
    yield b']'


def signature(identity, *, ordinary=False):
    size = _block_size("signature.schedule", 2, ordinary=ordinary)
    state = sha256()
    for block in _wire(identity, size):
        state.update(block)
    return state.hexdigest()


def save_schedule(path, schedule):
    return _save(path, schedule, ordinary=schedule.ordinary)


@contextmanager
def _publish(path):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as stream:
        yield stream
        stream.close()
        path.hardlink_to(stream.name)


def _save(path, value, *, ordinary=False, verify=False):
    size = _block_size("archive.write", 4 if verify else 3, ordinary=ordinary)
    state = sha256()
    with _publish(path) as stream:
        for block in _wire(value, size):
            stream.write(block)
            state.update(block)
        if verify:
            stream.seek(0)
            if _read(iter(partial(stream.read, size), b""), size, ordinary=ordinary) != value:
                raise ValueError("snapshot round trip failed")
    return state.hexdigest()


def _decode_block(data, final):
    if not final and b'=' in data:
        raise ValueError("early padding in schedule")
    result = b64decode(data, validate=True)
    if final and b64encode(result) != data:
        raise ValueError("noncanonical bytes")
    return result


def _read(chunks, size, *, ordinary=False):
    """Remove canonical byte payloads before parsing the smaller record tree."""
    metadata = BytesIO()
    blobs = deque()
    pending = b""
    active = None
    for chunk in chunks:
        admit("archive.block", 4 * size, ordinary=ordinary)
        pending += chunk
        start = 0
        while start < len(pending):
            if active is None:
                pos = pending.find(BLOB, start)
                if pos < 0:
                    # Keep a possible partial match spanning the next read.
                    cut = max(start, len(pending) - len(BLOB) + 1)
                    metadata.write(pending[start:cut])
                    start = cut
                    break
                metadata.write(pending[start:pos + len(BLOB) - 1])
                start = pos + len(BLOB)
                active = BytesIO()
            end = pending.find(b'"', start)
            cut = end if end >= 0 else start + max(0, (len(pending) - start - 1) // 4 * 4)
            try:
                active.write(_decode_block(pending[start:cut], end >= 0))
            except ValueError:
                # An ordinary key named "bytes" may precede any JSON string.
                metadata.write(b'"')
                metadata.write(b64encode(active.getbuffer()))
                metadata.write(pending[start:cut])
                active = None
                start = cut
                continue
            if end < 0:
                start = cut
                break
            blobs.append(active.getvalue())
            # Reserve one non-D01 token per blob, in encounter order.
            metadata.write(b'NaN')
            active = None
            start = end + 1
        pending = pending[start:]
    if active is not None:
        raise ValueError("incomplete byte payload")
    metadata.write(pending)
    admit("archive.decode", 8 * metadata.tell(), ordinary=ordinary)

    def payload(_):
        if not blobs:
            raise ValueError("unexpected non-finite number in schedule")
        return blobs.popleft()

    return loads(metadata.getvalue(), parse_constant=payload)


def load_schedule(path, *, ordinary=False):
    from .schedule import Schedule
    size = _block_size("archive.read", 4, ordinary=ordinary)
    with Path(path).open("rb") as source:
        schedule = _read(iter(partial(source.read, size), b""), size, ordinary=ordinary)
    if not isinstance(schedule, Schedule):
        raise ValueError("expected a schedule")
    return schedule
