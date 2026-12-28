"""D01 schedule snapshots. Never build a base64 string the size of the graph."""
from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..common.contracts import (SCHEMA, FrozenMap, Record, SnapshotView, _compact_json, _decode,
                                _encode, _fields, _record_key)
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
                yield b'[' + _compact_json(_encode(key)).encode() + b','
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


def _save(path, value, *, ordinary=False):
    path = Path(path)
    size = _block_size("archive.write", 3, ordinary=ordinary)
    state = sha256()
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as stream:
        for block in _wire(value, size):
            stream.write(block)
            state.update(block)
        stream.close()
        # Link only a complete lock. Protect an existing prefix on a retry.
        path.hardlink_to(stream.name)
    return state.hexdigest()


def _decode_block(data, final):
    if not final and b'=' in data:
        raise ValueError("early padding in schedule")
    result = b64decode(data, validate=True)
    if final and b64encode(result) != data:
        raise ValueError("noncanonical bytes")
    return result


def _read(stream, size, *, ordinary=False):
    """Remove canonical byte payloads before parsing the smaller record tree."""
    metadata = BytesIO()
    blobs = []
    pending = b""
    active = None
    while chunk := stream.read(size):
        admit("archive.block", 4 * size, ordinary=ordinary)
        pending += chunk
        while pending:
            if active is None:
                pos = pending.find(BLOB)
                if pos < 0:
                    # Keep a possible partial match spanning the next read.
                    cut = max(0, len(pending)-len(BLOB)+1)
                    metadata.write(pending[:cut])
                    pending = pending[cut:]
                    break
                metadata.write(pending[:pos] + BLOB[:-1] + str(len(blobs)).encode())
                pending = pending[pos+len(BLOB):]
                active = BytesIO()
            end = pending.find(b'"')
            if end < 0:
                cut = max(0, (len(pending)-1)//4*4)
                active.write(_decode_block(pending[:cut], False))
                pending = pending[cut:]
                break
            active.write(_decode_block(pending[:end], True))
            blobs.append(active.getvalue())
            active = None
            pending = pending[end+1:]
    if active is not None:
        raise ValueError("incomplete byte payload")
    metadata.write(pending)
    admit("archive.decode", 8 * metadata.tell(), ordinary=ordinary)
    schema, tree = json.loads(metadata.getvalue())
    if schema != SCHEMA:
        raise ValueError(f"unknown record schema {schema}")
    return _decode(_restore_blobs(tree, blobs))


def _restore_blobs(node, blobs):
    # Keeping the recursive visitor at module scope lets the blob table die
    # with the decoder, even when cyclic GC has not run between schedules.
    if not isinstance(node, list):
        return node
    tag = node[0]
    if tag == "bytes" and type(node[1]) is int:
        return blobs[node[1]]
    if tag == "record":
        for pair in node[2]:
            pair[1] = _restore_blobs(pair[1], blobs)
    elif tag == "map":
        for pair in node[1]:
            pair[:] = [_restore_blobs(item, blobs) for item in pair]
    elif tag == "list":
        node[1][:] = [_restore_blobs(item, blobs) for item in node[1]]
    return node


def load_schedule(path, *, ordinary=False):
    from .schedule import Schedule
    size = _block_size("archive.read", 4, ordinary=ordinary)
    with Path(path).open("rb") as source:
        schedule = _read(source, size, ordinary=ordinary)
    if not isinstance(schedule, Schedule):
        raise ValueError("expected a schedule")
    return schedule
