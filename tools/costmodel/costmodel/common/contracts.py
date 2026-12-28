"""Immutable records, exact units and content keys shared by the offline stages."""
from base64 import b64decode, b64encode
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from fractions import Fraction
from functools import cache, lru_cache
from hashlib import sha256
from itertools import islice
import json
import math
from types import MappingProxyType
from typing import Optional, dataclass_transform

from .units import ratio

SCHEMA = "D01.v1"


def uint64(value):
    return type(value) is int and 0 <= value < 1 << 64


def count(value, name="count"):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return value


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def validate_fields(data, label, required=(), optional=(), *, flags=()):
    if not isinstance(data, Mapping):
        raise ValueError(f"{label} must be an object")
    missing = set(required) - data.keys()
    extra = data.keys() - set(required) - set(optional)
    if extra or missing:
        raise ValueError(f"{label}: missing {sorted(missing)}, unknown {sorted(extra)}")
    for key in flags:
        if key in data and type(data[key]) is not bool:
            raise ValueError(f"{key} must be boolean")


def elements(shape):
    return math.prod(count(size, "dimension") for size in shape)


def sort_key(value):
    """Nulls first, then numeric ids by value, including nested composite ids."""
    if value is None:
        return (0,)
    if isinstance(value, (int, Fraction, float)):
        return (1, value)
    if isinstance(value, str):
        return (2, value)
    if is_dataclass(value):
        return (3, type(value).__qualname__, tuple(sort_key(getattr(value, name)) for name in _fields(type(value))))
    return (4, tuple(map(sort_key, value)))


class FrozenMap(Mapping):
    """Read-only mapping with canonical key order and detached nested values."""
    __slots__ = ("_data",)

    def __init__(self, data):
        frozen = {key: freeze(data[key]) for key in sorted(data, key=sort_key)}
        object.__setattr__(self, "_data", MappingProxyType(frozen))

    def __setattr__(self, name, value):
        raise TypeError("read-only snapshot")

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def _rows(self):
        """Canonical item stream for encoding, including structurally shared maps."""
        return self._data.items()

    def __hash__(self):
        return hash(tuple(self._rows()))

    def __reduce__(self):
        return FrozenMap, (dict(self),)


def _positions(keys):
    return MappingProxyType({key: i for i, key in enumerate(keys)})


_field_positions = lru_cache(maxsize=128)(_positions)


class Fields(FrozenMap):
    """Detach event details while sharing an immutable hash index."""
    __slots__ = ("_values",)

    def __init__(self, data):
        # Python treats False, 0 and signed floating zeros as equal keys.
        # D01 preserves their encodings, including inside composite keys.
        text = all(type(key) is str for key in data)
        names = tuple(sorted(data, key=None if text else sort_key))
        # Resource slots use (rank, engine) or (kind, rank). Exact str/int
        # components cannot collide across different wire encodings.
        shared = text or all(type(k) is tuple and all(type(v) in (str, int) for v in k)
                             for k in names)
        positions = _field_positions if shared else _positions
        object.__setattr__(self, "_data", positions(names))
        object.__setattr__(self, "_values", tuple(freeze(data[key]) for key in names))

    def __getitem__(self, key):
        return self._values[self._data[key]]

    def _rows(self):
        return zip(self._data, self._values)


@cache
def _frozen_type(cls):
    """Classify immutable leaves and snapshot containers once per concrete type."""
    if issubclass(cls, Mapping):
        return None if issubclass(cls, FrozenMap) else FrozenMap
    if issubclass(cls, (tuple, list)):
        return tuple
    if (issubclass(cls, (str, int, Fraction, bytes, type(None)))
            or is_dataclass(cls) and cls.__dataclass_params__.frozen):
        return None
    return cls


def freeze(value):
    kind = _frozen_type(type(value))
    if kind is None:
        return value
    if kind is tuple:
        # Keep immutable launch placements and ownership keys shared between
        # snapshots. Subclasses and containers needing detachment still recurse.
        if type(value) is tuple and all(_frozen_type(type(v)) is None for v in value):
            return value
        return tuple(map(freeze, value))
    if kind is FrozenMap:
        return FrozenMap(value)
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise TypeError(f"unsupported mutable or non-finite value {type(value).__name__}")


_RECORDS = {}


def snapshot_module(cls):
    """Keep the original flat module IDs in versioned snapshots and content keys."""
    module = cls.__module__
    if module.startswith("costmodel."):
        # A class moved to a differently named file may retain its old ID.
        # Only the declaring class owns that override, never its subclasses.
        return vars(cls).get("__snapshot_module__", "costmodel." + module.rsplit(".", 1)[-1])
    return module


@cache
def _record_key(cls):
    return snapshot_module(cls) + "." + cls.__qualname__


@cache
def _fields(cls):
    """Keep declaration order for validation, sorting and serialization."""
    return {f.name: (f.type == int, f.type == Optional[int]) for f in fields(cls)}


class Record:
    """Opt into round-trip decoding, limited to explicitly loaded record types."""
    def __init_subclass__(cls, *, abstract=False):
        if abstract:
            return
        key = _record_key(cls)
        previous = _RECORDS.get(key)
        if previous is not None and previous.__module__ != cls.__module__:
            raise ValueError(f"duplicate snapshot record ID {key}")
        _RECORDS[key] = cls

    def __post_init__(self):
        for name, (required, optional) in _fields(type(self)).items():
            value = getattr(self, name)
            if required or (optional and value is not None):
                count(value, name)
            elif _frozen_type(type(value)) in (tuple, FrozenMap):
                object.__setattr__(self, name, freeze(value))


@dataclass_transform(frozen_default=True, field_specifiers=(field,))
class FrozenRecord(Record, abstract=True):
    """Freeze concrete snapshot records while keeping explicitly decorated extensions valid."""
    def __getstate__(self):
        """Workers receive the snapshot fields. Cached views and verification IDs are process-local."""
        return {name: getattr(self, name) for name in _fields(type(self))}

    def __init_subclass__(cls):
        super().__init_subclass__()
        if FrozenRecord in cls.__bases__:
            dataclass(cls, frozen=True)


class SnapshotView:
    """A compact internal projection with a canonical public wire representation."""
    def snapshot(self):
        raise NotImplementedError


class TupleView(Sequence, SnapshotView):
    """Compare lazily and detach as a tuple for snapshots and worker processes."""
    def __eq__(self, other):
        return (isinstance(other, Sequence) and len(self) == len(other)
                and all(a == b for a, b in zip(self, other)))

    def __hash__(self):
        return hash(self.snapshot())

    def __reduce__(self):
        return tuple, (self.snapshot(),)

    def snapshot(self):
        return tuple(self)


def _encode(value, references=None, intern=True):
    if isinstance(value, SnapshotView):
        value = value.snapshot()
    if type(value) in (int, str, bool, float) or value is None:
        return value
    if isinstance(value, bytes):
        return ["bytes", b64encode(value).decode("ascii")]
    if intern and references and type(value) in references:
        cache = references[type(value)]
        if id(value) not in cache:
            payload = _json(_encode(value, references, False)).encode()
            cache[id(value)] = ["ref", sha256(payload).hexdigest()]
        return cache[id(value)]
    if isinstance(value, FrozenMap):
        return ["map", [[_encode(k, references), _encode(v, references)] for k, v in value._rows()]]
    if is_dataclass(value):
        key = _record_key(type(value))
        return ["record", key, [[name, _encode(getattr(value, name), references)] for name in _fields(type(value))]]
    if isinstance(value, Mapping):
        return ["map", [[_encode(k, references), _encode(value[k], references)] for k in sorted(value, key=sort_key)]]
    if isinstance(value, (tuple, list)):
        return ["list", [_encode(v, references) for v in value]]
    if isinstance(value, Fraction):
        return ["rational", value.numerator, value.denominator]
    return value


def _decode(value):
    if isinstance(value, bytes):
        # A streamed ["bytes", "..."] can also be a map entry or two strings.
        return b64encode(value).decode("ascii")
    if not isinstance(value, list):
        if isinstance(value, dict) or isinstance(value, float) and not math.isfinite(value):
            raise ValueError("invalid snapshot scalar")
        return value
    tag = value[0] if value else None
    if len(value) != (3 if tag in ("record", "rational") else 2):
        raise ValueError("invalid snapshot tag length")
    data = value[-1]
    if tag == "bytes":
        if isinstance(data, bytes):
            return data
        check(isinstance(data, str), "invalid snapshot bytes")
        raw = b64decode(data, validate=True)
        if _encode(raw) != value:
            raise ValueError("noncanonical bytes")
        return raw
    if tag == "rational":
        check(type(value[1]) is int and type(data) is int and data > 0, "invalid snapshot fraction")
        return Fraction(value[1], value[2])
    check(isinstance(data, list), "invalid snapshot rows")
    if tag == "list":
        return tuple(map(_decode, data))
    if tag in ("map", "record"):
        result = {}
        for pair in data:
            check(isinstance(pair, list) and len(pair) == 2, "invalid snapshot entry")
            key = _decode(pair[0]) if tag == "map" else pair[0]
            check(key not in result, "duplicate snapshot key")
            result[key] = _decode(pair[1])
        return FrozenMap(result) if tag == "map" else _RECORDS[value[1]](**result)
    raise ValueError(f"unknown snapshot tag {tag!r}")


def dumps(value):
    return _json(_encode(value))


def value_key(value):
    """Match declared values by D01 type, including components of composite choices."""
    if type(value) in (int, str, bool, type(None)):
        return type(value), value
    return dumps(value)


def _compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _json(encoded):
    return _compact_json([SCHEMA, encoded])


def record_digest(value):
    """Feed the D01 record in field order, bounding temporary index pages."""
    result = sha256()

    def write(item):
        result.update(_compact_json(item).encode())

    result.update(b'[')
    write(SCHEMA)
    result.update(b',["record",')
    write(_record_key(type(value)))
    result.update(b',[')
    for i, name in enumerate(_fields(type(value))):
        result.update(b',[' if i else b'[')
        write(name)
        result.update(b',')
        field = getattr(value, name)
        if isinstance(field, tuple) and len(field) > 256:
            result.update(b'["list",[')
            for start in range(0, len(field), 256):
                if start:
                    result.update(b',')
                write_page = [_encode(value) for value in field[start:start+256]]
                result.update(_compact_json(write_page)[1:-1].encode())
            result.update(b']]')
        elif isinstance(field, FrozenMap) and len(field) > 256:
            result.update(b'["map",[')
            rows = iter(field._rows())
            for start in range(0, len(field), 256):
                if start:
                    result.update(b',')
                page = [[_encode(k), _encode(v)] for k, v in islice(rows, 256)]
                result.update(_compact_json(page)[1:-1].encode())
            result.update(b']]')
        else:
            write(_encode(field))
        result.update(b']')
    result.update(b']]]')
    return result.hexdigest()


def journal_digest(changes, shared):
    """Bound peak memory and encode frequent immutable records by content."""
    references = {kind: {} for kind in shared}
    pages = []
    for i in range(0, len(changes), 256):
        # Cache hits save encoding work only. The digest always hashes the
        # referenced content, so entries may expire between canonical pages.
        # Detached decoded pages cannot lend Python object ids into the next page.
        if i and (i % 65536 == 0 or isinstance(changes, SnapshotView)):
            for cache in references.values():
                cache.clear()
        page = _encode(changes[i:i+256], references)
        pages.append(sha256(_json(page).encode()).hexdigest())
        del page
    return tuple(pages)


def loads(text, *, parse_constant=None):
    record = json.loads(text, parse_constant=parse_constant)
    check(isinstance(record, list) and len(record) == 2, "invalid snapshot envelope")
    schema, data = record
    if schema != SCHEMA:
        raise ValueError(f"unknown record schema {schema}")
    return _decode(data)


def legacy_record_digest(record, added):
    """Restore D01 bytes from before an absent optional field joined this record."""
    require(getattr(record, added) is None, "recompile", added)
    encoded = _encode(record)
    encoded[2] = [pair for pair in encoded[2] if pair[0] != added]
    return sha256(_json(encoded).encode()).hexdigest()


def digest(value):
    return sha256(dumps(value).encode()).hexdigest()


def readiness(record):
    return "PENDING" if record.gaps else "READY"


class Failure(FrozenRecord):
    status: str
    reason: str
    location: str
    work: object = None
    lower: object = None
    upper: object = None
    actual: object = None
    required: object = None
    causes: tuple = ()

    def __post_init__(self):
        for name in ("work", "lower", "upper", "actual", "required", "causes"):
            object.__setattr__(self, name, freeze(getattr(self, name)))


class Incompatible(ValueError):
    def __init__(self, reason, location, actual=None, required=None, pending=False):
        status = "PENDING" if pending else "REJECTED"
        self.failure = Failure(status, reason, str(location), actual=actual, required=required)
        super().__init__(str(self.failure))


def require(condition, reason, location, actual=None, required=None, *, pending=False):
    if not condition:
        raise Incompatible(reason, location, actual, required, pending=pending)


class InputError(ValueError):
    def __init__(self, reason, location, actual=None, required=None, work=None):
        self.failure = Failure("INVALID_INPUT", reason, location, work=work,
                               actual=actual, required=required)
        super().__init__(f"{location}: {reason}, requires {required!r}, got {actual!r}")


def validate(valid, reason, path, actual=None, required=None):
    """Report a schema violation at the original input path."""
    if not valid:
        raise InputError(reason, path, actual, required)


def validate_count(value, path, minimum=0, required=None):
    if type(value) is not int or value < minimum:
        raise InputError("range", path, value, required or f"integer >= {minimum}")
    return value


def check(valid, reason):
    """Primitive option validators expose ValueError to callers outside the task API."""
    if not valid:
        raise ValueError(reason)


class Interval(FrozenRecord):
    start: int
    stop: int

    def __post_init__(self):
        if count(self.stop) < count(self.start):
            raise ValueError("reversed interval")

    def __contains__(self, value):
        return self.start <= value < self.stop

    def __len__(self):
        return self.stop - self.start


class NodeId(FrozenRecord):
    index: int

    def __post_init__(self):
        count(self.index, "node")


class ValueId(FrozenRecord):
    node: NodeId
    port: str
    index: Optional[int] = None


class ValueVersion(FrozenRecord):
    value: ValueId
    positions: tuple
    attempt: int
    parameter_version: int
    route: str
    random_state: str
    dtype: str
    sequence: Optional[int] = None
    cycle: Optional[int] = None


class ShardId(FrozenRecord):
    version: ValueVersion
    indices: tuple
    layout: str
    rank: int
    replicas: tuple
    reduction: str
    ordinal: int = 0


class MaterializationId(FrozenRecord):
    shard: ShardId
    domain: str
    purpose: str
    ordinal: int = 0


class StorageId(FrozenRecord):
    device: int
    domain: str
    ordinal: int


class AllocationId(FrozenRecord):
    device: int
    domain: str
    pool: str
    segment: int
    block: int
    generation: int


class MessageKey(FrozenRecord):
    group: tuple
    update: int
    microbatch: int
    stage: str
    call: int
    round: int
    channel: int
    source: int
    destination: int
    kind: str
    block: int


class InstructionId(FrozenRecord):
    rank: int
    stage: str
    layer: Optional[int]
    operation: str
    call: int
    block: Optional[int]
    purpose: str


class ExecutionId(FrozenRecord):
    config: str
    sequence: int
    cycle: int
    attempt: int
    microbatch: Optional[int]
    instruction: InstructionId


class SignalId(FrozenRecord):
    instruction: InstructionId
    result: str
    block: Optional[int]
    phase: str
    execution: Optional[ExecutionId] = None

    def __post_init__(self):
        super().__post_init__()
        if self.execution is not None and self.execution.instruction != self.instruction:
            raise ValueError("signal and execution must identify the same instruction")


class Due(FrozenRecord):
    execution: ExecutionId
    revision: int
    time_ns: int
    stage: int = 0


class SnapshotKeys(FrozenRecord):
    comparison: str
    prediction: str
    formal: str


# Quantities use {"value": x, "unit": u}. Normalized tags retain dimensions.
_UNITS = {"Gb/s": ("B/ns", Fraction(1, 8)), "GB/s": ("B/ns", 1), "B/ns": ("B/ns", 1),
          "MiB": ("B", 2**20), "GiB": ("B", 2**30), "B": ("B", 1),
          "ns": ("ns", 1), "us": ("ns", 1000), "µs": ("ns", 1000)}


def normalize(value):
    if isinstance(value, Mapping):
        if value.keys() == {"unit", "value"} and value["unit"] in _UNITS:
            unit, multiplier = _UNITS[value["unit"]]
            amount = ratio(value["value"]) * multiplier
            validate(amount >= 0 and (unit != "B" or amount.denominator == 1),
                     "quantity", unit, value, "nonnegative, integral bytes")
            return {"unit": unit, "value": int(amount) if amount.denominator == 1 else amount}
        return {k: normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(map(normalize, value))
    return value


class Snapshot(FrozenRecord):
    task: Mapping
    workload: object
    hardware: Mapping
    implementation: Mapping
    conditions: Mapping
    source: str = "synthetic"
    constraints: Optional[Mapping] = None

    def __post_init__(self):
        for name in ("length", "global_batch", "precision", "optimizer", "model", "loss"):
            validate(self.task.get(name) is not None, "missing", "task." + name, None, "required")
        for name in ("length", "global_batch"):
            validate_count(self.task[name], "task." + name, 1, "positive integer")
        devices = self.hardware.get("devices")
        validate(devices, "missing", "hardware.devices", devices, "device ids")
        validate(len(set(devices)) == len(devices), "duplicate", "hardware.devices", devices, "unique device ids")
        if hasattr(self.workload, "length") and self.workload.length != self.task["length"]:
            raise InputError("length", "task.length", self.task["length"], self.workload.length)
        if hasattr(self.workload, "sequences"):
            for s, seq in enumerate(self.workload.sequences):
                for t, update in enumerate(seq.updates):
                    if len(update.packs) != self.task["global_batch"]:
                        raise InputError("batch", f"workload.sequences[{s}].updates[{t}].packs",
                                         len(update.packs), self.task["global_batch"])
        conditions = dict(self.conditions)
        limits = dict.fromkeys(("events", "resident", "host_bytes", "time_ns"))
        supplied = conditions.get("limits", {})
        validate_fields(supplied, "conditions.limits", optional=limits)
        limits.update(supplied)
        for name, value in limits.items():
            if value is not None:
                validate(uint64(value), "range", "conditions.limits." + name, value, "unsigned 64-bit integer")
        conditions["limits"] = limits
        conditions["simulation"] = {"stable_cycles": 3, "timed_cycles": 3, "cycle_cap": 30,
                                    "spread": Fraction(1, 100), **conditions.get("simulation", {})}
        for name in ("calibration", "acceptance", "coverage"):
            conditions.setdefault(name, None)
        object.__setattr__(self, "conditions", conditions)
        object.__setattr__(self, "constraints", {"reserve_bytes": 0, **(self.constraints or {})})
        validate_count(self.constraints["reserve_bytes"], "constraints.reserve_bytes", required="nonnegative integer")
        for name in _fields(type(self)):
            object.__setattr__(self, name, freeze(normalize(getattr(self, name))))

    @property
    def formal_inputs_ready(self):
        """Necessary provenance and version fields only. Q decisions belong to validation."""
        acceptance = self.conditions["acceptance"]
        return (self.source != "synthetic" and getattr(self.workload, "source", None) != "synthetic"
                and isinstance(acceptance, Mapping) and acceptance.get("version") is not None
                and acceptance.get("scope") is not None and self.conditions["calibration"] is not None)

    @property
    def row_block(self):
        # Placement is fixed at preparation and checked against every candidate.
        placement = self.task.get("placement")
        return isinstance(placement, Mapping) and "row_block" in placement

    @property
    def keys(self):
        return self._keys("D05.v8" if self.row_block else "D05.v7")

    def _keys(self, version):
        comparison = digest((self.task, self.workload, self.hardware["devices"], self.source))
        run = {k: v for k, v in self.conditions.items() if k not in ("coverage", "acceptance")}
        prediction = digest((comparison, self.hardware, self.implementation, run, self.constraints, version))
        formal = digest((prediction, self.conditions["acceptance"], self.constraints))
        return SnapshotKeys(comparison, prediction, formal)
