"""Immutable records, exact units and content keys shared by the offline stages."""
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
import math
from types import MappingProxyType
from typing import Optional

from .units import ratio

SCHEMA = "D01.v1"


def count(value, name="count"):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return value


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
        return (3, type(value).__qualname__, tuple(sort_key(getattr(value, f.name)) for f in _fields(type(value))))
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

    def __hash__(self):
        return hash(tuple(self.items()))

    def __reduce__(self):
        return FrozenMap, (dict(self),)


def freeze(value):
    if isinstance(value, FrozenMap):
        return value
    if isinstance(value, Mapping):
        return FrozenMap(value)
    if isinstance(value, (list, tuple)):
        return tuple(map(freeze, value))
    if isinstance(value, (str, bool, int, Fraction, type(None))):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if is_dataclass(value) and value.__dataclass_params__.frozen:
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


@lru_cache(None)
def _record_key(cls):
    return snapshot_module(cls) + "." + cls.__qualname__


_fields = lru_cache(None)(fields)


class Record:
    """Opt into round-trip decoding, limited to explicitly loaded record types."""
    def __init_subclass__(cls):
        key = _record_key(cls)
        previous = _RECORDS.get(key)
        if previous is not None and previous.__module__ != cls.__module__:
            raise ValueError(f"duplicate snapshot record ID {key}")
        _RECORDS[key] = cls

    def __post_init__(self):
        for f in _fields(type(self)):
            value = getattr(self, f.name)
            if f.type == int or (f.type == Optional[int] and value is not None):
                count(value, f.name)
            if isinstance(value, (list, tuple, Mapping)):
                object.__setattr__(self, f.name, freeze(value))


def _encode(value, references=None):
    if type(value) in (int, str, bool, float) or value is None:
        return value
    if references and type(value) in references:
        cache = references[type(value)]
        if id(value) not in cache:
            cache[id(value)] = ["ref", digest(value)]
        return cache[id(value)]
    if isinstance(value, FrozenMap):
        return ["map", [[_encode(k, references), _encode(v, references)] for k, v in value._data.items()]]
    if is_dataclass(value):
        key = _record_key(type(value))
        return ["record", key, [[f.name, _encode(getattr(value, f.name), references)] for f in _fields(type(value))]]
    if isinstance(value, Mapping):
        return ["map", [[_encode(k, references), _encode(value[k], references)] for k in sorted(value, key=sort_key)]]
    if isinstance(value, (tuple, list)):
        return ["list", [_encode(v, references) for v in value]]
    if isinstance(value, Fraction):
        return ["rational", value.numerator, value.denominator]
    return value


def _decode(value):
    if not isinstance(value, list):
        return value
    tag = value[0]
    if tag == "rational":
        return Fraction(value[1], value[2])
    if tag == "list":
        return tuple(map(_decode, value[1]))
    if tag == "map":
        return FrozenMap({_decode(k): _decode(v) for k, v in value[1]})
    if tag == "record":
        return _RECORDS[value[1]](**{k: _decode(v) for k, v in value[2]})
    raise ValueError(f"unknown snapshot tag {tag!r}")


def dumps(value):
    return _json(_encode(value))


def _json(encoded):
    return json.dumps([SCHEMA, encoded], ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def journal_digest(changes, shared):
    """Bound peak memory and encode frequent immutable records by content."""
    references = {kind: {} for kind in shared}
    pages = []
    for i in range(0, len(changes), 256):
        page = _encode(changes[i:i+256], references)
        pages.append(sha256(_json(page).encode()).hexdigest())
    return tuple(pages)


def loads(text):
    schema, data = json.loads(text)
    if schema != SCHEMA:
        raise ValueError(f"unknown record schema {schema}")
    return _decode(data)


def digest(value):
    return sha256(dumps(value).encode()).hexdigest()


def readiness(record):
    return "PENDING" if record.gaps else "READY"


@dataclass(frozen=True)
class Failure(Record):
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


def require(condition, reason, location, actual=None, required=None):
    if not condition:
        raise Incompatible(reason, location, actual, required)


class InputError(ValueError):
    def __init__(self, reason, location, actual=None, required=None, work=None):
        self.failure = Failure("INVALID_INPUT", reason, location, work=work,
                               actual=actual, required=required)
        super().__init__(f"{location}: {reason}, requires {required!r}, got {actual!r}")


@dataclass(frozen=True)
class Interval(Record):
    start: int
    stop: int

    def __post_init__(self):
        if count(self.stop) < count(self.start):
            raise ValueError("reversed interval")

    def __contains__(self, value):
        return self.start <= value < self.stop

    def __len__(self):
        return self.stop - self.start


@dataclass(frozen=True)
class NodeId(Record):
    index: int

    def __post_init__(self):
        count(self.index, "node")


@dataclass(frozen=True)
class ValueId(Record):
    node: NodeId
    port: str
    index: Optional[int] = None


@dataclass(frozen=True)
class ValueVersion(Record):
    value: ValueId
    positions: tuple
    attempt: int
    parameter_version: int
    route: str
    random_state: str
    dtype: str
    sequence: Optional[int] = None
    cycle: Optional[int] = None


@dataclass(frozen=True)
class ShardId(Record):
    version: ValueVersion
    indices: tuple
    layout: str
    rank: int
    replicas: tuple
    reduction: str
    ordinal: int = 0


@dataclass(frozen=True)
class MaterializationId(Record):
    shard: ShardId
    domain: str
    purpose: str
    ordinal: int = 0


@dataclass(frozen=True)
class StorageId(Record):
    device: int
    domain: str
    ordinal: int


@dataclass(frozen=True)
class AllocationId(Record):
    device: int
    domain: str
    pool: str
    segment: int
    block: int
    generation: int


@dataclass(frozen=True)
class MessageKey(Record):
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


@dataclass(frozen=True)
class InstructionId(Record):
    rank: int
    stage: str
    layer: Optional[int]
    operation: str
    call: int
    block: Optional[int]
    purpose: str


@dataclass(frozen=True)
class ExecutionId(Record):
    config: str
    sequence: int
    cycle: int
    attempt: int
    microbatch: Optional[int]
    instruction: InstructionId


@dataclass(frozen=True)
class SignalId(Record):
    instruction: InstructionId
    result: str
    block: Optional[int]
    phase: str
    execution: Optional[ExecutionId] = None

    def __post_init__(self):
        super().__post_init__()
        if self.execution is not None and self.execution.instruction != self.instruction:
            raise ValueError("signal and execution must identify the same instruction")


@dataclass(frozen=True)
class Due(Record):
    execution: ExecutionId
    revision: int
    time_ns: int
    stage: int = 0


@dataclass(frozen=True)
class SnapshotKeys(Record):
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
            if amount < 0 or (unit == "B" and amount.denominator != 1):
                raise InputError("quantity", unit, value, "nonnegative, integral bytes")
            return {"unit": unit, "value": int(amount) if amount.denominator == 1 else amount}
        return {k: normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(map(normalize, value))
    return value


@dataclass(frozen=True)
class Snapshot(Record):
    task: Mapping
    workload: object
    hardware: Mapping
    implementation: Mapping
    conditions: Mapping
    source: str = "synthetic"
    constraints: Optional[Mapping] = None

    def __post_init__(self):
        for name in ("length", "global_batch", "precision", "optimizer", "model", "loss"):
            if self.task.get(name) is None:
                raise InputError("missing", "task." + name, None, "required")
        for name in ("length", "global_batch"):
            if type(self.task[name]) is not int or self.task[name] < 1:
                raise InputError("range", "task." + name, self.task[name], "positive integer")
        devices = self.hardware.get("devices")
        if not devices:
            raise InputError("missing", "hardware.devices", devices, "device ids")
        if len(set(devices)) != len(devices):
            raise InputError("duplicate", "hardware.devices", devices, "unique device ids")
        if hasattr(self.workload, "length") and self.workload.length != self.task["length"]:
            raise InputError("length", "task.length", self.task["length"], self.workload.length)
        if hasattr(self.workload, "sequences"):
            for s, seq in enumerate(self.workload.sequences):
                for t, update in enumerate(seq.updates):
                    if len(update.packs) != self.task["global_batch"]:
                        raise InputError("batch", f"workload.sequences[{s}].updates[{t}].packs",
                                         len(update.packs), self.task["global_batch"])
        conditions = dict(self.conditions)
        limits = {"events": None, "resident": None, "host_bytes": None, "time_ns": None,
                  **conditions.get("limits", {})}
        for name, value in limits.items():
            if value is not None and (type(value) is not int or value < 0):
                raise InputError("range", "conditions.limits." + name, value, "nonnegative integer")
        conditions["limits"] = limits
        conditions["simulation"] = {"stable_cycles": 3, "timed_cycles": 3, "cycle_cap": 30,
                                    "spread": Fraction(1, 100), **conditions.get("simulation", {})}
        for name in ("calibration", "acceptance", "coverage"):
            conditions.setdefault(name, None)
        object.__setattr__(self, "conditions", conditions)
        object.__setattr__(self, "constraints", {"reserve_bytes": 0, **(self.constraints or {})})
        reserve = self.constraints["reserve_bytes"]
        if type(reserve) is not int or reserve < 0:
            raise InputError("range", "constraints.reserve_bytes", reserve, "nonnegative integer")
        for f in _fields(type(self)):
            object.__setattr__(self, f.name, freeze(normalize(getattr(self, f.name))))

    @property
    def formal_inputs_ready(self):
        """Necessary provenance and version fields only. Q decisions belong to validation."""
        acceptance = self.conditions["acceptance"]
        return (self.source != "synthetic" and getattr(self.workload, "source", None) != "synthetic"
                and isinstance(acceptance, Mapping) and acceptance.get("version") is not None
                and acceptance.get("scope") is not None and self.conditions["calibration"] is not None)

    @property
    def keys(self):
        comparison = digest((self.task, self.workload, self.hardware["devices"], self.source))
        run = {k: v for k, v in self.conditions.items() if k not in ("coverage", "acceptance")}
        # A uniform reserve affects admissibility only. All other constraints
        # conservatively invalidate a prediction if they may affect execution.
        operative = {k: v for k, v in self.constraints.items() if k != "reserve_bytes"}
        prediction = digest((comparison, self.hardware, self.implementation, run, operative))
        formal = digest((prediction, self.conditions["acceptance"], self.constraints))
        return SnapshotKeys(comparison, prediction, formal)
