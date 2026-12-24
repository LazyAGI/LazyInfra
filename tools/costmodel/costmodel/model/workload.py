"""Freeze complete update attempts before any placement or schedule decision."""
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional

from ..common.contracts import Failure, InputError, Record, digest, freeze
from ..common.units import ratio
from .routing import build_routes


def _integer(value, path, minimum=0):
    if type(value) is not int or value < minimum:
        raise InputError("range", path, value, f"integer >= {minimum}")
    return value


@dataclass(frozen=True)
class Image(Record):
    grid: tuple
    positions: tuple
    merge: tuple


@dataclass(frozen=True)
class Pack(Record):
    sample: object
    capacity: int
    documents: tuple
    valid: tuple
    labels: tuple
    images: tuple

    @property
    def denominator(self):
        return sum((weight for _, _, weight in self.labels), Fraction(0))

    def groups(self, ratio):
        """Number of complete compression groups per document (no cross-pack carry)."""
        _integer(ratio, "ratio", 1)
        return tuple((end - start) // ratio for start, end in self.documents)

    def offsets(self):
        doc = 0
        for offset in self.valid:
            while offset >= self.documents[doc][1]:
                doc += 1
            yield doc, offset - self.documents[doc][0]


@dataclass(frozen=True)
class Update(Record):
    attempt: int
    packs: tuple
    positions: tuple
    denominator: Fraction
    routes: Mapping
    overflow: bool

    @property
    def tokens(self):
        return len(self.positions)


@dataclass(frozen=True)
class Sequence(Record):
    updates: tuple
    weight: int = 1
    pressure: bool = False
    prefix: int = 0

    def at(self, global_attempt):
        return self.updates[_integer(global_attempt, "attempt") % len(self.updates)]


@dataclass(frozen=True)
class Lag(Record):
    lag: int
    refresh: int
    migration_bytes: int

    def source(self, step):
        available = _integer(step, "step") - self.lag
        return None if available < 0 else available - available % self.refresh


@dataclass(frozen=True)
class RandomKey(Record):
    sequence: int
    attempt: int
    layer: int
    operator: str
    purpose: str
    draw: int
    element: int
    position: Optional[tuple] = None
    parameter: Optional[str] = None

    def __post_init__(self):
        super().__post_init__()
        if (self.position is None) == (self.parameter is None):
            raise InputError("draw_source", "random", None, "exactly one position or parameter")
        if self.position is not None and (len(self.position) != 5 or
                                          self.position[:2] != (self.sequence, self.attempt)):
            raise InputError("position", "random.position", self.position, "same sequence and attempt")


@dataclass(frozen=True)
class Workload(Record):
    length: int
    sequences: tuple
    seed: int
    sparse: Mapping
    statistics: Optional[Lag]
    source: str
    capacity_gap: Optional[Failure]
    draws: tuple

    @property
    def tokens(self):
        return sum(u.tokens for seq in self.sequences for u in seq.updates)

    @property
    def fingerprint(self):
        return digest(self)

    def visible(self, position, ratio, window=128, layer=0):
        """Document-local ids. Sliding-window and compressed indices are separate."""
        s, t, p, d, i = position
        pack = self.sequences[s].updates[t].packs[p]
        start, end = pack.documents[d]
        valid = set(pack.valid)
        if i < 0 or start + i >= end or start + i not in valid:
            raise InputError("query", "position", position, "valid input")
        sliding = tuple(j for j in range(max(0, i + 1 - _integer(window, "window")), i + 1)
                        if start + j in valid)
        if ratio is None:
            return sliding, ()
        _integer(ratio, "ratio", 1)
        access = self.sparse.get("entries", {}).get(position, {}).get(layer, {})
        candidates = access.get("indices")
        blocks = access.get("blocks")
        if candidates is None and blocks is not None:
            candidates = tuple(8 * block + slot for block in blocks for slot in range(8))
        if candidates is None:
            return sliding, None
        allowed = None if blocks is None else set(blocks)
        compressed = tuple(j for j in candidates if 0 <= j < (i + 1) // ratio
                           and (allowed is None or j // 8 in allowed)
                           and all(start + j * ratio + k in valid for k in range(ratio)))
        return sliding, compressed


def _image(raw, valid, occupied, path):
    grid = tuple(raw.get("grid", ()))
    if len(grid) != 2 or any(type(size) is not int or size <= 0 for size in grid):
        raise InputError("grid", path, grid, "positive patch grid")
    height, width = grid
    if "merge" in raw:
        merge = tuple(tuple(group) for group in raw["merge"])
        patches = [i for group in merge for i in group]
        if (not all(merge) or any(type(i) is not int for i in patches)
                or sorted(patches) != list(range(height * width))):
            raise InputError("merge", path, merge, "each patch once")
    else:
        if height % 3 or width % 3:
            raise InputError("merge", path, grid, "explicit merge or grid divisible by 3")
        merge = tuple(tuple((r + i) * width + c + j for i in range(3) for j in range(3))
                      for r in range(0, height, 3) for c in range(0, width, 3))
    positions = tuple(raw.get("positions", ()))
    if len(positions) != len(merge):
        raise InputError("image_count", path, len(positions), len(merge))
    for pos in positions:
        if type(pos) is not int or pos not in valid or pos in occupied:
            raise InputError("image_position", path, pos, "distinct valid position")
        occupied.add(pos)
    return Image(grid, positions, merge)


def _pack(raw, length, path):
    capacity = _integer(raw.get("capacity"), path + ".capacity")
    if capacity > length:
        raise InputError("capacity", path, capacity, length)
    documents = []
    previous = 0
    for d, pair in enumerate(raw.get("documents", ())):
        loc = f"{path}.documents[{d}]"
        if len(pair) != 2 or any(type(v) is not int for v in pair):
            raise InputError("interval", loc, pair, "integer pair")
        start, stop = pair
        if not 0 <= start <= stop <= capacity:
            raise InputError("interval", loc, pair, f"0 <= start <= stop <= {capacity}")
        if start < previous:
            raise InputError("overlap", loc, pair, f"start >= {previous}")
        previous = stop
        documents.append((start, stop))
    covered = tuple(i for start, end in documents for i in range(start, end))
    valid = tuple(raw.get("valid", covered))
    if (any(type(i) is not int for i in valid) or tuple(sorted(set(valid))) != valid
            or not set(valid).issubset(covered)):
        raise InputError("position_order", path + ".valid", valid, "unique ordered document indices")
    valid_set = set(valid)
    labels = []
    seen = set()
    for i, item in enumerate(raw.get("labels", ())):
        loc = f"{path}.labels[{i}]"
        if len(item) != 3:
            raise InputError("invalid_label", loc, item, "offset, label, weight")
        offset, label, weight = item
        if type(offset) is not int or offset not in valid_set or offset in seen or label is None:
            raise InputError("invalid_label", loc, item, "one label per valid input")
        try:
            weight = ratio(weight)
        except (ValueError, ZeroDivisionError):
            raise InputError("weight", loc, item, "finite rational") from None
        if weight < 0:
            raise InputError("weight", loc, weight, "nonnegative")
        labels.append((offset, label, weight))
        seen.add(offset)
    occupied = set()
    images = tuple(_image(image, valid_set, occupied, f"{path}.images[{i}]")
                   for i, image in enumerate(raw.get("images", ())))
    return Pack(raw.get("sample"), capacity, tuple(documents), valid, tuple(labels), images)


def _lag(raw):
    if raw is None:
        return None
    lag = raw.get("lag")
    if type(lag) is not int or lag < 1:
        raise InputError("lag", "statistics.lag", lag, "at least one previous attempt")
    return Lag(lag, _integer(raw.get("refresh"), "statistics.refresh", 1),
               _integer(raw.get("migration_bytes"), "statistics.migration_bytes"))


def _sparse(raw, positions):
    if "entries" in raw and "mean" in raw:
        raise InputError("sparse_conflict", "sparse", None, "entries or mean")
    for position, by_layer in raw.get("entries", {}).items():
        if position not in positions:
            raise InputError("position", "sparse.entries", position, "valid logical position")
        for layer, entry in by_layer.items():
            _integer(layer, "sparse.layer")
            for name in ("indices", "blocks", "rows"):
                for index in entry.get(name, ()):
                    _integer(index, "sparse." + name)
    if "mean" in raw:
        return Failure("PENDING", "mean_only", "sparse", work={"tokens": len(positions)},
                       required="joint distribution or exact accesses for skewed capacity")
    return None


def _overrides(load, available):
    result = {}
    for i, rule in enumerate(load.get("overrides", ())):
        path = f"overrides[{i}]"
        first = _integer(rule.get("start", 0), path + ".start")
        length = _integer(rule.get("duration", 1), path + ".duration", 1)
        keys = {(s, t, l) for s, t, l in available if first <= t < first + length
                and ("sequence" not in rule or rule["sequence"] == s)
                and ("layers" not in rule or l in rule["layers"])}
        if not keys or keys.intersection(result):
            raise InputError("override", path, rule, "existing disjoint sequence/step/layer ranges")
        for key in keys:
            result[key] = rule["routing"]
    return result


class WorkloadBuilder:
    @staticmethod
    def freeze(load):
        length = _integer(load.get("length"), "length", 1)
        seed = _integer(load.get("seed", 0), "seed")
        stats = _lag(load.get("statistics"))
        layers = tuple(load.get("layers", (0,)))
        if any(type(i) is not int or i < 0 for i in layers) or len(set(layers)) != len(layers):
            raise InputError("layers", "layers", layers, "distinct nonnegative layer ids")
        sequences = load.get("sequences", ())
        if not sequences:
            raise InputError("missing", "sequences", sequences, "nonempty replay sequences")
        requests = {}
        packs_by_step = {}
        positions = {}
        all_positions = set()
        for s, seq in enumerate(sequences):
            if not seq.get("updates"):
                raise InputError("missing", f"sequences[{s}].updates", None, "nonempty period")
            for t, raw in enumerate(seq["updates"]):
                path = f"sequences[{s}].updates[{t}]"
                packs = tuple(_pack(p, length, f"{path}.packs[{i}]")
                              for i, p in enumerate(raw.get("packs", ())))
                keys = tuple((s, t, p, d, i) for p, pack in enumerate(packs) for d, i in pack.offsets())
                denominator = sum((p.denominator for p in packs), Fraction(0))
                if denominator <= 0:
                    raise InputError("zero_denominator", path + ".labels", denominator, "> 0",
                                     work={"tokens": len(keys)})
                if type(raw.get("overflow", False)) is not bool:
                    raise InputError("overflow", path + ".overflow", raw["overflow"], "boolean")
                packs_by_step[s, t] = packs, denominator
                positions[s, t] = keys
                all_positions.update(keys)
                for layer in layers:
                    requests[s, t, layer] = keys
        if len(all_positions) != sum(map(len, positions.values())):
            raise InputError("duplicate", "positions", None, "unique five-part keys")
        if "tokens" in load and len(all_positions) != load["tokens"]:
            raise InputError("tokens", "tokens", load["tokens"], len(all_positions))

        # One call for all sequences and layers preserves joint correlations.
        generated = load["generator"](freeze(requests), seed) if "generator" in load else {}
        overrides = _overrides(load, requests)
        joint = generated.get("routes")
        if joint is not None and (set(joint) != set(requests) or overrides or "routing" in load):
            raise InputError("joint_coverage", "generator.routes", None, "all routing keys exactly once")
        if "sparse" in generated and "sparse" in load:
            raise InputError("sparse_conflict", "sparse", None, "one source")
        sparse = generated.get("sparse", load.get("sparse", {}))
        gap = _sparse(sparse, all_positions)
        frozen = []
        for s, seq in enumerate(sequences):
            updates = []
            for t, raw in enumerate(seq["updates"]):
                packs, denominator = packs_by_step[s, t]
                routes = {}
                for layer in layers:
                    key = s, t, layer
                    spec = overrides.get(key, load.get("routing"))
                    if joint is not None:
                        spec = {"mode": "joint", "rows": joint[key]}
                    if spec and "mean" in spec and gap is None:
                        gap = Failure("PENDING", "mean_only", "routing",
                                      work={"tokens": len(all_positions)},
                                      actual=spec["mean"], required="exact choices or distribution")
                    try:
                        routes[layer] = build_routes(positions[s, t], layer, t, spec, seed,
                                                     f"routes[{s},{t},{layer}]")
                    except InputError as exc:
                        failure = exc.failure
                        raise InputError(failure.reason, failure.location, failure.actual,
                                         failure.required, {"tokens": len(positions[s, t]),
                                                            "denominator": denominator}) from exc
                updates.append(Update(t, packs, positions[s, t], denominator, routes,
                                      raw.get("overflow", False)))
            weight = _integer(seq.get("weight", 1), f"sequences[{s}].weight", 1)
            pressure = seq.get("pressure", False)
            prefix = _integer(seq.get("prefix", 0), f"sequences[{s}].prefix")
            if type(pressure) is not bool or (prefix and not pressure) or prefix >= len(updates):
                raise InputError("prefix", f"sequences[{s}]", prefix, "prefix before pressure steps")
            frozen.append(Sequence(tuple(updates), weight, pressure, prefix))

        draws = tuple(RandomKey(**draw) for draw in load.get("draws", ()))
        for key in draws:
            if (key.sequence >= len(frozen) or key.attempt >= len(frozen[key.sequence].updates)
                    or (key.position is not None and key.position not in all_positions)):
                raise InputError("draw_position", "draws", key, "existing update and position")
        synthetic = "generator" in load or any(table.mode != "actual" for seq in frozen
                                                for u in seq.updates for table in u.routes.values())
        source = "synthetic" if synthetic else load.get("source", "synthetic")
        return Workload(length, tuple(frozen), seed, sparse, stats, source, gap, draws)
