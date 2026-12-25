"""Freeze complete update attempts before any placement or schedule decision."""
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from operator import attrgetter
from typing import Optional

from ..common.contracts import Failure, InputError, Record, freeze
from ..common.units import ratio
from ..hardware.specification import fields, positive
from .routing import build_routes, histogram
from .operators.embedding import engram_rows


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


@dataclass(frozen=True)
class Lag(Record):
    lag: int
    refresh: int
    migration_bytes: int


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
        result.update(dict.fromkeys(keys, rule["routing"]))
    return result


class WorkloadBuilder:
    @staticmethod
    def freeze(load, routers=()):
        if isinstance(load, Workload):
            for sequence in load.sequences:
                for update in sequence.updates:
                    for layer, table in update.routes.items():
                        path = f"routes[{layer}]"
                        if layer not in routers or len(table.rows) != update.tokens:
                            raise InputError("routing_conflict", path)
                        if histogram(table.rows, *routers[layer], path) != table.histogram:
                            raise InputError("histogram", path)
            return load
        length = _integer(load.get("length"), "length", 1)
        seed = _integer(load.get("seed", 0), "seed")
        stats = _lag(load.get("statistics"))
        layers = tuple(load.get("layers", routers))
        if any(type(i) is not int or i not in routers for i in layers) or len(set(layers)) != len(layers):
            raise InputError("layers", "layers", layers, tuple(routers))
        sequences = load.get("sequences", ())
        if not sequences:
            raise InputError("missing", "sequences", sequences, "nonempty replay sequences")
        steps = {}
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
                steps[s, t] = packs, denominator, keys
                all_positions.update(keys)
        if "tokens" in load and len(all_positions) != load["tokens"]:
            raise InputError("tokens", "tokens", load["tokens"], len(all_positions))

        # One call for all sequences and layers preserves joint correlations.
        requests = {(s, t, layer): pos for (s, t), (_, _, pos) in steps.items() for layer in layers}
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
                packs, denominator, positions = steps[s, t]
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
                        routes[layer] = build_routes(positions, layer, t, spec, seed,
                                                     f"routes[{s},{t},{layer}]", shape=routers[layer])
                    except InputError as exc:
                        failure = exc.failure
                        raise InputError(failure.reason, failure.location, failure.actual,
                                         failure.required, {"tokens": len(positions),
                                                            "denominator": denominator}) from exc
                updates.append(Update(t, packs, positions, denominator, routes,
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


@dataclass(frozen=True)
class CountedUpdate(Record):
    """A homogeneous batch described by counts, without per-token materialization."""
    tokens: object
    packs: tuple
    routes: Mapping
    overflow: bool = False
    attempt: int = 0

    denominator = property(attrgetter("tokens"))


def _packed(train):
    packed = train["packed"]
    wave_fields = ("microbatch_positions", "microbatch_cp", "microbatch_head_rows")
    fields(packed, "training.packed", ("microbatches", "positions_per_dp"), wave_fields)
    waves = positive(packed["microbatches"], "packed.microbatches", integer=True)
    total = positive(packed["positions_per_dp"], "packed.positions_per_dp", integer=True)
    quantum = train["cp"] * train["micro_batch_size"]
    max_size = train["sequence_length"] * train["micro_batch_size"]
    if total % quantum or not waves * quantum <= total <= waves * max_size:
        raise ValueError("packed positions must fit the microbatches and be divisible by cp * micro_batch_size")
    for field in wave_fields:
        if field not in packed:
            continue
        values = packed[field]
        if (not isinstance(values, list) or len(values) != waves
                or any(type(value) is not int for value in values)):
            raise ValueError(f"{field} must contain one integer per wave")
    if "microbatch_positions" in packed:
        sizes = packed["microbatch_positions"]
        if sum(sizes) != total or any(not 0 < s <= max_size or s % quantum for s in sizes):
            raise ValueError("microbatch_positions must match the count, total, capacity and CP layout")
        mode = "explicit"
    else:
        rows, tail = divmod(total // quantum, waves)
        sizes = [(rows + int(i < tail)) * quantum for i in range(waves)]
        mode = "balanced"
    if "microbatch_cp" in packed:
        # Position counters are in static DP units. Regroup the same local
        # rows across a wave, preserving the stage width and total tokens.
        width = train["dp"] * train["cp"]
        for cp, size in zip(packed["microbatch_cp"], sizes):
            if cp <= 0 or width % cp or size // train["cp"] * cp > max_size:
                raise ValueError("microbatch_cp must divide stage width and fit sequence_length")
    head_rows = packed.get("microbatch_head_rows", ())
    if any(not 0 <= m <= size // train["cp"] for m, size in zip(head_rows, sizes)):
        raise ValueError("microbatch_head_rows must fit each local microbatch")
    return dict(mode=mode, nominal_positions=train["global_batch_size"] * train["sequence_length"],
                physical_positions=total * train["dp"], positions_per_dp=total, microbatch_positions=sizes,
                **{key: packed[key] for key in ("microbatch_cp", "microbatch_head_rows") if key in packed})


def _training(data):
    required = ("framework", "world_size", "global_batch_size", "sequence_length")
    degrees = dict(tp=1, cp=1, ep=1, pp=1, vpp=1, micro_batch_size=1)
    overlap = dict(overlap_p2p_comm=True, overlap_p2p_comm_warmup_flush=True,
                   overlap_grad_reduce=False, overlap_param_gather=False,
                   forward_prefetch=False, backward_prefetch=False, expand_replicas=False)
    fields(data, "training", required, (*degrees, *overlap, "effective_tokens_per_step", "packed"))
    train = {**degrees, **overlap, **data}
    if train["framework"] not in ("titan", "megatron"):
        raise ValueError("framework must be titan or megatron")
    for key in (*required[1:], *degrees):
        positive(train[key], key, integer=True)
    for key in overlap:
        if type(train[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    world, pp, cp = train["world_size"], train["pp"], train["cp"]
    if train["tp"] != 1 or world % (pp * cp):
        raise ValueError("requires tp=1 and world_size divisible by pp * cp")
    train["dp"] = world // (pp * cp)
    local_batch = train["dp"] * train["micro_batch_size"]
    packing = _packed(train) if "packed" in train else None
    if packing:
        train["wave_count"] = len(packing["microbatch_positions"])
        tokens = packing["physical_positions"]
    else:
        if train["global_batch_size"] % local_batch:
            raise ValueError("global_batch_size must be divisible by dp * micro_batch_size")
        train["wave_count"] = train["global_batch_size"] // local_batch
        tokens = train["global_batch_size"] * train["sequence_length"]
    positive(train.setdefault("effective_tokens_per_step", tokens), "effective_tokens_per_step",
             maximum=tokens)
    return train, packing


_STRUCTURAL = dict(index_projection="hidden", engram_projection="sum", engram_trainable=True,
                   vision_enabled=False, vision_frozen=True)


def _options(t, overrides, structure):
    if not isinstance(overrides, dict):
        raise ValueError("model must be an object")
    ranks = t["world_size"] // t["pp"]
    if ranks % t["ep"] or structure["experts"] % t["ep"]:
        raise ValueError("ep must divide both the stage rank count and the expert count")
    if structure["num_hidden_layers"] % (t["pp"] * t["vpp"]):
        raise ValueError("pp * vpp must divide the model layer count")
    if t["sequence_length"] % t["cp"]:
        raise ValueError("sequence_length must be divisible by cp")
    positions = t["sequence_length"] * t["micro_batch_size"]
    codecs = ("bf16", "fp8", "fp4")
    floats = ("bf16", "fp32")
    choices = dict(precision=("bf16", "fp8"), optimizer=("adamw", "muon"), dense_grad_scope=("all", "transformer"),
                   index_projection=("hidden", "latent"), engram_projection=("sum", "concat"),
                   gradient_dtype=("fp32", "bf16"), weight_comm=codecs, ep_protocol=("assignment", "rank", "node"),
                   gradient_comm=floats, expert_gradient_comm=floats, router_precision=floats,
                   output_precision=floats, output_forward_precision=floats, expert_weight_comm=codecs,
                   ep_dispatch=codecs, engram_row_comm=codecs, recompute=("none", "full", "selective"),
                   engram_offload=("none", "optimizer", "full"))
    defaults = dict(_STRUCTURAL, muon_steps=5, fsdp=ranks, expert_fsdp=ranks // t["ep"], optimizer_shard=False,
                    engram_shards=ranks, vision_grids=[], vision_local={}, vision_total_rows=0,
                    head_rows=positions//t["cp"], dynamic_ep=False, hybrid_ep_metadata=False,
                    keep_dense_layers=0, keep_expert_layers=0, dense_across=False, dense_grad_accum=False,
                    document_lengths=[t["sequence_length"]], attention_padding=False, expert_alignment=1,
                    index_cache=True, expert_packet_cache_bytes=0, expert_grad_accum=False,
                    moe_output_in_fp32=False, precision_policy={}, expert_gate_up=False, joint_ce=False)
    defaults.update({key: values[0] for key, values in choices.items()})
    defaults["vision_enabled"] = bool(overrides.get("vision_grids") or overrides.get("vision_local"))
    fields(overrides, "model", (), defaults)
    opts = dict(defaults, **overrides)
    for key, source in (("gradient_comm", "gradient_dtype"), ("expert_gradient_comm", "gradient_dtype"),
                        ("output_forward_precision", "output_precision")):
        opts[key] = overrides.get(key, opts[source])
    for key, default in defaults.items():
        if type(opts[key]) is not type(default):
            raise ValueError(f"model.{key} must be {type(default).__name__}")
    for key, allowed in choices.items():
        if opts[key] not in allowed:
            raise ValueError(f"model.{key} must be one of {allowed}")
    for key, size in (("fsdp", ranks), ("expert_fsdp", ranks // t["ep"]), ("engram_shards", ranks)):
        if opts[key] <= 0 or size % opts[key]:
            raise ValueError(f"model.{key} must be a positive divisor of {size}")
    for key in ("keep_dense_layers", "keep_expert_layers"):
        if not 0 <= opts[key] <= structure["num_hidden_layers"]:
            raise ValueError(f"model.{key} is outside the layer range")
    if opts["muon_steps"] <= 0 or opts["expert_alignment"] <= 0:
        raise ValueError("muon_steps and expert_alignment must be positive")
    if opts["expert_packet_cache_bytes"] < 0:
        raise ValueError("expert_packet_cache_bytes cannot be negative")
    if opts["expert_packet_cache_bytes"] and (opts["expert_fsdp"] == 1 or opts["expert_weight_comm"] != "fp4"):
        raise ValueError("expert_packet_cache_bytes requires expert_fsdp > 1 and fp4 expert_weight_comm")
    if opts["dense_across"] and not opts["keep_dense_layers"]:
        raise ValueError("dense_across requires keep_dense_layers > 0")
    docs = opts["document_lengths"]
    if any(type(n) is not int or n <= 0 for n in docs) or sum(docs) != t["sequence_length"]:
        raise ValueError("document_lengths must be positive integers summing to sequence_length")
    if opts["vision_grids"] and not opts["vision_enabled"]:
        raise ValueError("vision_grids requires vision_enabled")
    merged = 0
    for grid in opts["vision_grids"]:
        if (not isinstance(grid, list) or len(grid) != 2 or
                any(type(n) is not int or n <= 0 or n % structure["downsample"] for n in grid)):
            raise ValueError("vision_grids entries must be two positive patch counts divisible by 3")
        merged += grid[0] * grid[1] // structure["downsample"]**2
    if merged > t["sequence_length"]:
        raise ValueError("merged image tokens exceed the sample length")
    if not 0 <= opts["head_rows"] <= positions // t["cp"]:
        raise ValueError("head_rows must fit one local microbatch")
    local = opts["vision_local"]
    if local:
        fields(local, "vision_local", ("patches", "merged_rows"), ("attention_pairs",))
        if not opts["vision_enabled"] or opts["vision_grids"]:
            raise ValueError("vision_local requires vision_enabled and empty vision_grids")
        if any(type(n) is not int or n < 0 for n in local.values()):
            raise ValueError("vision_local counts must be nonnegative integers")
        patches, rows = local["patches"], local["merged_rows"]
        if bool(patches) != bool(rows) or rows > patches:
            raise ValueError("vision_local must merge nonempty patches into a positive number of rows")
        if "attention_pairs" in local and not patches <= local["attention_pairs"] <= patches**2:
            raise ValueError("vision_local.attention_pairs must be the sum of squared image sizes")
        if not rows <= opts["vision_total_rows"] <= positions:
            raise ValueError("vision_total_rows must cover local rows and fit the CP microbatch")
        if t["cp"] == 1 and rows != opts["vision_total_rows"]:
            raise ValueError("vision_total_rows must equal local merged_rows for CP1")
    elif opts["vision_total_rows"]:
        raise ValueError("vision_total_rows requires vision_local")
    return opts


def packed_task(raw, structure=None, declaration=None):
    """Split homogeneous layout, structural choices, implementation policy and workload."""
    if structure is None:
        if declaration is not None:
            raise InputError("conflict", "bundle.structure")
        from .architectures.flash import STRUCTURE
        structure = STRUCTURE

    fields(raw, "input", ("training", "hardware", "model"), ("microbenchmarks", "evidence", "schema"))
    train, packing = _training(raw["training"])
    train["gpus_per_node"] = raw["hardware"].get("gpus_per_node", 8)
    overrides = raw["model"]
    if declaration is not None:
        controls = {key: declaration.get(key, default) for key, default in _STRUCTURAL.items()}
        if any(key in overrides and overrides[key] != value for key, value in controls.items()):
            raise InputError("conflict", "bundle.structure")
        overrides = dict(controls, **overrides)
    options = _options(train, overrides, structure)
    if packing and "microbatch_head_rows" in packing and "head_rows" in raw["model"]:
        raise ValueError("duplicate head row declaration")
    structural = {key: options.pop(key) for key in _STRUCTURAL}
    spec = dict(kind="flash", **structural) if declaration is None else declaration
    batch, length = train["global_batch_size"], train["sequence_length"]
    update = CountedUpdate(Fraction(str(train["effective_tokens_per_step"])), tuple(range(batch)), {})
    counts = dict(packing=packing, **{k: options.pop(k) for k in (
        "document_lengths", "vision_grids", "vision_local", "vision_total_rows", "head_rows")})
    if packing and "head_rows" not in raw["model"]:
        counts["head_rows"] = None
    load = Workload(length, (Sequence((update,)),), 0, counts, None, "synthetic", None, ())
    task = dict(model=spec, load=load, length=length, global_batch=batch, precision="BF16",
                optimizer=options["optimizer"], loss="cross_entropy", placement=train, policy=options)
    return task, train


def access(b, load, update, sources, structure):
    """Count each document separately. Store only source-level logical domains."""
    entries = load.sparse.get("entries", {})
    meta = b.metadata
    tables = meta["tables"] = {}
    attention = meta["attention"] = {}
    # Reuse document masks, especially when packs span many thousands of rows.
    windows = 0
    valid_groups = {}
    for p, pack in enumerate(update.packs):
        for doc, (start, stop) in enumerate(pack.documents):
            first = bisect_left(pack.valid, start)
            last = bisect_left(pack.valid, stop)
            valid = tuple(x - start for x in pack.valid[first:last])
            windows += sum(j + 1 - bisect_left(valid, x - 127) for j, x in enumerate(valid))
            mask = set(valid)
            valid_groups[p, doc, 1] = valid, mask
            pairs = tuple(x // 2 for x in valid if x % 2 == 0 and x + 1 in mask)
            valid_groups[p, doc, 2] = pairs, set(pairs)
    for i, (ratio, kv, index, candidate) in enumerate(sources):
        if i not in (0, index):
            continue
        selected = scans = comparisons = 0
        for pos in update.positions if ratio else ():
            raw = entries.get(pos, {}).get(i, {})
            indices = raw.get("indices")
            if indices is None:
                b.pending("missing_sparse", f"layer.{i}.attention", pos)
                break
            blocks = raw.get("blocks")
            if candidate is not None:
                source = entries.get(pos, {}).get(candidate, {}).get("blocks")
                if source is None:
                    b.pending("missing_candidates", f"layer.{i}.attention", pos)
                    break
                if blocks is not None and blocks != source:
                    raise InputError("shared_blocks", f"layer.{i}.attention", blocks, source)
                blocks = source
            available = (pos[-1] + 1) // ratio
            ordered, valid = valid_groups[pos[2], pos[3], ratio]
            allowed = set(blocks) if blocks is not None else None
            compressed = tuple(j for j in indices if j < available and j in valid and
                               (allowed is None or j // 8 in allowed))
            if len(compressed) > 512 or len(blocks or ()) > 2048:
                raise InputError("index_range", f"layer.{i}.attention", pos)
            selected += len(compressed)
            if blocks is None:
                comparisons += bisect_left(ordered, available)
                scans += available
            else:
                scans += 8*len(blocks)
                comparisons += sum(j in valid for block in allowed for j in range(8*block, min(8*block+8, available)))
        count = sum(len(v[0]) for key, v in valid_groups.items() if key[-1] == ratio)
        attention[i] = {"window": windows, "selected": selected, "groups": count,
                        "comparisons": comparisons, "scan": scans}
        meta.update({f"attention.{i}.{key}": value for key, value in attention[i].items()})
    for layer, length in structure["engram"]:
        tables[layer] = engram_rows(b, entries, update.positions, layer, length,
                                    structure["gram"], structure["gram_heads"])
        meta[f"refs.{layer}"] = len(tables[layer][0])
        meta[f"occupied.{layer}"] = tables[layer][1]


def _prefix(length, ratio, limit):
    """Sum min(floor(i/ratio), limit) over causal positions i=1..length."""
    end = min(length, ratio * limit)
    groups, tail = divmod(end, ratio)
    return ratio * groups * (groups - 1) // 2 + groups * (tail + 1) + (length - end) * limit


def wave_shapes(workload, training):
    counts = workload.sparse
    packing = counts["packing"] or {}
    size = training["sequence_length"] * training["micro_batch_size"]
    for wave in range(training["wave_count"]):
        rows = packing["microbatch_positions"][wave] if packing else size
        local = rows // training["cp"]
        cp = packing["microbatch_cp"][wave] if "microbatch_cp" in packing else training["cp"]
        head = packing["microbatch_head_rows"][wave] if "microbatch_head_rows" in packing else counts["head_rows"]
        if head is not None and head > local:
            raise ValueError("head_rows must fit each packed microbatch")
        yield local, cp, local if head is None else head


def packed_counts(shape, workload, training, template, options):
    """Evaluate the document-local causal sums without constructing individual positions."""
    rows, cp, head = shape
    spec, counts = template.metadata["structure"], workload.sparse
    batch = training["micro_batch_size"]
    length = rows * cp // batch
    ends = [offset * length // workload.length for offset in accumulate(counts["document_lengths"], initial=0)]
    docs = tuple(b - a for a, b in zip(ends, ends[1:]) if b > a)
    shard = rows // batch
    halo = max((end - 1) // shard * shard - start for start, end in zip(ends, ends[1:]))
    result = dict(tokens=rows, supervised=head, documents=docs, cp=cp, attention={},
                  halo=min(halo, spec["window"] - 1),
                  vision_total_rows=counts["vision_total_rows"])
    local = counts["vision_local"]
    patches = [h*w for h, w in counts["vision_grids"]] * batch
    result.update(patches=local.get("patches", sum(patches)), merged=local.get(
        "merged_rows", sum(patches)//spec["downsample"]**2),
        vision_pairs=local.get("attention_pairs", sum(p*p for p in patches)))

    def per_rank(total):
        return (batch * total + cp - 1) // cp

    window = sum(_prefix(n, 1, spec["window"]) for n in docs)
    for i in (0, *spec["index_sources"]):
        ratio = template.metadata["sources"][i][0]
        selected = comparisons = scan = groups = 0
        for n in docs if ratio else ():
            groups += n // ratio
            selected += _prefix(n, ratio, spec["topk"])
            width, blocks = spec["block_size"], spec["blocks"]
            comparisons += _prefix(n, ratio, width * blocks if ratio == 1 else n)
            scan += width * _prefix(n + width - 1, width, blocks) if ratio == 1 else _prefix(n, ratio, n)
        for key, value in dict(window=window, selected=selected, comparisons=comparisons,
                               scan=scan, groups=groups).items():
            result[f"attention.{i}.{key}"] = per_rank(value)
        result[f"global_groups.{i}"] = groups * batch
        slots = length * (spec["window"] + (spec["topk"] if ratio else 0))
        result["attention"][ratio] = dict(groups=groups*batch, window=window*batch,
                                          slots=slots*batch if options["attention_padding"] else 0)
    refs = sum(max(0, n - d) for n in docs for d in range(1, spec["gram"]))
    if template.metadata["engram_projection"] == "concat":
        refs = length * (spec["gram"] - 1)
    for layer, _ in spec["engram"]:
        result[f"refs.{layer}"] = per_rank(refs * spec["gram_heads"])
        result[f"occupied.{layer}"] = min(rows, per_rank(length - len(docs)))
    local = spec["experts"] // training["ep"]
    assignments = rows * spec["choices"]
    base, extra = divmod(assignments, local)
    align = options["expert_alignment"]
    padded = sum((base + int(i < extra) + align - 1)//align * align for i in range(local))
    result["experts"] = dict(local=local, assignments=assignments, padded=padded, rows_min=base,
                             rows_max=base + int(extra > 0))
    hits, tail = divmod(assignments, spec["experts"])
    histogram = tuple(hits + int(i < tail) for i in range(spec["experts"]))
    for i in range(spec["num_hidden_layers"]):
        result[f"route.{i}"] = histogram
    return result
