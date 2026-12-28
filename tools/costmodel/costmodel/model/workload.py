"""Freeze complete update attempts before any placement or schedule decision."""
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from itertools import accumulate, pairwise
from operator import attrgetter
from typing import Optional

from ..common.contracts import (Failure, FrozenRecord, InputError, check as _check, freeze, validate,
                                validate_count as _integer, validate_fields as fields)
from ..hardware.specification import positive
from .routing import build_routes, fraction, histogram
from .operators.embedding import engram_rows


class Image(FrozenRecord):
    grid: tuple
    positions: tuple
    merge: tuple


class Pack(FrozenRecord):
    sample: object
    capacity: int
    documents: tuple
    valid: tuple
    labels: tuple
    images: tuple

    @property
    def denominator(self):
        return sum((weight for _, _, weight in self.labels), Fraction(0))

    def document_rows(self):
        for start,stop in self.documents:
            rows = self.valid[bisect_left(self.valid,start):bisect_left(self.valid,stop)]
            yield tuple(pos-start for pos in rows)

    def window_pairs(self, width):
        return sum(j+1-bisect_left(rows,x+1-width) for rows in self.document_rows() for j,x in enumerate(rows))


class Update(FrozenRecord):
    attempt: int
    packs: tuple
    positions: tuple
    denominator: Fraction
    routes: Mapping
    overflow: bool

    @property
    def tokens(self):
        return len(self.positions)


class Sequence(FrozenRecord):
    updates: tuple
    weight: int = 1
    pressure: bool = False
    prefix: int = 0


class Lag(FrozenRecord):
    lag: int
    refresh: int
    migration_bytes: int


class RandomKey(FrozenRecord):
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
        validate((self.position is None) != (self.parameter is None), "draw_source", "random",
                 required="exactly one position or parameter")
        validate(self.position is None or len(self.position)==5 and self.position[:2]==(self.sequence,self.attempt),
                 "position", "random.position", self.position, "same sequence and attempt")


class Workload(FrozenRecord):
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
    validate(len(grid) == 2 and all(type(n) is int and n > 0 for n in grid), "grid", path, grid, "positive patch grid")
    height, width = grid
    if "merge" in raw:
        merge = tuple(map(tuple, raw["merge"]))
        patches = [i for group in merge for i in group]
        validate(all(merge) and all(type(i) is int for i in patches) and sorted(patches)==list(range(height*width)),
                 "merge", path, merge, "each patch once")
    else:
        validate(not (height % 3 or width % 3), "merge", path, grid, "explicit merge or grid divisible by 3")
        merge = tuple(tuple((r + i) * width + c + j for i in range(3) for j in range(3))
                      for r in range(0, height, 3) for c in range(0, width, 3))
    positions = tuple(raw.get("positions", ()))
    validate(len(positions) == len(merge), "image_count", path, len(positions), len(merge))
    for pos in positions:
        validate(type(pos) is int and pos in valid and pos not in occupied,
                 "image_position", path, pos, "distinct valid position")
        occupied.add(pos)
    return Image(grid, positions, merge)


def _pack(raw, length, path):
    capacity = _integer(raw.get("capacity"), path + ".capacity")
    validate(capacity <= length, "capacity", path, capacity, length)
    documents = []
    previous = 0
    for d, pair in enumerate(raw.get("documents", ())):
        loc = f"{path}.documents[{d}]"
        validate(len(pair) == 2 and all(type(v) is int for v in pair), "interval", loc, pair, "integer pair")
        start, stop = pair
        validate(0 <= start <= stop <= capacity, "interval", loc, pair, f"0 <= start <= stop <= {capacity}")
        validate(start >= previous, "overlap", loc, pair, f"start >= {previous}")
        previous = stop
        documents.append((start, stop))
    if "valid" in raw:
        valid = tuple(raw["valid"])
        validate(all(type(i) is int for i in valid) and all(x < y for x, y in pairwise(valid))
                 and sum(bisect_left(valid, stop) - bisect_left(valid, start)
                         for start, stop in documents) == len(valid),
                 "position_order", path + ".valid", valid, "unique ordered document indices")
    else:
        valid = tuple(i for start, end in documents for i in range(start, end))
    valid_set = set(valid)
    labels = []
    seen = set()
    for i, item in enumerate(raw.get("labels", ())):
        loc = f"{path}.labels[{i}]"
        validate(len(item) == 3, "invalid_label", loc, item, "offset, label, weight")
        offset, label, weight = item
        validate(type(offset) is int and offset in valid_set and offset not in seen and label is not None,
                 "invalid_label", loc, item, "one label per valid input")
        weight = fraction(weight, loc, "weight")
        validate(weight >= 0, "weight", loc, weight, "nonnegative")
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
    validate(type(lag) is int and lag >= 1, "lag", "statistics.lag", lag, "at least one previous attempt")
    return Lag(lag, _integer(raw.get("refresh"), "statistics.refresh", 1),
               _integer(raw.get("migration_bytes"), "statistics.migration_bytes"))


def _sparse(raw, positions):
    validate("entries" not in raw or "mean" not in raw, "sparse_conflict", "sparse", None, "entries or mean")
    for position, by_layer in raw.get("entries", {}).items():
        validate(position in positions, "position", "sparse.entries", position, "valid logical position")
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
        validate(keys and keys.isdisjoint(result), "override", path, rule, "existing disjoint sequence/step/layer ranges")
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
                        validate(layer in routers and len(table.rows) == update.tokens, "routing_conflict", path)
                        validate(histogram(table.rows, *routers[layer], path) == table.histogram, "histogram", path)
            return load
        length = _integer(load.get("length"), "length", 1)
        seed = _integer(load.get("seed", 0), "seed")
        stats = _lag(load.get("statistics"))
        layers = tuple(load.get("layers", routers))
        validate(all(type(i) is int and i in routers for i in layers) and len(set(layers)) == len(layers),
                 "layers", "layers", layers, tuple(routers))
        sequences = load.get("sequences", ())
        validate(sequences, "missing", "sequences", sequences, "nonempty replay sequences")
        steps = {}
        all_positions = set()
        for s, seq in enumerate(sequences):
            validate(seq.get("updates"), "missing", f"sequences[{s}].updates", None, "nonempty period")
            for t, raw in enumerate(seq["updates"]):
                path = f"sequences[{s}].updates[{t}]"
                packs = tuple(_pack(p, length, f"{path}.packs[{i}]")
                              for i, p in enumerate(raw.get("packs", ())))
                keys = tuple((s, t, p, doc, i) for p, pack in enumerate(packs)
                             for doc, rows in enumerate(pack.document_rows()) for i in rows)
                denominator = sum((p.denominator for p in packs), Fraction(0))
                if denominator <= 0:
                    raise InputError("zero_denominator", path + ".labels", denominator, "> 0",
                                     work={"tokens": len(keys)})
                overflow = raw.get("overflow", False)
                validate(type(overflow) is bool, "overflow", path + ".overflow", overflow, "boolean")
                steps[s, t] = packs, denominator, keys, overflow
                all_positions.update(keys)
        tokens = len(all_positions)
        validate(load.get("tokens",tokens)==tokens, "tokens", "tokens", load.get("tokens"), tokens)

        # One call for all sequences and layers preserves joint correlations.
        requests = {(s, t, layer): pos for (s, t), (_, _, pos, _) in steps.items() for layer in layers}
        generated = load["generator"](freeze(requests), seed) if "generator" in load else {}
        overrides = _overrides(load, requests)
        joint = generated.get("routes")
        validate(joint is None or (set(joint)==set(requests) and not overrides and "routing" not in load),
                 "joint_coverage", "generator.routes", None, "all routing keys exactly once")
        validate("sparse" not in generated or "sparse" not in load, "sparse_conflict", "sparse", None, "one source")
        sparse = generated.get("sparse", load.get("sparse", {}))
        gap = _sparse(sparse, all_positions)
        frozen = []
        for s, seq in enumerate(sequences):
            updates = []
            for t, _ in enumerate(seq["updates"]):
                packs, denominator, positions, overflow = steps[s, t]
                routes = {}
                for layer in layers:
                    key = s, t, layer
                    spec = overrides.get(key, load.get("routing"))
                    if joint is not None:
                        spec = {"mode": "joint", "rows": joint[key]}
                    if isinstance(spec, Mapping) and "mean" in spec and (gap is None or gap.location == "sparse"):
                        gap = Failure("PENDING", "mean_only", "routing",
                                      work={"tokens": tokens},
                                      actual=spec["mean"], required="exact choices or distribution")
                    try:
                        routes[layer] = build_routes(positions, layer, t, spec, seed,
                                                     f"routes[{s},{t},{layer}]", shape=routers[layer])
                    except InputError as exc:
                        work = {"tokens": len(positions), "denominator": denominator}
                        exc.failure = replace(exc.failure, work=work)
                        raise
                updates.append(Update(t, packs, positions, denominator, routes, overflow))
            weight = _integer(seq.get("weight", 1), f"sequences[{s}].weight", 1)
            pressure = seq.get("pressure", False)
            prefix = _integer(seq.get("prefix", 0), f"sequences[{s}].prefix")
            validate(type(pressure) is bool and (not prefix or pressure) and prefix < len(updates),
                     "prefix", f"sequences[{s}]", prefix, "prefix before pressure steps")
            frozen.append(Sequence(tuple(updates), weight, pressure, prefix))

        draws = tuple(RandomKey(**draw) for draw in load.get("draws", ()))
        for key in draws:
            validate((key.sequence,key.attempt) in steps and (key.position is None or key.position in all_positions),
                     "draw_position", "draws", key, "existing update and position")
        synthetic = "generator" in load or any(table.mode != "actual" for seq in frozen
                                                for u in seq.updates for table in u.routes.values())
        source = "synthetic" if synthetic else load.get("source", "synthetic")
        return Workload(length, tuple(frozen), seed, sparse, stats, source, gap, draws)


class CountedUpdate(FrozenRecord):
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
    _check(total % quantum == 0 and waves * quantum <= total <= waves * max_size,
           "packed positions must fit the microbatches and be divisible by cp * micro_batch_size")
    counts = {key: packed[key] for key in wave_fields if key in packed}
    for field, values in counts.items():
        _check(isinstance(values, list) and len(values) == waves and all(type(x) is int for x in values),
               f"{field} must contain one integer per wave")
    sizes = counts.get("microbatch_positions")
    if sizes is not None:
        _check(sum(sizes) == total and all(0 < s <= max_size and not s % quantum for s in sizes),
               "microbatch_positions must match the count, total, capacity and CP layout")
        mode = "explicit"
    else:
        rows, tail = divmod(total // quantum, waves)
        sizes = counts["microbatch_positions"] = [(rows + int(i < tail)) * quantum for i in range(waves)]
        mode = "balanced"
    # Position counters are in static DP units. Regroup the same local
    # rows across a wave, preserving the stage width and total tokens.
    width = train["dp"] * train["cp"]
    for cp, size in zip(counts.get("microbatch_cp", ()), sizes):
        _check(cp > 0 and not width % cp and size // train["cp"] * cp <= max_size,
               "microbatch_cp must divide stage width and fit sequence_length")
    for head, size in zip(counts.get("microbatch_head_rows", ()), sizes):
        _check(0 <= head <= size // train["cp"], "microbatch_head_rows must fit each local microbatch")
    return dict(mode=mode, nominal_positions=train["global_batch_size"] * train["sequence_length"],
                physical_positions=total * train["dp"], positions_per_dp=total, **counts)


def _training(data, hardware=None):
    required = ("framework", "world_size", "global_batch_size", "sequence_length")
    degrees = dict(tp=1, cp=1, ep=1, pp=1, vpp=1, micro_batch_size=1)
    overlap = dict(overlap_p2p_comm=True, overlap_p2p_comm_warmup_flush=True,
                   overlap_grad_reduce=False, overlap_param_gather=False,
                   forward_prefetch=False, backward_prefetch=False, expand_replicas=False)
    block_fields = ("row_block", "route_blocks", "recompute", "optimizer") if "row_block" in data else ()
    fields(data, "training", required, (*degrees, *overlap, "effective_tokens_per_step", "packed",
                                       *block_fields, "mapping", "schedule"), flags=overlap)
    train = {**degrees, **overlap, **data}
    _check(train["framework"] in ("titan", "megatron", "generic"), "unknown training framework")
    for key in (*required[1:], *degrees):
        positive(train[key], key, integer=True)
    world, pp, cp = train["world_size"], train["pp"], train["cp"]
    _check(train["tp"] == 1 and not world % (pp * cp), "requires tp=1 and world_size divisible by pp * cp")
    train["dp"] = world // (pp * cp)
    local_batch = train["dp"] * train["micro_batch_size"]
    packing = _packed(train) if "packed" in train else None
    if packing:
        train["wave_count"] = len(packing["microbatch_positions"])
        tokens = packing["physical_positions"]
        if "row_block" in train:
            # This template covers one full sequence at fixed CP per replica.
            length = train["sequence_length"]
            for field, expected in (("microbatch_positions", length), ("microbatch_cp", cp),
                                    ("microbatch_head_rows", length // cp)):
                for wave, value in enumerate(packing.get(field, ())):
                    validate(value == expected, "row_block_packing", f"training.packed.{field}[{wave}]",
                             value, expected)
    else:
        _check(not train["global_batch_size"] % local_batch,
               "global_batch_size must be divisible by dp * micro_batch_size")
        train["wave_count"] = train["global_batch_size"] // local_batch
        tokens = train["global_batch_size"] * train["sequence_length"]
    positive(train.setdefault("effective_tokens_per_step", tokens), "effective_tokens_per_step",
             maximum=tokens)
    if "row_block" in train:
        for key, default in overlap.items():
            if key != "expand_replicas":
                validate(train[key] == default, "unsupported_policy", f"training.{key}", train[key], default)
    if hardware is not None:
        per_node = hardware.get("topology", {}).get("devices_per_node", 8)
        train["gpus_per_node"] = hardware.get("gpus_per_node", per_node)
    return train, packing


_STRUCTURAL = dict(index_projection="hidden", engram_projection="sum", engram_trainable=True,
                   vision_enabled=False, vision_frozen=True)


def _options(t, overrides, structure):
    _check(isinstance(overrides, dict), "model must be an object")
    ranks, depth = t["world_size"] // t["pp"], structure["num_hidden_layers"]
    _check(not (ranks % t["ep"] or structure["experts"] % t["ep"]), "ep must divide rank and expert counts")
    _check(depth % (t["pp"] * t["vpp"]) == 0, "pp * vpp must divide the model layer count")
    _check(t["sequence_length"] % t["cp"] == 0, "sequence_length must be divisible by cp")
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
        _check(type(opts[key]) is type(default), f"model.{key} must be {type(default).__name__}")
        if key in choices:
            _check(opts[key] in choices[key], f"model.{key} must be one of {choices[key]}")
    for key in ("fsdp", "expert_fsdp", "engram_shards"):
        _check(opts[key] > 0 and defaults[key] % opts[key] == 0, f"model.{key} must divide {defaults[key]}")
    for key in ("keep_dense_layers", "keep_expert_layers"):
        _check(0 <= opts[key] <= depth, f"model.{key} is outside the layer range")
    for key in ("muon_steps", "expert_alignment"):
        positive(opts[key], key, integer=True)
    if opts["expert_packet_cache_bytes"]:
        _integer(opts["expert_packet_cache_bytes"], "expert_packet_cache_bytes")
        _check(opts["expert_fsdp"] > 1 and opts["expert_weight_comm"] == "fp4",
               "expert_packet_cache_bytes requires expert_fsdp > 1 and fp4 expert_weight_comm")
    _check(not opts["dense_across"] or opts["keep_dense_layers"], "dense_across requires keep_dense_layers > 0")
    docs = opts["document_lengths"]
    _check(all(type(n) is int and n > 0 for n in docs) and sum(docs) == t["sequence_length"],
           "document_lengths must be positive integers summing to sequence_length")
    _check(0 <= opts["head_rows"] <= positions // t["cp"], "head_rows must fit one local microbatch")
    local, grids, total = opts["vision_local"], opts["vision_grids"], opts["vision_total_rows"]
    if local or grids:
        _check(opts["vision_enabled"] and not (local and grids), "declare one enabled vision input")
    scale = structure["downsample"]
    merged = 0
    for grid in grids:
        _check(isinstance(grid, list) and len(grid) == 2 and all(type(n) is int and n > 0 and not n % scale for n in grid),
               f"vision_grids entries must be two positive patch counts divisible by {scale}")
        merged += grid[0] * grid[1] // scale**2
    _check(merged <= t["sequence_length"], "merged image tokens exceed the sample length")
    if local:
        fields(local, "vision_local", ("patches", "merged_rows"), ("attention_pairs",))
        patches, rows = local["patches"], local["merged_rows"]
        _check(all(type(n) is int and n >= 0 for n in local.values()), "invalid vision_local counts")
        _check(bool(patches) == bool(rows) and rows <= patches, "invalid merged_rows")
        _check(patches <= local.get("attention_pairs", patches) <= patches**2, "invalid attention_pairs")
        _check(rows <= total <= positions, "vision_total_rows must cover local rows and fit the CP microbatch")
        _check(t["cp"] > 1 or rows == total, "vision_total_rows must equal local merged_rows for CP1")
    else:
        _check(not total, "vision_total_rows requires vision_local")
    return opts


def packed_task(raw, structure=None, declaration=None, *, bundle=None):
    """Split homogeneous layout, structural choices, implementation policy and workload."""
    fields(raw, "input", ("training", "hardware", "model"), ("microbenchmarks", "evidence", "schema"))
    train, packing = _training(raw["training"], raw["hardware"])
    batch, length = train["global_batch_size"], train["sequence_length"]
    update = CountedUpdate(Fraction(str(train["effective_tokens_per_step"])), tuple(range(batch)), {})
    task = dict(length=length, global_batch=batch, placement=train)
    counts = dict(packing=packing)
    overrides = raw["model"]
    if bundle is not None:
        structure = bundle.graph.metadata.get("structure")
        declaration = bundle.structure["model"]
    if "row_block" in train:
        validate(bundle is not None and "sources" not in bundle.graph.metadata,
                 "missing_implementation", "training.row_block", required="joint graph bundle")
        positive(train["row_block"], "training.row_block", integer=True)
        _check(train.get("recompute") in (None,"none","full"),"invalid training.recompute")
        path = "training.route_blocks"
        required = {part["layer"] for part in bundle.graph.metadata.get("partitions",()) if part["route"]}
        layers = {str(layer):layer for layer in required}
        routes = train.get("route_blocks",{})
        validate(isinstance(routes,Mapping), "route", path)
        normalized = {}
        for key,matrix in routes.items():
            layer = layers.get(key,key)
            validate(type(layer) is int and layer in required, "route", path, key)
            validate(layer not in normalized, "duplicate_route", path, key)
            normalized[layer] = matrix
        validate(required==normalized.keys(), "missing_route", path, sorted(required-normalized.keys()))
        if required:
            train["route_blocks"] = normalized
        optimizer = train.get("optimizer")
        fields(optimizer, "training.optimizer", ("type","lr"), ("weight_decay","momentum"))
        for key in ("lr","weight_decay","momentum"):
            if key in optimizer and not (type(optimizer[key]) in (int,float) and optimizer[key] == 0):
                positive(optimizer[key], "training.optimizer." + key)
        fields(overrides, "model", ())
        task.update(model=declaration, precision=bundle.structure["inputs"][0].dtype,
                    optimizer=optimizer, loss=bundle.structure["loss"])
    else:
        if declaration is None:
            from .model import ModelAnalyzer
            structure = structure or ModelAnalyzer().structure("flash")
        else:
            controls = {key: declaration.get(key, default) for key, default in _STRUCTURAL.items()}
            validate(structure is not None and all(overrides.get(k,v)==v for k,v in controls.items()),
                     "conflict", "bundle.structure")
            overrides = dict(controls, **overrides)
        options = _options(train, overrides, structure)
        _check(not (packing and "microbatch_head_rows" in packing and "head_rows" in overrides),
               "duplicate head row declaration")
        structural = {key: options.pop(key) for key in _STRUCTURAL}
        counts.update({k: options.pop(k) for k in (
            "document_lengths", "vision_grids", "vision_local", "vision_total_rows", "head_rows")})
        if packing and "head_rows" not in overrides:
            counts["head_rows"] = None
        task.update(model=declaration or dict(kind="flash", **structural), precision="BF16",
                    optimizer=options["optimizer"], loss="cross_entropy", policy=options)
    task["load"] = Workload(length, (Sequence((update,)),), 0, counts, None, "synthetic", None, ())
    return task, train


def access(b, load, update, sources, structure):
    """Count each document separately. Store only source-level logical domains."""
    entries = load.sparse.get("entries", {})
    meta = b.metadata
    width = structure["block_size"]
    tables = meta["tables"] = {}
    attention = meta["attention"] = {}
    # Reuse document masks, especially when packs span many thousands of rows.
    windows = sum(pack.window_pairs(structure["window"]) for pack in update.packs)
    valid_groups = {}
    for p, pack in enumerate(update.packs):
        for doc,valid in enumerate(pack.document_rows()):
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
                validate(blocks in (None,source), "shared_blocks", f"layer.{i}.attention", blocks, source)
                blocks = source
            available = (pos[-1] + 1) // ratio
            ordered, valid = valid_groups[pos[2], pos[3], ratio]
            allowed = set(blocks) if blocks is not None else None
            compressed = tuple(j for j in indices if j < available and j in valid and
                               (allowed is None or j // width in allowed))
            if len(compressed) > structure["topk"] or len(blocks or ()) > structure["blocks"]:
                raise InputError("index_range", f"layer.{i}.attention", pos)
            selected += len(compressed)
            if blocks is None:
                comparisons += bisect_left(ordered, available)
                scans += available
            else:
                scans += width * len(blocks)
                comparisons += sum(j in valid for block in allowed for j in range(width*block, min(width*(block+1), available)))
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
        _check(head is None or head <= local, "head_rows must fit each packed microbatch")
        yield local, cp, local if head is None else head


def packed_counts(shape, workload, training, template, options):
    """Evaluate the document-local causal sums without constructing individual positions."""
    rows, cp, head = shape
    spec, counts = template.metadata["structure"], workload.sparse
    batch = training["micro_batch_size"]
    length = rows * cp // batch
    ends = [offset * length // workload.length for offset in accumulate(counts["document_lengths"], initial=0)]
    docs = tuple(b - a for a, b in pairwise(ends) if b > a)
    shard = rows // batch
    halo = max((end - 1) // shard * shard - start for start, end in pairwise(ends))
    result = dict(tokens=rows, supervised=head, documents=docs, cp=cp, attention={},
                  halo=min(halo, spec["window"] - 1),
                  vision_total_rows=counts["vision_total_rows"])
    local = counts["vision_local"]
    patches = [h*w for h, w in counts["vision_grids"]] * batch
    result.update(patches=local.get("patches", sum(patches)), merged=local.get(
        "merged_rows", sum(patches)//spec["downsample"]**2),
        vision_pairs=local.get("attention_pairs", sum(p*p for p in patches)))
    _check(max(result["merged"], result["vision_total_rows"]) <= rows * cp,
           "merged image tokens exceed the packed microbatch")
    _check(not local or cp > 1 or result["merged"] == result["vision_total_rows"],
           "vision_total_rows must equal local merged_rows for CP1")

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
