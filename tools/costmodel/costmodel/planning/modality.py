"""Physical plan for packed modality decoders, with explicit TP and weight rematerialization."""

from collections import defaultdict
from itertools import chain
from math import lcm, prod

from ..common.contracts import check, freeze, validate_fields
from ..hardware.specification import positive
from .elementwise import narrow_rms_norm, rms_norm_steps, rotary_steps
from .streams import StreamPlan


def _ceil(n, d):
    return (n + d - 1) // d


def _blocks(graph):
    """Use logical module boundaries. Keep the front end and the head separate."""
    layers = defaultdict(list)
    current = -1
    for node in graph.calls:
        if node.op in ("Parameter", "Input"):
            continue
        _, marker, suffix = node.module.partition(".layers.")
        if marker:
            current = int(suffix.split(".", 1)[0])
        elif current != -1:
            current = "loss"
        layers[current].append(node)

    # Interleave branches at the TP boundaries. Both normalization
    # outputs must exist before a packed gather and both projections
    # must finish before the matching reduce-scatter.
    def step(node):
        if node.op == "RMSNorm":
            return 0 if "input_layernorm" in node.module else 5
        if node.op == "Add":
            return 4 if "attn_residual" in node.module else 8
        if node.op == "JointAttention":
            return 2
        if node.op == "SpatialQKNorm":
            return 1.5
        if node.module.endswith(("o_proj", "o_proj_mot_gen")):
            return 3
        if node.module.endswith("down_proj"):
            return 7
        return 6 if ".mlp" in node.module else 1

    for key, nodes in layers.items():
        if key not in (-1, "loss"):
            nodes.sort(key=lambda node: (step(node), "_mot_gen" not in node.module))
    return layers


def _packed_mask(segments, tile):
    """Visible pairs and active tiles for packed [generated, other] token order.

    Each independent document has a causal prefix, one bidirectional image,
    and a causal suffix. Only generated queries may read generated keys.
    """
    generated = 0
    text = sum(image for _, image, _ in segments)
    pairs = 0
    blocks = set()
    for before, image, after in segments:
        other = before + after
        pairs += other * (other + 1) // 2 + image * (before + image)
        if tile:
            for q in range(text // tile, _ceil(text + other, tile)) if other else ():
                blocks.update((q, k) for k in range(text // tile, q + 1))
            for q in range(generated // tile, _ceil(generated + image, tile)) if image else ():
                blocks.update((q, k) for k in range(generated // tile, _ceil(generated + image, tile)))
                if before:
                    blocks.update((q, k) for k in range(text // tile, _ceil(text + before, tile)))
        generated += image
        text += other
    return pairs, len(blocks) * tile**2 if tile else pairs


def _extents(sample, tile):
    total = positive(sample["tokens"], "tokens", integer=True)
    check(
        type(sample.get("effective_tokens", total)) is int
        and 0 <= sample.get("effective_tokens", total) <= total,
        "invalid effective token count",
    )
    generation, vision = sample["generation"], sample["vision"]
    check(
        all(type(x) is int and x >= 0 for x in (generation, vision, sample["images"]))
        and generation + vision <= total,
        "invalid packed image counts",
    )
    segments = sample.get("segments")
    if segments:
        check(
            all(len(s) == 3 and all(type(n) is int and n >= 0 for n in s) for s in segments),
            "expected (prefix, generated, suffix) per document",
        )
        check(
            sum(s[1] for s in segments) == generation
            and sum(s[1] > 0 for s in segments) == sample["images"],
            "inconsistent image segments",
        )
        documents = tuple(map(sum, segments))
        pairs, issued = _packed_mask(segments, tile)
    else:
        check(not tile, "block sparse masking requires document segments")
        documents = sample.get("documents", (total,))
        pairs = issued = sample.get("pairs", sum(n * (n + 1) // 2 for n in documents))
    check(
        sum(documents) == total and all(type(n) is int and n > 0 for n in documents),
        "invalid packed lengths",
    )
    check(type(pairs) is int and 0 <= pairs <= sum(n * n for n in documents), "invalid attention mask")
    return dict(
        understanding=total - generation,
        generation=generation,
        vision=vision,
        condition_rows=sample["images"] if sample.get("condition_per_image") else generation,
        pairs=pairs,
        issued_pairs=issued,
        tile=tile,
        tokens=total,
    )


def _resolve(dim, sizes):
    if isinstance(dim, int):
        return dim
    if dim.name == "mul":
        return prod(_resolve(d, sizes) for d in dim.args)
    return sizes[dim.name]


def _projections(nodes):
    """Bind co-issued Linear projections. Preserve every logical node id."""
    packet = defaultdict(list)
    for node in nodes:
        name = node.module
        prefix, _, suffix = name.rpartition(".")
        if node.op == "Linear" and suffix.startswith(("q_proj", "k_proj", "v_proj")):
            name = prefix + ".qkv" + suffix[6:]
        if node.op == "Linear" and suffix in ("gate_proj", "up_proj"):
            name = prefix + ".input"
        packet[name].append(node)
    return tuple(tuple(group) for group in packet.values())


def _rematerialization(commands, tp):
    """GTP packets in consumption order. QKV and gate/up each share a weight."""
    packets = []
    for command in commands:
        first = command[0]
        if first.op in ("Embedding", "Linear") and first.module.startswith("language_model."):
            size = sum(prod(n.inputs["weight"].spec.shape) for n in command)
            packets.append((first.id.index, size // tp))
    return packets


def _parameters_in_registration_order(graph, layers, tp, gtp):
    """Recreate the decoder's contiguous parameter buffers from structural shapes.

    QKV and the two gated inputs are single parameters to the buffer allocator.
    Registration order differs from the call order (the visual front end is
    registered after the decoder). Return owner, size and rematerialization flag.
    """
    weights = graph.parameters

    def entry(layer, *names):
        count = sum(prod(weights[name + ".weight"].shape) for name in names)
        check(count % (tp * gtp) == 0, "indivisible weight shard")
        return layer, count // (tp * gtp), gtp > 1

    def replicated(layer, name):
        yield layer, prod(weights[name + ".weight"].shape), False
        if name + ".bias" in weights:
            yield layer, prod(weights[name + ".bias"].shape), False

    prefix = "language_model.model."
    yield entry(-1, prefix + "embed_tokens")
    for layer in range(len(layers) - 2):
        block = prefix + f"layers.{layer}."
        yield from replicated(layer, block + "input_layernorm")
        attention = block + "self_attn."
        for suffix in ("", "_mot_gen"):
            yield entry(layer, *(attention + p + "_proj" + suffix for p in "qkv"))
        for suffix in ("", "_mot_gen"):
            yield entry(layer, attention + "o_proj" + suffix)
        for suffix in ("", "_mot_gen"):
            for axis in ("", "_hw"):
                for p in "qk":
                    yield from replicated(layer, attention + p + "_norm" + axis + suffix)
        for suffix in ("", "_mot_gen"):
            if suffix:
                yield from replicated(layer, block + "input_layernorm" + suffix)
            yield from replicated(layer, block + "post_attention_layernorm" + suffix)
            mlp = block + "mlp" + suffix + "."
            yield entry(layer, mlp + "gate_proj", mlp + "up_proj")
            yield entry(layer, mlp + "down_proj")
    for suffix in ("", "_mot_gen"):
        yield from replicated("loss", prefix + "norm" + suffix)
    yield entry("loss", "language_model.lm_head")
    for module in (
        "vision_model",
        "fm_modules.timestep_embedder",
        "fm_modules.fm_head",
        "fm_modules.vision_model_mot_gen",
        "fm_modules.noise_scale_embedder",
    ):
        if module.endswith("fm_head"):
            parts = (".0", ".2")
        elif module.endswith("embedder"):
            parts = (".mlp.0", ".mlp.2")
        else:
            parts = (".embeddings.patch_embedding", ".embeddings.dense_embedding")
        for suffix in parts:
            yield from replicated("loss" if module.endswith("fm_head") else -1, module + suffix)


def gradient_buckets(graph, layers, tp, gtp, dp, training):
    """Reverse registration order. Flush only after a complete parameter.

    A bucket is eligible after *all* its parameter producers have fired on
    the last accumulation pass, even when it spans nonadjacent modules.
    """
    # The data-replica group excludes the weight-shard axis. Replicated
    # and rematerialized weights share this group's flat DDP buffer.
    replicas = dp // gtp
    limit = training.get("gradient_bucket_elements", max(40000000, 1000000 * replicas))
    positive(limit, "gradient_bucket_elements", integer=True)
    overlap = training.get("overlap_grad_reduce", False)
    params = list(_parameters_in_registration_order(graph, layers, tp, gtp))
    order = {layer: i for i, layer in enumerate(layers)}
    buckets = []
    align = lcm(replicas, 128)
    size, owner, requires_shard = 0, None, False
    for layer, n, remat in reversed(params):
        if owner is None or order[layer] < order[owner]:
            owner = layer
        requires_shard |= remat
        size = _ceil(size, 64) * 64 + n
        if overlap and size >= limit:
            buckets.append((owner, _ceil(size, align) * align, requires_shard))
            size, owner, requires_shard = 0, None, False
    if size:
        buckets.append((owner, _ceil(size, align) * align, requires_shard))
    return buckets


def _matrix_steps(command, rows, tp, backward, accumulate):
    """Separate GEMMs for output, input and weight gradients."""
    node = command[0]
    out = sum(n.inputs["weight"].spec.shape[0] for n in command)
    dims = node.inputs["weight"].spec.shape[1:]
    k = prod(dims)
    language = node.module.startswith("language_model.")
    if language:
        if node.module.endswith(("down_proj", "o_proj", "o_proj_mot_gen")):
            k //= tp
        else:
            out //= tp
    base = dict(name=node.op, dtype="bf16", gemm="bf16", flops=2 * rows * out * k)
    # The data and activations are BF16. Fused accumulation reads an
    # existing FP32 parameter gradient and writes the updated value.
    activation = 2 * rows * (out + k)
    if not backward:
        yield dict(base, matrix_shape=(rows, out, k), bytes=activation + 2 * k * out)
        return
    if not node.module.endswith((".patch_embedding", "_embedder.mlp.0")):
        yield dict(base, direction="dx", matrix_shape=(rows, k, out), bytes=activation + 2 * k * out)
    yield dict(
        base,
        direction="dw",
        matrix_shape=(out, k, rows),
        bytes=activation + (8 if accumulate and language else 2) * k * out,
    )


def _spatial_normalization(node, sizes, tp, backward, max_blocks):
    rows, width = node.outputs.entries[0][1].spec.shape
    tokens = _resolve(rows, sizes)
    if not tokens:
        return
    half = node.inputs["time"].spec.shape[0]
    heads = width // (2 * half * tp)
    # Each time/space slice has a stride of two normalized widths. The
    # packed implementation passes a contiguous input to each normalizer.
    for part in ("time", "spatial"):
        count = tokens * heads
        if not backward:
            yield dict(name="NormLayout", pass_name=part, dtype="bf16", bytes=4 * count * half, flops=0)
        yield from narrow_rms_norm(count, half, max_blocks, backward=backward)
    if backward:
        yield dict(
            name="NormLayout", pass_name="join", dtype="bf16", bytes=4 * tokens * width // tp, flops=0
        )


def _attention_layout(node, sizes, tp, backward):
    """Packed sequence-major BF16 projections to a contiguous BHSD backend."""
    rows = sizes["tokens"]
    tile = sizes["tile"]
    padded = _ceil(rows, tile) * tile
    q = node.attrs["heads"] * node.attrs["width"] // tp
    kv = node.attrs["kv_heads"] * node.attrs["width"] // tp

    def move(stage, size):
        return dict(name="AttentionLayout", pass_name=stage, dtype="bf16", bytes=size, flops=0)

    if backward:
        if padded != rows:
            # SliceBackward zero-initializes a full gradient then copies
            # the true prefix into it. The result is already contiguous.
            yield move("zero_dout", 2 * padded * q)
        yield move("copy_dout", 4 * rows * q)
        return
    for name, width in (("q", q), ("k", kv), ("v", kv)):
        if width > node.attrs["width"]:
            yield move("transpose_" + name, 4 * rows * width)
        if padded != rows:
            yield move("zero_" + name, 2 * (padded - rows) * width)
            yield move("concat_" + name, 4 * padded * width)


def _joint_attention(node, sizes, tp, backward):
    """Charge the active square blocks and their unfused gradient reductions.

    Each query head owns its dK/dV contributions until the final GQA
    reduction. This schedule uses FP32 partials, LSE and delta. K and V
    themselves are stored once per KV head. Repeated requests to adjacent
    sparse tiles count against L2 and need not reach HBM.
    """
    heads = node.attrs["heads"] // tp
    kv_heads = node.attrs["kv_heads"] // tp
    dim = node.attrs["width"]
    tile = sizes["tile"]
    tokens = _ceil(sizes["tokens"], tile) * tile if tile else sizes["tokens"]
    rows = tokens * heads
    queries = rows * dim
    keys = tokens * kv_heads * dim
    pairs = sizes["issued_pairs"] * heads
    visible = sizes["pairs"] * heads
    base = dict(name="JointAttention", dtype="bf16", scalar_issue=True)
    if not tile:
        yield dict(
            base,
            flops=(10 if backward else 4) * pairs * dim,
            useful=(8 if backward else 4) * visible * dim,
            vector_flops=(7 if backward else 5) * pairs,
            bytes=(12 if backward else 4) * (queries + keys),
            sfu_ops=pairs,
        )
        return

    yield from _attention_layout(node, sizes, tp, backward)
    variant = f"block_attention.bf16.d{dim}.g{heads // kv_heads}.t{tile}."
    streamed_rows = pairs // tile
    streamed = 4 * dim * streamed_rows
    if not backward:
        # QK, online max/exp/sum, rescale the output accumulator and add PV.
        volume = 4 * (queries + keys) + 4 * rows
        yield dict(
            base,
            pass_name="forward",
            kernel_variant=variant + "forward",
            flops=4 * pairs * dim,
            useful=4 * visible * dim,
            bytes=volume,
            l2_bytes=max(volume, 4 * queries + streamed + 4 * rows),
            vector_flops=5 * pairs + queries + 2 * rows,
            sfu_ops=pairs + 2 * rows,
        )
        if heads > 1:
            yield dict(
                name="AttentionLayout",
                pass_name="transpose_out",
                dtype="bf16",
                bytes=4 * sizes["tokens"] * heads * dim,
                flops=0,
            )
        return

    # delta_i = dot(out_i, dout_i). Both matrix kernels then recompute
    # scores and dP independently. dQ has one output product; dK/dV two.
    vector = dict(name="JointAttention", dtype="fp32", scalar_issue=True)
    yield dict(
        vector,
        pass_name="delta",
        kernel_variant=variant + "delta",
        flops=2 * queries - rows,
        bytes=4 * queries + 4 * rows,
        workspace=4 * rows,
    )
    dq = 6 * queries + 4 * keys + 8 * rows
    yield dict(
        base,
        pass_name="dq",
        kernel_variant=variant + "dq",
        flops=6 * pairs * dim,
        useful=4 * visible * dim,
        bytes=dq,
        l2_bytes=max(dq, 6 * queries + streamed + 8 * rows),
        vector_flops=6 * pairs,
        sfu_ops=pairs,
    )
    partial = 8 * queries
    dkv = 4 * (queries + keys) + 8 * rows + partial
    yield dict(
        base,
        pass_name="dkdv",
        kernel_variant=variant + "dkdv",
        flops=8 * pairs * dim,
        useful=4 * visible * dim,
        bytes=dkv,
        l2_bytes=max(dkv, 4 * keys + streamed + 8 * streamed_rows + partial),
        vector_flops=6 * pairs,
        sfu_ops=pairs,
        workspace=partial,
    )
    yield dict(
        vector,
        pass_name="reduce",
        kernel_variant=variant + "reduce",
        flops=2 * (queries - keys),
        bytes=partial + 4 * keys,
    )


def _primitive(command, sizes, tp, phase, sp):
    """Local BF16 matrix work and FP32 scalar work, without any stream ordering."""
    node = command[0]
    backward = phase == "backward"
    hidden = node.outputs.entries[0][1].spec.shape
    rows, width = _resolve(hidden[0], sizes), hidden[1]
    name = node.op
    if name == "MixedLoss":
        n = sizes["generation"] * node.inputs["velocity"].spec.shape[1]
        return dict(
            name=name, dtype="fp32", scalar_issue=True, flops=(3 if backward else 5) * n, bytes=6 * n
        )
    if name == "Embedding":
        return dict(name=name, dtype="fp32", flops=0, bytes=4 * rows * width)
    if name in ("SpatialQKNorm", "SwiGLU"):
        width //= tp
    elif sp and name in ("Add", "RMSNorm"):
        # The sequence is packed generation first. Only the intersection
        # with a rank's contiguous sequence slice is local.
        start, end = sp
        offset = 0 if hidden[0].name == "generation" else sizes["generation"]
        rows = max(0, min(end, offset + rows) - max(start, offset))
    if name == "RMSNorm":
        if not rows:
            return dict(name=name, dtype="fp32", bytes=0, flops=0)
        (fused,) = rms_norm_steps(rows, width, backward=backward)
        return fused
    operations, operands = {
        "Add": (1, 3),
        "VisualMerge": (0, 2),
        "MergeBranches": (0, 2),
        "Condition": (1, 3),
        "SiLU": (4, 2),
        "SwiGLU": (5, 3),
        "SpatialQKNorm": (7, 2),
    }[name]
    count = 2 if backward else 1
    return dict(
        name=name,
        dtype="fp32",
        scalar_issue=True,
        flops=count * rows * width * operations,
        bytes=2 * count * rows * width * operands,
    )


def _cross_entropy(rank, plan, peers, label, rows, vocab, collective):
    """In-place TP cross entropy with online (max, denominator, target) statistics."""
    tp = len(peers)
    n = rows * vocab // tp
    stats = rows * 3 * 4
    stage = dict(dtype="fp32", scalar_issue=True)
    if label[2] == "backward":
        # The saved gradient already occupies the logits storage.
        plan.emit(rank, dict(stage, name="CrossEntropyScale", flops=n, bytes=4 * n + 4 * rows), label)
        return
    first = plan.emit(
        rank, dict(stage, name="CrossEntropyStats", flops=4 * n, bytes=2 * n + stats + 8 * rows), label
    )
    gather = collective(peers, "all_gather", tp * stats, label)
    last = plan.emit(
        rank, dict(stage, name="CrossEntropy", flops=4 * n, bytes=4 * n + tp * stats + 12 * rows), label
    )
    plan.reserve(rank, stats, first, last)
    if gather is not None:
        plan.reserve(rank, tp * stats, gather, last)


def _cost_signature(command, layer):
    """Discard instance identities but preserve all local work determinants."""

    def shapes(ports):
        return tuple((key, ref.spec.shape, ref.spec.dtype) for key, ref in ports.items() if ref)

    return tuple(
        (
            node.op,
            node.module.replace(f".layers.{layer}.", ".layers.*.", 1),
            node.attrs,
            shapes(node.inputs),
            shapes(node.outputs),
        )
        for node in command
    )


class _DecoderPlan:
    """Compile the rank-independent part of one update after binding the topology."""

    def __init__(self, graph, training, device, batches):
        self.training = training
        world = positive(training["world_size"], "world_size", integer=True)
        tp = self.tp = positive(training["tp"], "tp", integer=True)
        gtp = self.gtp = positive(training.get("gtp", 1), "gtp", integer=True)
        check(world % (tp * gtp) == 0, "invalid tensor or weight-shard group")
        dp = world // tp
        mbs = positive(training["micro_batch_size"], "micro_batch_size", integer=True)
        check(batches and all(len(batch) == dp for batch in batches), "missing rank inputs")
        check(len(batches) * mbs * dp == training["global_batch_size"], "inconsistent global batch")
        self.sp = training.get("sequence_parallel", True) and tp > 1
        self.accumulate = training.get("fused_weight_gradients", False) and gtp == 1
        self.prefetch_updates = training.get("overlap_param_gather", False) and dp > gtp
        layers = _blocks(graph)
        self.hidden = graph.parameters["language_model.model.embed_tokens.weight"].shape[1]
        self.vocab = graph.parameters["language_model.lm_head.weight"].shape[0]
        inner = graph.parameters["language_model.model.layers.0.mlp.up_proj.weight"].shape[0]
        check(self.vocab % tp == 0 and inner % tp == 0, "indivisible linear width")
        attn = next(n for n in graph.calls if n.op == "JointAttention")
        check(
            attn.attrs["heads"] % tp == 0 and attn.attrs["kv_heads"] % tp == 0,
            "incompatible attention split",
        )
        self.heads = attn.attrs["heads"]
        self.norm_blocks = None
        if "spatial_transform" in training:
            transform = training["spatial_transform"]
            validate_fields(transform, "spatial_transform", ("implementation", "max_gradient_ctas"))
            check(transform["implementation"] == "eager_three_axis", "unknown spatial transform")
            self.norm_blocks = positive(transform["max_gradient_ctas"], "max_gradient_ctas", integer=True)
            check(
                attn.attrs["width"] % 8 == 0 and attn.attrs["width"] <= 256,
                "incompatible three-axis rotary width for narrow normalization",
            )
        self.attention_width = 2 * (self.heads + attn.attrs["kv_heads"]) * attn.attrs["width"]
        self.gate_width = 3 * inner
        self.rc = training.get("recompute_layers", 0)
        check(type(self.rc) is int and 0 <= self.rc <= len(layers) - 2, "invalid checkpoint depth")
        self.commands = {layer: _projections(nodes) for layer, nodes in layers.items()}
        self.packets = {
            layer: _rematerialization(seq, tp) if gtp > 1 else [] for layer, seq in self.commands.items()
        }
        self.replicated = sum(
            prod(p.shape)
            for name, p in graph.parameters.items()
            if not name.startswith("language_model.") or "norm" in name
        )
        self.plan = StreamPlan(device, world)
        self.buckets = gradient_buckets(graph, layers, tp, gtp, dp, training)
        self.ready = defaultdict(list)
        self.needed = defaultdict(list)
        for index, (layer, n, sharded) in enumerate(self.buckets):
            self.ready[layer].append((n, sharded))
            self.needed[layer].append(index)
        tile = training.get("attention_block_size", 0)
        check(type(tile) is int and tile >= 0, "invalid attention_block_size")
        self.batches = [[freeze(_extents(sample, tile)) for sample in batch] for batch in batches]
        check(
            not self.sp or all(s["tokens"] % tp == 0 for batch in self.batches for s in batch),
            "sequence parallelism needs padded token counts divisible by tp",
        )
        templates = {}
        self.keys = {}
        for layer, commands in self.commands.items():
            for pos, command in enumerate(commands):
                signature = _cost_signature(command, layer)
                self.keys[layer, pos] = templates.setdefault(signature, len(templates))
        self.work = {}

    def primitives(self, layer, position, sizes, backward, interval):
        command = self.commands[layer][position]
        if command[0].op not in ("Add", "RMSNorm"):
            interval = None
        key = (self.keys[layer, position], sizes, backward, interval)
        if key not in self.work:
            node = command[0]
            if node.op == "SpatialQKNorm" and self.norm_blocks is not None:
                ops = _spatial_normalization(node, sizes, self.tp, backward, self.norm_blocks)
            elif node.op == "JointAttention":
                ops = _joint_attention(node, sizes, self.tp, backward)
                if self.norm_blocks is not None:
                    rotate = rotary_steps(
                        sizes["tokens"],
                        self.heads // self.tp,
                        node.attrs["kv_heads"] // self.tp,
                        node.attrs["width"],
                        backward=backward,
                    )
                    ops = chain(ops, rotate) if backward else chain(rotate, ops)
            elif node.op in ("Linear", "PatchProjection"):
                rows = _resolve(node.outputs.entries[0][1].spec.shape[0], sizes)
                ops = _matrix_steps(command, rows, self.tp, backward, self.accumulate) if rows else ()
            else:
                phase = "backward" if backward else "forward"
                ops = (_primitive(command, sizes, self.tp, phase, interval),)
            self.work[key] = tuple(freeze(op) for op in ops if op["bytes"] or op["flops"])
        return self.work[key]


class _RankUpdate:
    """Dependencies, checkpoint lifetimes and outstanding transfers of one rank."""

    def __init__(self, decoder, rank):
        self.decoder = decoder
        self.plan = decoder.plan
        self.rank = rank
        tp, gtp = decoder.tp, decoder.gtp
        self.data, self.lane = divmod(rank, tp)
        self.peers = tuple(range(self.data * tp, (self.data + 1) * tp))
        replicas = tuple(range(self.lane, self.plan.world, tp))
        self.owners = replicas[self.data // gtp * gtp : (self.data // gtp + 1) * gtp]
        self.shard_group = replicas[self.data % gtp :: gtp]
        self.syncs = {}
        self.saved = {}
        self.fetched = {}

    def collective(self, team, kind, volume, label, stream="main", after=()):
        if len(team) <= 1 or not volume:
            return None
        op = dict(
            name=kind,
            collective=kind,
            domain="tp" if team == self.peers else "dp",
            bytes=volume,
            group_size=len(team),
            stride=team[1] - team[0],
        )
        return self.plan.emit(self.rank, op, label, team=team, stream=stream, after=after)

    def prefetch(self, team, size, label, stream):
        current = self.plan.streams.get((self.rank, "main"))
        deps = () if current is None else (current,)
        return self.collective(team, "all_gather", 2 * size, label, stream=stream, after=deps)

    def start_bucket(self, i):
        if i in self.fetched or i < 0:
            return
        owner, size, _ = self.decoder.buckets[i]
        self.fetched[i] = self.prefetch(self.shard_group, size, (0, owner, "update"), "weights")

    def await_parameters(self, layer):
        # Gather the preceding update at its first forward use with one
        # bucket of lookahead. A nonadjacent visual parameter may pull a
        # later bucket forward.
        for i in reversed(self.decoder.needed[layer]):
            self.start_bucket(i)
            self.plan.join(self.rank, (self.fetched[i],))
            self.start_bucket(i - 1)

    def pack(self, label, full, tokens):
        # Restore the complete sequence, apply a local permutation and
        # slice the sequence shard. Autograd inverts the permutation.
        if self.decoder.sp and not self.decoder.training.get("prepacked", False):
            self.collective(self.peers, "all_gather", full, label)
            if label[2] != "backward":
                for fields in (24, 8, 8, 1, 1, 1, 1, 1):
                    self.collective(self.peers, "all_gather", fields * tokens, label)
        self.plan.emit(self.rank, dict(name="Pack", dtype="fp32", bytes=2 * full, flops=0), label)

    def scatter_gradient(self, label, row, size, residual):
        # Embeddings and the vocabulary head retain parameter precision.
        volume = (4 if residual else 2) * size
        reduced = self.collective(
            self.owners, "reduce_scatter", volume, (*label, "remat"), stream="remat_gradient", after=(row,)
        )
        self.plan.reserve(self.rank, volume, row, reduced)
        self.syncs["remat_gradient"] = reduced

    def gradients(self, wave, layer, finished):
        overlap = self.decoder.training.get("overlap_grad_reduce")
        stream = "gradient" if overlap else "main"
        for size, sharded in self.decoder.ready[layer]:
            deps = (finished, self.syncs["remat_gradient"]) if sharded else (finished,)
            reduced = self.collective(
                self.shard_group,
                "reduce_scatter",
                4 * size,
                (wave, layer, "gradient"),
                stream=stream,
                after=deps,
            )
            if reduced is not None:
                self.syncs[stream] = reduced

    def update(self, wave):
        local = sum(n for _, n, _ in self.decoder.buckets)
        state = local // len(self.shard_group)
        # BF16 weight, FP32 gradient and sharded FP32 master and moments.
        self.plan.reserve(self.rank, 6 * local + 12 * state)
        after = tuple(self.syncs.values())
        # The visual stem, flow head and norm scales are replicated.
        # Rematerialized matrices have already scattered gradients to owners.
        for group in (self.peers, self.owners):
            done = self.collective(
                group, "all_reduce", 4 * self.decoder.replicated, (wave, -1, "finalize"), after=after
            )
            if done is not None:
                after = (done,)
        self.plan.emit(
            self.rank,
            dict(name="AdamW", dtype="fp32", flops=15 * state, bytes=30 * state),
            (wave, -1, "optimizer"),
            after=after,
        )
        if not self.decoder.prefetch_updates:
            for layer, size, _ in self.decoder.buckets:
                self.collective(self.shard_group, "all_gather", 2 * size, (wave, layer, "update"))

    def issue(self, label, command, ops, sizes, schedule, starts, loaded):
        """Order one command after its inputs and keep its restored weight through dW."""
        _, layer, phase = label
        backward = phase == "backward"
        node = command[0]
        key = node.id.index
        deps = ()

        def gather(i):
            loaded[i] = self.prefetch(self.owners, schedule[i][1], label, "remat_load")

        if key in starts and not (backward and node.op == "Embedding"):
            i = starts[key]
            if i not in loaded:
                gather(i)
            deps = (loaded[i],)
            if self.decoder.training.get("prefetch_weights", True) and i + 1 < len(schedule):
                gather(i + 1)
        if node.op == "MixedLoss":
            _cross_entropy(
                self.rank,
                self.plan,
                self.peers,
                label,
                sizes["tokens"],
                self.decoder.vocab,
                self.collective,
            )
        emit_label = (*label, *(n.id.index for n in command))
        row = None
        workspace = {}
        for op in ops:
            row = self.plan.emit(self.rank, op, emit_label, after=deps)
            if "workspace" in op:
                workspace[op["pass_name"]] = op["workspace"], row
            if op.get("pass_name") == "dkdv":
                delta, produced = workspace.pop("delta")
                self.plan.reserve(self.rank, delta, produced, row)
            if op["name"] == "RMSNorm.finalize":
                partial, produced = workspace.pop("dgamma_part")
                self.plan.reserve(self.rank, partial, produced, row)
        for size, produced in workspace.values():
            self.plan.reserve(self.rank, size, produced, row)
        if key in starts:
            i = starts[key]
            size = schedule[i][1]
            if row is None:
                # A locally empty branch must still follow the group schedule.
                empty = dict(name="EmptyBranch", dtype="fp32", flops=0, bytes=4 * size if backward else 0)
                row = self.plan.emit(self.rank, empty, emit_label, after=deps)
            if i in loaded:
                self.plan.reserve(self.rank, 2 * size, loaded[i], row)
            if backward:
                self.scatter_gradient(label, row, size, layer not in (-1, "loss"))
        if node.module == "language_model.lm_head":
            if backward:
                logits = sizes["tokens"] * self.decoder.vocab // self.decoder.tp
                self.plan.reserve(self.rank, 2 * logits, self.saved.pop("logits"), row)
            else:
                self.saved["logits"] = row

    def visit(self, wave, sizes, layer, phase):
        decoder = self.decoder
        label = (wave, layer, phase)
        residual = layer not in (-1, "loss")
        backward = phase == "backward"
        full = 2 * decoder.hidden * sizes["tokens"]
        interval = None
        if decoder.sp:
            width = sizes["tokens"] // decoder.tp
            interval = (self.lane * width, (self.lane + 1) * width)
        schedule = decoder.packets[layer]
        if backward:
            schedule = schedule[::-1]
        starts = {key: i for i, (key, _) in enumerate(schedule)}
        loaded = {}
        if layer == -1 and backward:
            self.pack(label, full, sizes["tokens"])
            if decoder.sp:
                self.collective(self.peers, "all_gather", full, label)
        # Each pair of projections operates on the same normalized input.
        # Gather it once and reduce the two outputs together. Backward
        # traverses both boundaries in reverse.
        before = ("self_attn.q_proj_mot_gen", "mlp_mot_gen.gate_proj")
        after = ("self_attn.o_proj", "mlp.down_proj")
        if backward:
            before, after = after, before
        commands = decoder.commands[layer]
        positions = range(len(commands))
        for position in reversed(positions) if backward else positions:
            command = commands[position]
            node = command[0]
            head = node.module == "language_model.lm_head"
            flow = node.module == "fm_modules.fm_head.0" and not backward and sizes["generation"]
            if decoder.sp and (
                head or flow or node.op == "MergeBranches" or residual and node.module.endswith(before)
            ):
                self.collective(self.peers, "all_gather", full, label)
            ops = decoder.primitives(layer, position, sizes, backward, interval)
            self.issue(label, command, ops, sizes, schedule, starts, loaded)
            if residual and node.module.endswith(after) or backward and head:
                self.collective(self.peers, "reduce_scatter" if decoder.sp else "all_reduce", full, label)
            if node.op == "Embedding" and not backward:
                self.collective(self.peers, "all_reduce", full, label)
        if layer == -1 and not backward:
            self.pack(label, full, sizes["tokens"])
        return self.plan.streams[self.rank, "main"]

    def microbatch(self, wave, sizes):
        decoder = self.decoder
        tokens = sizes["tokens"]
        tile = sizes["tile"]
        padded = _ceil(tokens, tile) * tile if tile else tokens
        tape = 2 * (padded * decoder.attention_width + tokens * decoder.gate_width) // decoder.tp
        if tile:
            tape += 4 * padded * decoder.heads // decoder.tp
        part = 2 * sizes["tokens"] * decoder.hidden // (decoder.tp if decoder.sp else 1)
        saved = {}
        for layer in decoder.commands:
            if not wave and decoder.prefetch_updates:
                self.await_parameters(layer)
            saved[layer] = len(self.plan.rows)
            self.visit(wave, sizes, layer, "forward")
        for layer in reversed(decoder.commands):
            residual = layer not in (-1, "loss")
            checkpoint = residual and layer < decoder.rc
            if checkpoint:
                replayed = len(self.plan.rows)
                self.visit(wave, sizes, layer, "recompute")
            finished = self.visit(wave, sizes, layer, "backward")
            if residual:
                self.plan.reserve(self.rank, part + (0 if checkpoint else tape), saved[layer], finished)
                if checkpoint:
                    self.plan.reserve(self.rank, tape, replayed, finished)
            if wave + 1 == len(decoder.batches):
                self.gradients(wave, layer, finished)


def plan_modalities(graph, training, device, batches):
    """Each batch lists one input description per TP group, in group order."""
    decoder = _DecoderPlan(graph, training, device, batches)
    for rank in range(decoder.plan.world):
        update = _RankUpdate(decoder, rank)
        for wave, batch in enumerate(decoder.batches):
            update.microbatch(wave, batch[update.data])
        update.update(len(decoder.batches) - 1)
    return decoder.plan
