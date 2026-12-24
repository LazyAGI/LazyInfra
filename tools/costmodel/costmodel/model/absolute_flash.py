"""Closed-form Flash-1017 training work for a single, homogeneous packed batch.

No token materialization or time inputs. Each block describes one representative
rank. Useful work is summed over the entire sample before any layout or replay.
"""

from math import comb

from .absolute_precision import expert_packet_size, packet, tensor
from .absolute_state import Block, ceildiv, encoded_bytes
from .architectures.flash import H, I, V, STRUCTURE as S, source_map
from .graph import WorkDomain
from .operators.attention import IndexOp, SparseAttentionOp
from .operators.moe import RouterOp
from .operators.residual import MixOp


def _options(t, overrides):
    if not isinstance(overrides, dict):
        raise ValueError("model must be an object")
    ranks = t["world_size"] // t["pp"]
    if t["tp"] != 1:
        raise ValueError("Flash ceiling supports tp=1 only")
    if ranks % t["ep"] or S["experts"] % t["ep"]:
        raise ValueError("ep must divide both the stage rank count and the expert count")
    if S["num_hidden_layers"] % (t["pp"] * t["vpp"]):
        raise ValueError("pp * vpp must divide the Flash layer count")
    if t["sequence_length"] % t["cp"]:
        raise ValueError("sequence_length must be divisible by cp")
    positions = t["sequence_length"] * t["micro_batch_size"]
    defaults = dict(precision="bf16", optimizer="adamw", muon_steps=5, recompute="none",
                    fsdp=ranks, expert_fsdp=ranks // t["ep"], optimizer_shard=False,
                    engram_shards=ranks, engram_trainable=True, engram_offload="none",
                    vision_enabled=bool(overrides.get("vision_grids") or overrides.get("vision_local")),
                    vision_grids=[], vision_local={}, vision_total_rows=0, head_rows=positions//t["cp"],
                    vision_frozen=True, dynamic_ep=False, hybrid_ep_metadata=False, keep_dense_layers=0,
                    keep_expert_layers=0, dense_across=False, dense_grad_accum=False,
                    dense_grad_scope="all",
                    gradient_dtype="fp32", weight_comm="bf16", expert_weight_comm="bf16",
                    ep_dispatch="bf16", document_lengths=[t["sequence_length"]],
                    attention_padding=False, expert_alignment=1, index_cache=True,
                    engram_row_comm="bf16", expert_packet_cache_bytes=0, ep_protocol="assignment",
                    expert_grad_accum=False, router_precision="bf16", output_precision="bf16",
                    gradient_comm="fp32", expert_gradient_comm="fp32", output_forward_precision="bf16",
                    moe_output_in_fp32=False, precision_policy={}, expert_gate_up=False,
                    joint_ce=False, index_projection="hidden", engram_projection="sum")
    unknown = set(overrides) - set(defaults)
    if unknown:
        raise ValueError("unsupported model keys: " + ", ".join(sorted(unknown)))
    opts = dict(defaults, **overrides)
    for key in ("gradient_comm", "expert_gradient_comm"):
        if key not in overrides:
            opts[key] = opts["gradient_dtype"]
    if "output_forward_precision" not in overrides:
        opts["output_forward_precision"] = opts["output_precision"]
    for key, default in defaults.items():
        if type(opts[key]) is not type(default):
            raise ValueError(f"model.{key} must be {type(default).__name__}")
    codecs = ("bf16", "fp8", "fp4")
    floats = ("bf16", "fp32")
    for key, choices in dict(precision=("bf16", "fp8"), optimizer=("adamw", "muon"),
                             dense_grad_scope=("all", "transformer"),
                             index_projection=("hidden", "latent"), engram_projection=("sum", "concat"),
                             gradient_dtype=floats, weight_comm=codecs, ep_protocol=("assignment", "rank", "node"),
                             gradient_comm=floats, expert_gradient_comm=floats,
                             router_precision=floats, output_precision=floats, output_forward_precision=floats,
                             expert_weight_comm=codecs, ep_dispatch=codecs, engram_row_comm=codecs,
                             recompute=("none", "full", "selective"),
                             engram_offload=("none", "optimizer", "full")).items():
        if opts[key] not in choices:
            raise ValueError(f"model.{key} must be one of {choices}")
    for key, size in (("fsdp", ranks), ("expert_fsdp", ranks // t["ep"]), ("engram_shards", ranks)):
        if opts[key] <= 0 or size % opts[key]:
            raise ValueError(f"model.{key} must be a positive divisor of {size}")
    for key in ("keep_dense_layers", "keep_expert_layers"):
        if not 0 <= opts[key] <= S["num_hidden_layers"]:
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
                any(type(n) is not int or n <= 0 or n % S["downsample"] for n in grid)):
            raise ValueError("vision_grids entries must be two positive patch counts divisible by 3")
        merged += grid[0] * grid[1] // S["downsample"]**2
    if merged > t["sequence_length"]:
        raise ValueError("merged image tokens exceed the sample length")
    if not 0 <= opts["head_rows"] <= positions // t["cp"]:
        raise ValueError("head_rows must fit one local microbatch")
    local = opts["vision_local"]
    if local:
        required = {"patches", "merged_rows"}
        if not required <= local.keys() <= required | {"attention_pairs"}:
            raise ValueError("vision_local requires patches, merged_rows and optional attention_pairs")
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


def _prefix(length, ratio, limit):
    """Sum min(floor(i/ratio), limit) over causal positions i=1..length."""
    end = min(length, ratio * limit)
    groups, tail = divmod(end, ratio)
    return ratio * groups * (groups - 1) // 2 + groups * (tail + 1) + (length - end) * limit


def _domains(block, ratio):
    docs = block.model["document_lengths"]
    batch = block.training["micro_batch_size"]
    length = block.training["sequence_length"]
    window = sum(_prefix(n, 1, S["window"]) for n in docs)
    selected = comparisons = scans = groups = 0
    for n in docs if ratio else ():
        groups += n // ratio
        selected += _prefix(n, ratio, S["topk"])
        if ratio == 1:
            size = S["block_size"]
            comparisons += _prefix(n, 1, S["blocks"] * size)
            scans += size * _prefix(n + size - 1, size, S["blocks"])
        else:
            comparisons += _prefix(n, ratio, n)
            scans += _prefix(n, ratio, n)
    slots = window + selected
    if block.model["attention_padding"]:
        slots = length * (S["window"] + (S["topk"] if ratio else 0))
    return dict(window=window*batch, selected=selected*batch, slots=slots*batch,
                comparisons=comparisons*batch, scans=scans*batch, groups=groups*batch)


def _window_halo(lengths, shard):
    """Largest document-local prefix needed by a contiguous CP shard."""
    # The last shard boundary strictly inside a document needs its longest
    # prefix. A boundary at the end belongs to the following document.
    maximum = start = 0
    for length in lengths:
        end = start + length
        boundary = (end - 1) // shard * shard
        maximum = max(maximum, boundary - start)
        start = end
    return min(S["window"] - 1, maximum)


def _attention_kernel(block, name, pairs, scans, heads, width, rows, kv_rows,
                      frozen=False, region=None, partitions=1):
    """Flash-style streaming softmax. dP is shared, QK is internally rebuilt once."""
    local_pairs = ceildiv(scans * heads, partitions)
    domain = WorkDomain(dict(pairs=local_pairs, d=width, rows=rows*heads))
    kernel = SparseAttentionOp()
    work = kernel.work(domain, {}).flops
    rebuild = kernel.rebuild_work(domain).flops
    shape = [rows, heads, width, local_pairs, kv_rows]
    query = rows * heads * width * 2
    library = kv_rows * width * 2
    stats = rows * heads * 4
    text = name == "attention.sparse"
    qid = "attention.q2" if text else name.removesuffix("attention") + "q"
    kid = "attention.kv" if text else name.removesuffix("attention") + "kv"
    output_shape = (rows, heads*width)
    refs = dict(q=tensor(qid, output_shape), kv=tensor(kid, (rows, width if text else heads*width)))
    policy_name = name
    if text and kv_rows > rows:
        refs["global_kv"] = tensor("compressed.kv", (kv_rows-rows, width))
        policy_name += ".csa2" if block.record["attention"]["ratio"] == 2 else ".hybrid"
    block.op("forward", name, work, 2*query + library + stats, shape, "bf16", region,
             inputs=refs, output=tensor(name, output_shape), policy_name=policy_name, native_inputs=False)
    if not frozen:
        upstream = "attention.o1.dx" if text else name.removesuffix("attention") + "o.dx"
        block.op("backward", name + ".grad", 2*work + rebuild,
                 4*query + 2*library + stats, shape, "bf16",
                 inputs=dict(refs, dy=tensor(upstream, output_shape),
                             y=tensor(name, output_shape)),
                 output=tensor(qid + ".dy", output_shape), policy_name=policy_name, native_inputs=False,
                 views={kid + ".dy": refs["kv"]["shape"]})
        block.save_value(qid, region)
        block.save_value(name, region)
        block.save(stats, region)
    block.useful_flops += 4 * width * pairs * heads * (1 if frozen else 3)
    block.workspace(query + library + stats)


def _source_exchange(block, objects, kind, layer, size, gradient=False):
    """Share local slices once per physical destination, including across VPP chunks."""
    pp = block.record["pp_rank"]
    source, visited = objects[kind]
    if pp in visited:
        return False
    visited.add(pp)
    origin = source.record["pp_rank"]
    if origin != pp:
        stride = abs(origin - pp) * block.ranks
        source.comm("forward", kind + ".send", "pp", "p2p", size, 2, stride,
                    target_pp_rank=pp, target_layer=layer,
                    **({"_packet": packet((size//2,))} if gradient else {}))
        if gradient:
            block.comm("backward", kind + ".grad", "pp", "p2p", size, 2, stride,
                       target_pp_rank=origin, target_layer=source.record["layer"], _packet=packet((size//2,)))
    return True


def _attention(block, sources, objects):
    layer = block.record["layer"]
    ratio, kv, index, candidate = sources
    cp, m = block.training["cp"], block.rows
    q, heads, d = S["q_rank"], S["heads"], S["head_width"]
    groups, rank = S["o_groups"], S["o_rank"]
    domain = _domains(block, ratio)
    block.record["attention"] = dict(domain, ratio=ratio, kv_source=kv,
                                     index_source=index, candidate_source=candidate)
    block.linear("attention.q1", m, H, q, "attention", input_id="attention.input")
    block.parameter("attention.gamma", 1, q, matrix=False)
    norm_inputs = dict(x=tensor("attention.q1", (m, q)),
                       gamma=tensor("attention.gamma.weight", (q,), weight=True))
    block.op("forward", "attention.norm", 4*m*q, 4*m*q + 2*q, [m, q], region="attention",
             inputs=norm_inputs, output=tensor("attention.norm", (m, q)))
    block.op("backward", "attention.norm.grad", 9*m*q, 6*m*q + 6*q, [m, q],
             inputs=dict(norm_inputs, dy=tensor("attention.q2.dx", (m, q))),
             output=tensor("attention.q1.dy", (m, q)))
    block.linear("attention.q2", m, q, heads*d, "attention", input_id="attention.norm")
    block.linear("attention.kv", m, H, d, "attention", dtype="bf16", input_id="attention.input")
    rotary = m * (heads + 1) * S["rotary"]
    block.op("forward", "attention.rope", 3*rotary, 4*rotary, [m, heads+1, S["rotary"]],
             region="attention", inputs=dict(x=tensor("rope.slice", (rotary,))),
             output=tensor("rope.rotated", (rotary,)))
    block.op("backward", "attention.rope.grad", 3*rotary, 4*rotary, [m, heads+1, S["rotary"]],
             inputs=dict(dy=tensor("rope.dy", (rotary,))), output=tensor("rope.dx", (rotary,)))
    block.save(2*m*H + 4*m, "attention")
    for name in ("attention.q1", "attention.norm", "attention.kv"):
        block.save_value(name, "attention")
    halo = _window_halo(block.model["document_lengths"], block.training["sequence_length"] // cp)
    if halo:
        size = 2 * halo * d * block.training["micro_batch_size"]
        block.comm("forward", "window.halo", "cp", "p2p", size, 2, region="attention",
                   _packet=packet((size//(2*d), d)))
        block.comm("backward", "window.halo.grad", "cp", "p2p", size, 2, _packet=packet((size//(2*d), d)))
        block.save(size, "attention")
    if ratio:
        total_kv = domain["groups"] * d * 2
        if layer == kv:
            block.linear("attention.compressed", m, H, d, dtype="bf16", input_id="attention.input")
            objects["kv"] = block, set()
        if _source_exchange(block, objects, "kv", layer, ceildiv(total_kv, cp), True):
            block.comm("forward", "compressed.kv", "cp", "all_gather", total_kv, cp,
                       _packet=packet((domain["groups"], d), identity="compressed.kv",
                                      source="attention.compressed"))
            block.comm("backward", "compressed.dkv", "cp", "reduce_scatter", total_kv, cp,
                       _packet=packet((domain["groups"], d)))
            if cp > 1 and total_kv:
                block.save_value("compressed.kv")
            else:
                block.save(total_kv)
        if candidate is not None:
            if layer == candidate:
                objects["candidate"] = block, set()
            size = m * S["blocks"] * 4
            if _source_exchange(block, objects, "candidate", layer, size):
                block.save(size)
        if layer == index:
            objects["index"] = block, set()
            width = S["index_heads"] * S["index_width"]
            replay = None if block.model["index_cache"] else "index"
            latent = block.model["index_projection"] == "latent"
            key_width = S["index_width"] if latent else width
            size = domain["groups"] * key_width * 2
            # With CP1 the local K projection already is the entire key bank.
            key_name = "index.k" if latent and cp == 1 else "index.keys"
            inputs = dict(q=tensor("index.q", (m, width)),
                          k=tensor(key_name, (domain["groups"], key_width)))
            if latent:
                block.linear("index.q", m, q, width, replay, frozen=True, dtype="bf16",
                             input_id="attention.norm")
                block.linear("index.weights", m, H, S["index_heads"], replay, frozen=True,
                             dtype="bf16", input_id="attention.input")
                inputs["weights"] = tensor("index.weights", (m, S["index_heads"]))
                if layer == kv:
                    objects["index.keys"] = block, set()
                    block.shared_keys = {}
                    block.linear("index.k", ceildiv(domain["groups"], cp), d, key_width, replay,
                                 frozen=True, dtype="bf16", useful_rows=domain["groups"])
                else:
                    block.shared_keys = objects["index.keys"][0].shared_keys
            else:
                for part in ("q", "k"):
                    block.linear("index." + part, m, H, width, replay, frozen=True, dtype="bf16",
                                 input_id="attention.input")
            if not latent or _source_exchange(block, objects, "index.keys", layer, ceildiv(size, cp)):
                block.comm("forward", "index.keys", "cp", "all_gather", size, cp, region=replay,
                           _packet=packet((domain["groups"], key_width), identity="index.keys", source="index.k"))
            scans = ceildiv(S["index_heads"] * domain["scans"], cp)
            dims = WorkDomain(dict(pairs=scans, d=S["index_width"], m=m))
            block.op("forward", "index.scan", IndexOp().work(dims, {}).flops,
                     2*m*width + size + 4*m*S["topk"], [m, width, scans], "bf16", replay,
                     inputs=inputs,
                     output=tensor("index.selected", (0,)), native_inputs=False)
            block.useful_flops += 2 * width * domain["comparisons"]
            block.workspace(2*m*width + size)
        size = m * S["topk"] * 4
        if _source_exchange(block, objects, "index", layer, size):
            block.save(size)
    _attention_kernel(block, "attention.sparse", domain["window"] + domain["selected"],
                      domain["slots"], heads, d, m, m + domain["groups"],
                      region="attention", partitions=cp)
    block.linear("attention.o1", m*groups, heads*d//groups, rank, "attention", matrices=groups,
                 input_id="attention.sparse", dy_id="attention.o2.dx")
    block.linear("attention.o2", m, groups*rank, H, "attention", input_id="attention.o1")
    block.save_value("attention.o1", "attention")


def _expert_routes(block, node_size):
    """Expected distinct destinations when six different experts are drawn uniformly."""
    m, ep = block.rows, block.training["ep"]
    experts, choices = S["experts"], S["choices"]
    protocol = block.model["ep_protocol"]
    if ep == 1:
        return []
    if protocol == "assignment":
        return [("", ep, 1, m*choices)]

    def destinations(groups):
        all_routes = comb(experts, choices)
        misses = comb(experts - experts//groups, choices)
        return ceildiv(m * groups * (all_routes - misses), all_routes)

    if protocol == "rank" or ep <= node_size or node_size == 1:
        return [("", ep, 1, destinations(ep))]
    if ep % node_size:
        raise ValueError("node EP protocol requires full equal-sized nodes")
    nodes = ep // node_size
    # One lane per local GPU. Remote vectors fan out to the destination ranks
    # inside the node. Reverse exchange sums partial outputs before the NIC.
    return [(".node", nodes, node_size, destinations(nodes)),
            (".local", node_size, 1, destinations(ep))]


def _experts(block, node_size):
    m, ep = block.rows, block.training["ep"]
    experts, choices = S["experts"], S["choices"]
    local = experts // ep
    assignments = m * choices
    # Uniform counts with the remainder distributed cyclically over EP ranks.
    low, extra = divmod(assignments, local)
    alignment = block.model["expert_alignment"]
    padded = alignment * (extra*ceildiv(low + 1, alignment) + (local - extra)*ceildiv(low, alignment))
    block.record["experts"] = dict(local=local, assignments=assignments, padded=padded,
                                   rows_min=low, rows_max=low + int(extra > 0))
    router_dtype = block.model["router_precision"]
    block.linear("router", m, H, experts, "moe", dtype=router_dtype, input_id="moe.input")
    counts = RouterOp().work(WorkDomain(dict(m=m, e=experts, k=choices)), {}).counts
    block.op("forward", "router.topk", sum(counts.values()), encoded_bytes(m*experts, router_dtype) + 8*assignments,
             [m, experts, choices], inputs=dict(scores=tensor("router", (m, experts), router_dtype)),
             output=tensor("routes", (assignments,), "fp32"))
    block.save(8*assignments)
    if block.model["hybrid_ep_metadata"]:
        # Agree on the EP group's maximum local rows before gathering the
        # padded bool map. Symmetric ranks have the same m. Backward uses
        # the dispatch handle, while full recomputation builds a fresh one.
        slots = ceildiv(m, 16) * 16
        block.comm("forward", "expert.token_max", "ep", "all_reduce", 8, ep, region="moe",
                   reduction="max", dtype="int64")
        block.comm("forward", "expert.routing_map", "ep", "all_gather",
                   slots * experts * ep, ep, region="moe", dtype="bool")
        if ep > 1:
            block.workspace(slots * experts * (1 + ep),
                            ("forward", "backward") if block.replay("moe") else ("forward",))
    elif block.model["dynamic_ep"]:
        block.comm("forward", "expert.counts", "ep", "all_to_all", 4*experts, ep)
    routes = _expert_routes(block, node_size)
    # Without an exchange the permutation writes the padded GEMM input
    # directly and the combine reads the local GEMM output.
    shape = (assignments if routes else padded, H)
    result = 2 * shape[0] * H
    dispatch = result + 8*assignments
    block.workspace(2 * dispatch)
    source = "expert.permuted"
    block.op("forward", "expert.permute", assignments, 2*m*H + dispatch, shape, region="moe",
             inputs=dict(x=tensor("moe.input", (m, H))), output=tensor(source, shape))
    for suffix, group, stride, vectors in routes:
        payload = encoded_bytes(vectors * H, block.model["ep_dispatch"]) + 8*assignments
        target = "expert.input" if suffix != ".node" else "expert.node_input"
        block.comm("forward", "expert.dispatch" + suffix, "ep", "all_to_all",
                   payload, group, stride, region="moe",
                   _packet=packet((vectors, H), codec=block.model["ep_dispatch"], metadata=8*assignments,
                                  source=source, identity=target, expanded_shape=(padded, H)))
        source = target
        block.comm("backward", "expert.dispatch.grad" + suffix, "ep", "all_to_all",
                   2*vectors*H, group, stride, _packet=packet((vectors, H)))
    block.save_value(source, "moe")
    block.save(2*m*H, "moe")  # Shared expert input
    for kind, rows, matrices in (("expert", padded, local), ("shared", m, 1)):
        routed = kind == "expert"
        useful = (assignments if routed else m) * block.training["cp"]
        fused = routed and block.model["expert_gate_up"]
        projections = {"gate_up": 2*I} if fused else {"gate": I, "up": I}
        inputs = {}
        for name, width in projections.items():
            projection = kind + "." + name
            block.linear(projection, rows, H, width, "moe", matrices=matrices,
                         expert=routed, useful_rows=useful, input_id=source if routed else "moe.input",
                         muon_parts=2 if fused else 1)
            inputs[name] = tensor(projection, (rows, width))
        block.op("forward", kind + ".swiglu", 3*rows*I, 6*rows*I, [rows, I], region="moe",
                 inputs=inputs, output=tensor(kind + ".swiglu", (rows, I)))
        block.op("backward", kind + ".swiglu.grad", 8*rows*I, 10*rows*I, [rows, I],
                 inputs=dict(inputs, dy=tensor(kind + ".down.dx", (rows, I))),
                 output=tensor(kind + ".swiglu.dx", (rows, 2*I) if fused else (2, rows, I)),
                 views={kind + "." + key + ".dy": (rows, width) for key, width in projections.items()})
        block.linear(kind + ".down", rows, I, H, "moe", matrices=matrices,
                     expert=routed, useful_rows=useful, input_id=kind + ".swiglu")
        for value in (*projections, "swiglu"):
            block.save_value(kind + "." + value, "moe")
        if routed:
            source = "expert.down"
            for suffix, group, stride, vectors in reversed(routes):
                target = "expert.return" if suffix != ".local" else "expert.node_return"
                block.comm("forward", "expert.combine" + suffix, "ep", "all_to_all",
                           2*vectors*H, group, stride, region="moe",
                           _packet=packet((vectors, H), source=source, identity=target,
                                          expanded_shape=(assignments, H)))
                source = target
                grad_source = "expert.node_grad" if suffix == ".local" else "expert.inverse"
                grad_target = "expert.node_grad" if suffix == ".node" else "expert.down.dy"
                block.comm("backward", "expert.combine.grad" + suffix, "ep", "all_to_all",
                           2*vectors*H, group, stride,
                           _packet=packet((vectors, H), source=grad_source, identity=grad_target,
                                          expanded_shape=(padded, H)))
            block.save_value(source, "moe")
            output_width = 4 if block.model["moe_output_in_fp32"] else 2
            block.op("forward", "expert.combine", (2*choices - 1)*m*H, result + output_width*m*H,
                     shape, region="moe", inputs=dict(x=tensor(source, shape)),
                     output=tensor("expert.combine", (m, H), "fp32" if output_width == 4 else "bf16"))
            block.op("backward", "expert.inverse", 4*assignments*H, 4*result + 4*m*H, shape,
                     inputs=dict(dy=tensor("shared.down.dy", (m, H)), x=tensor(source, shape)),
                     output=tensor("expert.inverse" if routes else "expert.down.dy", shape))


def engram_references(training, model):
    """Local sparse lookups for one microbatch, including padded concat slots."""
    batch, cp = training["micro_batch_size"], training["cp"]
    if model.get("engram_projection") == "concat":
        rows = training["sequence_length"] * batch // cp
        return rows * (S["gram"] - 1) * S["gram_heads"]
    refs = sum(max(0, n - offset) for n in model["document_lengths"] for offset in range(1, S["gram"]))
    return ceildiv(refs * S["gram_heads"] * batch, cp)


def _engram(block, length):
    """Sparse requests and updates, including the owner-side CPU path."""
    opts, t, m = block.model, block.training, block.rows
    width, shards = S["table_width"], opts["engram_shards"]
    trainable = opts["engram_trainable"]
    host = opts["engram_offload"]
    owned_rows = ceildiv(length, shards)
    params = owned_rows * width
    refs = engram_references(t, opts)
    concat = opts["engram_projection"] == "concat"
    columns = (S["gram"] - 1) * S["gram_heads"] if concat else 1
    input_width = width * columns
    output_width = H * (S["streams"] + 1) if concat else H
    steps = t["global_batch_size"] // (t["dp"] * t["micro_batch_size"])
    touched = min(owned_rows, t.get("max_engram_references", refs) * steps * (block.ranks // shards))
    weights = 2*params
    grad = encoded_bytes(touched * width, opts["gradient_dtype"]) + 8*touched if trainable else 0
    state = 12*params if trainable else 0
    rec = block.record
    rec["parameters"] += length * width
    rec["parameter_groups"]["engram"] = dict(elements=length*width, trainable=length*width if trainable else 0,
                                               shards=shards, owner_rows=owned_rows,
                                               references=refs, touched_rows=touched)
    rec["parameter_bytes"] += weights if host != "full" else 0
    if host == "none":
        rec["gradient_bytes"] += grad
        rec["optimizer_bytes"] += state
    else:
        rec["host_bytes"] += grad + state + (weights if host == "full" else 0)
    request = refs*8
    response = encoded_bytes(refs*width, opts["engram_row_comm"])
    block.comm("forward", "engram.request", "dp", "all_to_all", request, shards)
    if host == "full":
        block.comm("forward", "engram.ids", "host", "p2p", request, 2, direction="d2h")
        block.comm("forward", "engram.rows", "host", "p2p", response, 2, direction="h2d",
                   _packet=packet((refs, width), codec=opts["engram_row_comm"]))
    block.comm("forward", "engram.reply", "dp", "all_to_all", response, shards,
               _packet=packet((refs, width), codec=opts["engram_row_comm"], identity="engram.reply"))
    block.op("forward", "engram.lookup", refs*width, request + 4*refs*width + 2*m*input_width,
             [refs, width, m], inputs=dict(values=tensor("engram.reply", (refs, width))),
             output=tensor("engram.lookup", (m, input_width)))
    block.save_value("engram.lookup")
    block.save(request)
    block.workspace(2*(request + 2*refs*width))
    if not trainable:
        block.linear("engram.gate", m, input_width, output_width, "engram", dtype="bf16",
                     input_grad=False, input_id="engram.lookup")
        return
    sparse_grad = encoded_bytes(refs*width, opts["gradient_dtype"]) + request
    sparse_packet = packet((refs, width), opts["gradient_dtype"], metadata=request)
    block.comm("sync", "engram.replicas", "dp", "all_reduce", grad, block.ranks//shards, shards,
               _packet=packet((touched, width), opts["gradient_dtype"], metadata=8*touched))
    if host != "none":
        block.comm("backward", "engram.grad.offload", "host", "p2p", sparse_grad, 2, direction="d2h",
                   _packet=sparse_packet)
        if host == "optimizer":
            block.comm("optimizer", "engram.refresh", "host", "p2p", 2*touched*width, 2,
                       direction="h2d", timing="after", _packet=packet((touched, width)))
    else:
        block.op("optimizer", "engram.adamw", 16*touched*width, 26*touched*width + grad,
                 [touched, width], inputs=dict(gradient=tensor("engram.gradient", (touched, width),
                                                             opts["gradient_dtype"])),
                 output=tensor("engram.updated", (touched, width)))
    block.comm("backward", "engram.grad", "dp", "all_to_all", sparse_grad, shards, _packet=sparse_packet)
    block.op("backward", "engram.scatter", refs*width, 2*m*input_width + sparse_grad,
             [refs, width, m], inputs=dict(dy=tensor("engram.gate.dx", (m, input_width))),
             output=tensor("engram.scatter", (refs, width), opts["gradient_dtype"]))
    block.linear("engram.gate", m, input_width, output_width, "engram", dtype="bf16", input_id="engram.lookup")


def _transformer(block, sources, objects, node_size):
    m, streams = block.rows, S["streams"]
    coefficients = streams**2 + 2*streams
    block.save(2*m*streams*H)
    block.linear("mhc.projection", m, streams*H, coefficients, "mix", dtype="bf16")
    mix = WorkDomain(dict(m=m, h=H, s=streams, rounds=S["iterations"]))
    work = sum(MixOp().work(mix, {}).counts.values())
    shape = [m, H, streams, S["iterations"]]
    mix_inputs = dict(x=tensor("residual.input", (m, streams, H)),
                      coefficients=tensor("mhc.projection", (m, coefficients)))
    block.op("forward", "mhc.mix", work, 2*m*(2*streams+1)*H, shape, region="mix",
             inputs=mix_inputs, output=tensor("mhc.mix", (m, H)))
    block.op("backward", "mhc.mix.grad", 2*work, 4*m*(2*streams+1)*H, shape,
             inputs=dict(mix_inputs, dy=tensor("mhc.mix.dy", (m, H))),
             output=tensor("mhc.mix.grad", (m, streams, H)))
    block.save(4*m*coefficients, "mix")
    lengths = dict(S["engram"])
    layer = block.record["layer"]
    if layer in lengths:
        _engram(block, lengths[layer])
    _attention(block, sources, objects)
    _experts(block, node_size)
    size = m * H * (streams + 2)
    block.op("forward", "residual.add", size, 6*size, [m, H, streams], region="mix",
             inputs=dict(state=tensor("residual.input", (m, streams, H)),
                         expert=tensor("expert.combine", (m, H)), shared=tensor("shared.down", (m, H))),
             output=tensor("residual.output", (m, streams, H)))
    block.op("backward", "residual.reduce", m*H*(streams-1), 2*m*H*(streams+1), [m, H, streams],
             inputs=dict(dy=tensor("residual.dy", (m, streams, H))), output=tensor("shared.down.dy", (m, H)))


def _vision(block):
    if not block.model["vision_enabled"]:
        return
    grids = block.model["vision_grids"]
    frozen = block.model["vision_frozen"]
    patch, width = 3*S["patch"]**2, S["vision_width"]
    heads, inner = S["vision_heads"], S["vision_intermediate"]
    sizes = [h*w for h, w in grids]
    batch = block.training["micro_batch_size"]
    rows, pairs = batch * sum(sizes), batch * sum(n*n for n in sizes)
    merged = rows // (S["downsample"]**2)
    local = block.model["vision_local"]
    parts = 1
    if local:
        rows, merged = local["patches"], local["merged_rows"]
        pairs = local.get("attention_pairs", 0)
        parts = block.training["cp"]

    total = block.model["vision_total_rows"] if local else merged

    def project(name, m, k, n, source, dy_id=None):
        if not total:
            block.parameter(name, k, n, frozen=frozen, inactive=True)
            return
        useful = total if name == "vision.project" else m*parts
        block.linear(name, m, k, n, frozen=frozen, input_grad=name != "vision.patch",
                     useful_rows=useful, dtype="bf16", input_id=source, dy_id=dy_id)
        if m and not frozen:
            if source == "patches":
                block.save(m*k*2)
            else:
                block.save_value(source)

    project("vision.patch", rows, patch, width, "patches")
    source = "vision.patch"
    for layer in range(S["vision_layers"]):
        name = f"vision.{layer}."
        project(name + "q", rows, width, width, source)
        project(name + "kv", rows, width, width, source)
        if rows:
            _attention_kernel(block, name + "attention", pairs*parts, pairs, heads, width//heads,
                              rows, rows*heads, frozen=frozen)
        project(name + "o", rows, width, width, name + "attention", name + "up.dx")
        project(name + "up", rows, width, inner, name + "o", name + "down.dx")
        project(name + "down", rows, inner, width, name + "up")
        source = name + "down"
    if rows:
        block.op("forward", "vision.merge", (rows-merged)*width, 2*(rows+merged)*width,
                 [rows, merged, width], inputs=dict(x=tensor(source, (rows, width))),
                 output=tensor("vision.merge", (merged, width)))
        block.workspace(2*rows*(3*width+inner))
    project("vision.project", merged, width, H, "vision.merge")
    if total and parts > 1:
        buffer = 2*total*H
        block.comm("forward", "vision.features", "cp", "all_reduce", buffer, parts,
                   _packet=packet((total, H), source="vision.project", identity="vision.features"))
        if not frozen:
            block.comm("backward", "vision.features.grad", "cp", "all_reduce", buffer, parts,
                       _packet=packet((total, H), identity="vision.project.dy", expanded_shape=(merged, H)))
        block.workspace(buffer, ("forward",) if frozen else ("forward", "backward"))


def _embedding(block):
    m = block.rows
    block.parameter("embedding", V, H, matrix=False)
    block.op("forward", "embedding", 0, m*(8+4*H), [m, V, H], "bf16",
             inputs=dict(rows=tensor("embedding.rows", (m, H))), output=tensor("embedding", (m, H)))
    block.op("backward", "embedding.scatter", m*H, m*(8+6*H), [m, V, H],
             inputs=dict(dy=tensor("embedding.dy", (m, H))),
             output=tensor("embedding.scatter", (m, H), block.model["gradient_dtype"]))
    block.save(8*m)
    _vision(block)


def _head(block):
    rows = block.rows
    selected = block.model["head_rows"]
    m = max(1, selected)
    block.op("forward", "head.reduce", rows*H*(S["streams"]-1), 2*rows*H*(S["streams"]+1),
             [rows, S["streams"], H], inputs=dict(x=tensor("residual.output", (rows, S["streams"], H))),
             output=tensor("head.reduce", (rows, H)), views={"head.selected_rows": (m, H)})
    source = "head.reduce"
    if selected < block.rows:
        source = "head.selected"
        block.op("forward", "head.select", block.rows, 4*m*H + 8*m + block.rows, [block.rows, m, H],
                 inputs=dict(x=tensor("head.selected_rows", (m, H))), output=tensor(source, (m, H)))
        block.op("backward", "head.scatter", 0, 2*(m+block.rows)*H + 8*m, [m, block.rows, H],
                 inputs=dict(dy=tensor("head.output.dx", (m, H))), output=tensor("head.dx", (block.rows, H)))
        block.save(8*m)
        block.workspace(2*block.rows*H)
    block.linear("head.output", m, H, V, dtype=block.model["output_precision"], input_id=source,
                 forward_dtype=block.model["output_forward_precision"], matrix=False,
                 useful_rows=selected*block.training["cp"], dx_first=block.model["joint_ce"])
    logits = encoded_bytes(m*V, block.model["output_precision"])
    scores = dict(logits=tensor("head.output", (m, V), block.model["output_precision"]))
    block.op("forward", "loss.cross_entropy", 3*m*V, logits + 12*m, [m, V],
             inputs=scores, output=tensor("loss", (m,), "fp32"))
    block.op("backward", "loss.grad", 2*m*V, 2*logits + 12*m, [m, V],
             inputs=scores, output=tensor("head.output.dy", (m, V), block.model["output_precision"]))
    block.save_value(source)
    block.save(12*m)
    block.save_value("head.output")


def build_flash_workload(config):
    """Return per-rank, per-microbatch blocks plus one global useful FLOP count."""
    training = config["training"]
    model = _options(training, config.get("model", {}))
    node_size = config.get("hardware", {}).get("gpus_per_node", 8)
    layers = [Block(training, model, -1, "embedding")]
    _embedding(layers[0])
    shared = {}
    for layer, sources in enumerate(source_map()):
        block = Block(training, model, layer, "transformer")
        _transformer(block, sources, shared, node_size)
        layers.append(block)
    layers.append(Block(training, model, S["num_hidden_layers"], "head"))
    _head(layers[-1])
    if model["expert_packet_cache_bytes"]:
        remaining = [model["expert_packet_cache_bytes"]] * training["pp"]
        shape = Block.group_shape("expert", layers[1].groups["expert"]["elements"])
        size = expert_packet_size(model, shape)
        for block in reversed(layers[1:-1]):
            if block.record["layer"] >= S["num_hidden_layers"] - model["keep_expert_layers"]:
                continue
            rank = block.record["pp_rank"]
            if size and size <= remaining[rank]:
                remaining[rank] -= size
                block.packet_cache = size
    blocks = [layer.finish() for layer in layers]
    batches = training["global_batch_size"] // training["micro_batch_size"]
    assumptions = [
        "Flash-1017, TP=1, homogeneous packs, no auxiliary prediction head.",
        "Uniform routing, CP-mean causal work, cached source libraries.",
        "Contiguous CP shards use the largest document-local window halo at a shard boundary.",
        "Frozen index; complete ratio-2 scan, ratio-1 visible capped candidate blocks, streamed softmax.",
        "BF16 resident weights and activations; FP32 master and optimizer state; sparse Engram gradients.",
        "Full replay retains shared source KV, routing and table rows. Selective replay covers attention.",
        "Streaming memory traffic counts compulsory reads/writes. Matrix optimizer averages whole matrix assignments.",
    ]
    warnings = [
        "Missing route, candidate, table-hit and kernel manifests. Assumed maximal distinct sparse lookups, "
        "balanced shards and no allocator overhead.",
        "Workspace is a per-block estimate. Imbalanced shards, bucket prefetch and runtime scratch are unmeasured.",
    ]
    if model["ep_protocol"] == "assignment":
        assumptions.append("Each expert assignment carries one hidden vector.")
    else:
        assumptions.append("EP combines vectors per destination using uniform sampling without replacement; "
                           "node mode includes local fan-out and reduction. No routing trace is assumed.")
    if model["hybrid_ep_metadata"] and training["ep"] > 1:
        assumptions.append("HybridEP MAX and bool routing-map gather use local rows as the symmetric "
                           "group maximum. Full replay rebuilds metadata; host synchronization is unpriced.")
    if model["engram_offload"] != "none":
        warnings.append("Engram includes host transfer payloads. CPU lookup, update and queue service are unpriced.")
    if model["optimizer"] == "muon":
        assumptions.append("Muon covers trainable hidden matrices; embeddings, head, normalization and tables use AdamW.")
    if model["expert_packet_cache_bytes"]:
        if size:
            assumptions.append("Each rank retains complete packets from its last layers for backward reuse.")
        else:
            warnings.append("Expert packet cache disabled: forward and backward wire encodings differ.")
    if model["head_rows"] < layers[-1].rows:
        assumptions.append("Head uses the specified supervised rows per rank and microbatch; an empty shard emits one dummy row.")
    if model["vision_local"]:
        assumptions.append("Vision projection uses the CP group row total. Other vision work extrapolates "
                           "the local shard. CP sums projected features and, when trainable, their gradients.")
        if model["vision_local"]["patches"] and "attention_pairs" not in model["vision_local"]:
            warnings.append("Partial vision workload: image boundaries missing. Vision attention pair FLOPs excluded.")
    elif model["vision_enabled"]:
        assumptions.append("Vision runs per CP replica with separate full attention per image; projection follows vision freeze.")
        if not model["vision_grids"]:
            warnings.append("No vision grids supplied. Only resident vision state is counted.")
    return dict(blocks=blocks, model=model, model_flops=batches * sum(x.useful_flops for x in layers),
                pipeline_bytes=2 * layers[0].rows * H * S["streams"],
                pipeline_shape=[layers[0].rows, S["streams"], H],
                assumptions=assumptions, warnings=warnings)
