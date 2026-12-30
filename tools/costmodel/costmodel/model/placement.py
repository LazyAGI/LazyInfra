"""Local tensor, storage and communication demands for symmetric, counted workloads."""
from collections import defaultdict
from copy import copy
from dataclasses import replace
from math import comb, prod

from ..common.contracts import InputError, check, count, require, validate, validate_fields as fields
from ..common.encoding import byte_size
from ..planning.attention import (
    packed_attention, pair_context_sources, rotary_passes, sparse_mqa, sparse_window, vector_index,
)
from ..planning.dense_update import dense_packet
from ..planning.elementwise import grouped_transpose, masked_output, weighted_swiglu_steps
from ..planning.expert_update import expert_packets
from ..planning.matrix import staged_simt_issue, tiled_gemm
from ..planning.projection_tiles import geometry as projection_geometry, stream_tiles
from ..planning.streamed_loss import stream_loss
from ..planning.table_update import sinkhorn_update
from ..planning.vocabulary import (
    attach_row_costs, balance_rows, bounded_loss, endpoint_rows, head_geometry, select_rows,
)
from .operators.optimizer import muon_products, norm_work
from .precision import BITS, PrecisionCompiler, conversion_cost, layout, validate_policy, workspace_peak


def _ceil(n, d):
    return (n+d-1)//d


def _unit_elements(unit, shards, gradients=False):
    shapes = unit["shapes"]
    if gradients:
        shapes = (s for s, trainable in zip(shapes, unit["trainable"]) if trainable)
    return sum(_ceil(s[0], shards) * shards * prod(s[1:]) for s in shapes)


def _owner_exchange(move, elements, shards, dtype, *, accumulate=False):
    """Route destination-major gradient slices, then reduce at each owner.

    The existing scatter codec describes a full input and one returned
    shard. The exchange itself needs an additional full receive buffer
    before the shard decoder. Pack into the send cast when it exists.
    """
    check(elements % shards == 0, "owner exchange requires equal gradient slices")
    width = BITS[dtype] // 8
    size = elements * width
    check(move["bytes"] == size, "owner exchange requires an uncompressed dense wire")
    local = elements // shards
    move.update(collective="all_to_all", receive_buffer_bytes=size)
    if not move["before"]:
        move["before"] = [dict(name="expert.owner.pack", shape=(elements,), dtype=dtype,
                               bytes=2*size, flops=0)]
    output = "fp32" if accumulate else dtype
    target = local*(BITS[output]//8)
    reduce = dict(name="expert.owner.reduce", shape=(local,), dtype="fp32", output=output,
                  flops=local*(shards-1), bytes=size+target, temporary_bytes=target)
    move["after"] = [reduce, *move["after"]]


def _copy_bucket(move, dtype, elements, shards):
    """Materialize flat input and restore parameter-major layout after a gather.

    A codec that already materializes a separate packet can pack or split as
    part of that pass. Aliased identity conversions need an explicit copy.
    """
    width = BITS[dtype] // 8
    for side, action, count in (("before", "pack", elements // shards), ("after", "split", elements)):
        if not move[side]:
            move[side] = [dict(name="fsdp." + action, shape=(count,), dtype=dtype,
                               bytes=2 * count * width, flops=0)]


def _tensor(ref, values, ep):
    if ref.value_id in values:
        return values[ref.value_id]
    spec = ref.spec
    shape = spec.shape
    if spec.parameter and spec.parameter.category == "routed":
        shape = (shape[0] // ep, *shape[1:])
    return dict(shape=shape, dtype=spec.dtype.lower(), id=ref.value_id, weight=bool(spec.parameter))


def _packed_experts(compiler):
    """Separate codecs, cached parameter casts and encoded epilogues need split storage."""
    for phase in ("forward", "recompute", "dx", "dw"):
        rule = compiler.resolve("expert.gate", phase)
        if rule != compiler.resolve("expert.up", phase) or rule.get("cache_weights"):
            return False
        if rule.get("output", {}).get("format") in ("fp4", "fp8", "e4m3", "e5m2", "e2m1"):
            return False
    return True


def _paired_view(node, first, values, phase):
    """Bind the other logical output to a slice of the same physical launch."""
    ref = first.outputs.entries[0][1]
    other = node.outputs.entries[0][1]
    check(ref.spec.shape == other.spec.shape, "incompatible paired outputs")
    if phase in ("forward", "dw"):
        check(first.inputs["x"].value_id == node.inputs["x"].value_id, "paired projections require the same input")
    values[other.value_id] = dict(values[ref.value_id], id=other.value_id, folded_dx=phase == "dx")


_DISPATCH_FP8 = dict(format="e4m3", group=32, scale_dtype="ue8m0")


def _scale_layout(rows, width, experts):
    """Rearrange 1x32 scale bytes into independently aligned 128-row expert tiles."""
    blocks = (_ceil(rows, 128)+experts-1)*_ceil(width, 128)*512
    groups = rows*(width//32)
    search = experts.bit_length()
    # One int32 location per row, obtained by searching the expert offsets.
    # Positions are reused for all channels of the same row.
    return (
        dict(name="expert.dispatch.scale_clear", shape=(blocks,), dtype="fp32", flops=0,
             bytes=blocks, temporary_bytes=blocks),
        dict(name="expert.dispatch.scale_rows", shape=(rows,), dtype="fp32", flops=rows*search,
             bytes=4*(rows+experts+1), temporary_bytes=4*rows),
        dict(name="expert.dispatch.scale_map", shape=(rows, width//32), dtype="fp32",
             flops=groups, bytes=4*rows+2*groups))


def _paired_shape(inputs, shape, phase):
    # X is shared, weights and upstream gradients are concatenated on N.
    # dX contracts over 2N, producing just one tensor of the original width.
    if phase == "backward":
        return (*shape[:-1], 2*shape[-1])
    for port in ("w", "dy"):
        if port in inputs:
            arg = inputs[port]
            *prefix, width = arg["shape"]
            inputs[port] = dict(arg, shape=(*prefix, 2*width), id=None)
    return shape if phase == "dx" else (*shape[:-1], 2*shape[-1])


def _weighted_activation(result, op, rows, width):
    """Keep the input edges of fused intermediates for both backward consumers."""
    check(len(result["ops"]) == 1 and not result["spans"], "fusion requires native activation storage")
    if op in ("SwiGLU", "RouteScaleGrad"):
        # The unweighted activation and scaled dY are never written out.
        # Alias all producers so their lifetimes extend through the last use.
        result.update(alias=True, ops=[], material_bytes=0)
        result["audit"].update(bytes=0, flops=0)
        return
    check(result["output"]["dtype"] == ("fp32" if op == "GateGrad" else "bf16"),
          "clamped weighted activation requires FP32 scores and BF16 features")
    forward, scores, pair = weighted_swiglu_steps(rows, width)
    kernel = {"RouteScale": forward, "GateGrad": scores, "SwiGLUGrad": pair}[op]
    result["ops"][0].update(kernel)
    result["audit"].update(bytes=kernel["bytes"], flops=kernel["flops"])
    if op == "GateGrad":
        result["material_bytes"] = 4*rows


def _materialize_output(result, node, phase, grouped):
    """The consumer needs a second allocation even if the logical reshape is a view."""
    output = result["output"]
    shape, dtype = output["shape"], output["dtype"]
    check(dtype in ("bf16", "fp32"), "explicit layout needs a dense floating output")
    width = BITS[dtype]//8
    if grouped:
        dims = node.domain.dims
        rows = dims["rows"]
        check(len(set(rows)) == 1, "batched projection requires equally sized groups")
        physical = ((len(rows), dims["n"], dims["k"]) if phase == "dw"
                    else (rows[0], len(rows), shape[-1]))
        check(prod(shape) == prod(physical), "invalid grouped projection geometry")
        copies = list(grouped_transpose(physical, dtype, width, weight=phase == "dw"))
    else:
        copies = list(masked_output(shape, dtype, width))
    if not copies:
        return
    first = len(result["ops"])
    # Transpose chunks share one destination. The fill updates a clone in place.
    last = first+len(copies)-1 if grouped else first
    result["spans"].append(("workspace", prod(shape)*width, result["write_index"], last))
    result["ops"].extend(copies)
    result["write_index"] = first
    result["workspace_bytes"] = workspace_peak(result["spans"])


def _compute(compiler, values, node, role, phase, policy, ep, meta, caps, reduction=None, *, head_rows=None):
    inputs, refs = {}, {}
    discrete = []
    folded = 0
    extra = 0
    for key, ref in node.inputs.items():
        if not hasattr(ref, "spec"):
            continue
        if node.op == "GradSum" and values.get(ref.value_id, {}).get("folded_dx"):
            folded += 1
            continue
        if ref.spec.dtype.lower() not in BITS:
            storage = values.get(ref.value_id, {})
            extra += storage.get("storage_bytes", byte_size(ref.spec.shape, ref.spec.dtype))
            discrete.append(ref.value_id)
        else:
            port = {"weights": "w", "keys": "k", "compressed": "global_kv"}.get(key.name, str(key))
            inputs[port] = _tensor(ref, values, ep)
            refs[port] = ref
    output = node.outputs.entries[0][1]
    shape = output.spec.shape
    domain = node.domain.dims
    if caps["lookup"]:
        # Sparse table reads and scatter writes touch the referenced rows only.
        if "table" in inputs:
            inputs["table"] = dict(inputs["table"], shape=shape)
        else:
            shape = (domain["refs"],domain["width"])
    shared_reads = {}
    def gather(port, name, shape):
        inputs[port] = dict(inputs[port], shape=shape)
        if meta["cp"] > 1:
            encoding = compiler.resolve(name, phase, dict(output="bf16"))["output"]
            inputs[port].update(dtype=encoding["format"], encoding=encoding)
        if prod(shape):
            shared_reads[refs[port].value_id] = name, inputs[port]

    if caps["scan"]:
        gather("k", "index.keys", (meta[f"global_groups.{node.attrs['layer']}"], inputs["k"]["shape"][1]))
    if caps["sparse"] and "global_kv" in inputs and meta["cp"] > 1:
        gather("global_kv", "compressed.kv", (meta["attention"][caps["ratio"]]["groups"], meta["head_width"]))
    cost = node.work.flops if "pairs" in domain else node.work.flops or sum(node.work.counts.values())
    # A query shard contributes to the entire gathered KV bank. Sum all
    # contributions on the source stage before returning the local CP slice.
    if caps["sparse"] and node.attrs.get("target") == "compressed" and meta["cp"] > 1:
        shape = inputs["global_kv"]["shape"]
    elif reduction:
        shape = reduction
        require(all(tuple(t["shape"]) == shape for t in inputs.values()), "gradient_shape", node.id, pending=True)
        cost = (len(inputs)-1) * prod(shape)
    matrix = "k" in domain and "n" in domain
    if caps["routed"] and not caps["combine"]:
        rows, padded = meta["experts"]["assignments"], meta["experts"]["padded"]
        if matrix:
            cost = cost * padded // rows
        if len(shape) == 3 and phase == "dw":
            shape = (shape[0] // ep, *shape[1:])
        elif len(shape) == 2 and shape[0] == rows:
            shape = (padded, shape[1])
    logical_shape = shape
    pair = caps.get("paired_projection")
    if pair:
        shape = _paired_shape(inputs, shape, phase)
        cost *= 2
        if pair == "expert" and phase in ("forward", "recompute") and policy.get("reuse_dispatch_fp8"):
            inputs["x"] = dict(inputs["x"], dtype="fp8", encoding=_DISPATCH_FP8, id=None)
    if (matrix and caps["routed"] and phase in ("forward", "recompute")
            and policy.get("expert_packet_layout") == "mma"):
        # The receive kernel writes the packed matrix operand and the
        # decoded BF16 parameter in parallel. dX reads only the latter.
        inputs["w"] = dict(inputs["w"], dtype="fp4", prepared=True,
                           encoding=dict(format="fp4", group=32, scale_dtype="ue8m0"))
    if folded:
        cost = (len(inputs)-1)*prod(shape)
    if (caps["view"] and not node.attrs.get("strides")) or (folded and len(inputs) == 1):
        port, source = next(iter(inputs.items()))
        result = compiler.convert(role, phase, dict(source, shape=shape), source.get("encoding", source["dtype"]),
                                  output_id=output.value_id)
        audit = result["audit"]
        audit.update(bytes=0, flops=0, inputs={port: audit["inputs"]["value"]})
        values[output.value_id] = result["output"]
        return dict(result, spans=[], alias=True)
    if caps["scan"]:
        cost = 2*domain["scanned"]*domain["d"]
    if policy["attention_padding"] and caps["sparse"] and domain["pairs"]:
        slots = _ceil(meta["attention"][caps["ratio"]]["slots"], meta["cp"])
        # dK/dV for the raw and compressed banks partition one padded
        # product. Complementary rounding preserves its integral total.
        scaled = cost * slots * meta["heads"]
        cost = (_ceil(scaled, domain["pairs"]) if node.attrs.get("target") == "compressed"
                else scaled // domain["pairs"])
    if caps["sparse"]:
        cost += node.work.counts.get("rotary", 0)
    if head_rows is not None:
        shape, cost, extra = head_geometry(caps, phase, inputs, shape, cost, extra, meta["supervised"], head_rows)
    if caps["ce"] and policy["joint_ce"] and "x" in inputs:
        extra += layout(inputs["x"]["shape"], inputs["x"]["dtype"])["bytes"]
    owner_grad = policy.get("engram_peer_rows") and caps["lookup"] and caps["layer"] >= 0
    native_expert = (matrix and caps["routed"] and policy.get("expert_owner_packing", "cast") != "cast")
    gradient = "bf16" if owner_grad or native_expert else policy["gradient_dtype"]
    dtype = gradient if phase == "dw" else "bf16"
    compute = policy["precision"] if matrix else "fp32"
    if caps["score"]:
        compute = policy["router_precision"]
    if caps["head"]:
        compute = policy["output_forward_precision" if phase == "forward" else "output_precision"]
        if phase == "forward":
            dtype = policy["output_precision"]
    packed = node.op in ("PackedAttention", "PackedAttentionGrad")
    if caps["index"] or caps["sparse"] or packed:
        compute = "bf16"
    if output.spec.dtype == "FP32" and node.op.startswith("Stream"):
        dtype = "fp32"
    weighted = caps["combine"] and (node.phase == "forward" or "gates" in inputs)
    if policy.get("head_source_rows") and node.op == "Segment" and node.attrs["kind"] == "supervised":
        dtype = policy["output_precision"]
    if caps["score"] or caps["ce"] or node.op == "GateGrad" or (weighted and policy["moe_output_in_fp32"]):
        dtype = "fp32"
    if (caps["combine"] and node.phase == "forward" and
            (caps["layer"] < policy.get("combine_host_layers", 0) or caps.get("resident_return"))):
        # Cache the BF16 epilogue of the FP32 accumulation.
        dtype = "bf16"
    if caps.get("tiled_projection"):
        compute = "fp32"
        if phase in ("forward", "recompute"):
            dtype = "fp32"
        if "w" in inputs:
            inputs["w"] = dict(inputs["w"], dtype="fp32", encoding={"format": "fp32"})
    if policy.get("stream_projection_tile_bytes") and node.op == "StreamFactorsGrad" and len(shape) == 2:
        dtype = "fp32"
    defaults = dict(compute=compute, output=dtype, native_inputs=not matrix and compute != "bf16")
    if node.phase == "backward" and (packed or caps["sparse"] and policy.get("fused_sparse_backward")):
        defaults["native_inputs"] = True
    auxiliary = {aux.value_id: byte_size(aux.spec.shape, aux.spec.dtype)
                 for _, aux in node.outputs.entries[1:] if hasattr(aux, "spec")}
    floating = output.spec.dtype.lower() in BITS
    fixed_bytes = 0 if floating else byte_size(shape, output.spec.dtype)
    # Integer indices bypass the floating epilogue, including its default quantization.
    result = compiler.compile(role, phase, inputs, shape if floating else (0,), cost, defaults=defaults,
                              matrix=matrix, op_shape=shape, output_id=output.value_id,
                              extra_bytes=extra + fixed_bytes + sum(auxiliary.values()),
                              override=None if floating else {"output": "bf16"})
    if node.op == "Reduce" and inputs["x"]["shape"]:
        dims = inputs["x"]["shape"]
        main = result["ops"][result["compute_index"]]
        if node.attrs.get("axis", -1) in (-1, len(dims)-1) and main["dtype"] == "fp32" and all(dims):
            main["reduce_shape"] = (prod(dims[:-1]), dims[-1])
    if matrix and caps["routed"]:
        main = result["ops"][result["compute_index"]]
        direction = "forward" if phase == "recompute" else phase
        main["gemm"] = f"grouped.{main['gemm']}.{direction}"
    if not floating:
        dtype = output.spec.dtype
        result["output"].update(shape=shape, dtype=dtype, encoding={"format": dtype})
        result["audit"]["output_shape"] = list(shape)
        for record in (result["audit"], result["ops"][result["compute_index"]]):
            record.update(output=dtype, output_encoding={"format": dtype})
    if auxiliary:
        result["auxiliary"] = auxiliary
    if shared_reads:
        result["shared_reads"] = shared_reads
    result["input_reads"] = defaultdict(list)
    result["weight_reads"] = defaultdict(list)
    for value in discrete:
        result["input_reads"][value].append(result["compute_index"])
    for port, ref in refs.items():
        trace = result["audit"]["inputs"][port]
        if trace["reused"]:
            continue
        reader = result["reads"][port]
        if ref.spec.parameter:
            category = ref.spec.parameter.category
            if category != "engram":
                result["weight_reads"]["expert" if category == "routed" else "dense"].append(reader)
        else:
            result["input_reads"][ref.value_id].append(reader)
    if packed:
        packed_attention(node, result)
    if policy.get("attention_group_bmm") and caps["attention"] and node.traits.get("grouped"):
        _materialize_output(result, node, phase, grouped=True)
    if caps.get("masked_output"):
        _materialize_output(result, node, phase, grouped=False)
    if floating and phase == "dw" and result["output"]["dtype"] != gradient:
        correction = compiler.convert(role + ".dw.accumulate", phase, result["output"], gradient,
                                      output_id=output.value_id)
        initial = layout(shape, result["output"]["dtype"], result["output"]["encoding"])["bytes"]
        start = result["write_index"]
        for op in correction["ops"]:
            result["spans"].append(("workspace", initial, start, len(result["ops"])))
            initial, start = op["temporary_bytes"], len(result["ops"])
            result["ops"].append(op)
        result["write_index"] = start
        result["accumulation"] = correction["audit"]
        result["output"] = correction["output"]
        result["workspace_bytes"] = workspace_peak(result["spans"])
    values[output.value_id] = stored = result["output"]
    result["material_bytes"] = (layout(shape, stored["dtype"], stored["encoding"])["bytes"]
                                if floating else fixed_bytes)
    if pair:
        # Expose the original tensor view to downstream logical consumers.
        # Physical byte counts and output shape in the audit span both views.
        stored["shape"] = logical_shape
        name = pair + (".swiglu.grad" if phase == "backward" else ".gate_up")
        result["audit"]["name"] = name
        for op in result["ops"]:
            op["name"] = name + op["name"][len(role):]
        if pair == "expert" and phase in ("forward", "recompute") and policy.get("reuse_dispatch_fp8"):
            check(result["audit"]["compute"] == "fp8" and result["reads"]["x"] == result["compute_index"],
                  "FP8 dispatch requires direct consumption of the received FP8 activation")
            result["scale_layout"] = _scale_layout(*inputs["x"]["shape"], inputs["w"]["shape"][0])
            result["encoded_input"] = refs["x"].value_id.node
        if pair == "shared" and phase in ("forward", "recompute"):
            result["weight_reads"].clear()
            weight = inputs["w"]
            size = layout(weight["shape"], weight["dtype"], weight.get("encoding"))["bytes"]
            result["pack_weights"] = dict(name=name+".pack", shape=weight["shape"], dtype=weight["dtype"],
                                          flops=0, bytes=2*size, temporary_bytes=size)
        if pair == "shared" and phase == "dx":
            result["packed_from"] = caps["packed_from"]
            result["weight_reads"].clear()
    if (policy.get("fused_weighted_swiglu") and caps["routed"]
            and node.op in ("SwiGLU", "RouteScale", "RouteScaleGrad", "GateGrad", "SwiGLUGrad")):
        width = inputs["x"]["shape"][-1] if node.op == "GateGrad" else logical_shape[-1]
        _weighted_activation(result, node.op, meta["experts"]["padded"], width)
    if caps.get("tiled_projection"):
        direction = "forward" if phase == "recompute" else phase
        kernel = policy["stream_projection_tiles"].get(direction)
        threads = policy["stream_projection_threads"].get(direction)
        _stream_projection(result, phase, policy["stream_projection_tile_bytes"], kernel, threads,
                           staged=policy.get("stream_projection_staged", False))
        if policy.get("stream_projection_reuse") and phase in ("forward", "recompute"):
            stream_tiles(result)
    elif policy.get("stream_projection_tile_bytes") and node.op in ("StreamFactors", "StreamFactorsGrad"):
        _stream_factors(result, node)
    return result


def _projection_blocks(phase, rows, width, coefficients, chunk, kernel):
    """Separate repeated launches from the last, possibly smaller, GEMM."""
    full, tail = divmod(rows, chunk)
    for copies, size in ((full, chunk), (1, tail)):
        if not size or not copies:
            continue
        m, n, k = projection_geometry(phase, size, width, coefficients)
        work = tiled_gemm((m, n, k), tuple(kernel), 4, accumulate=phase == "dw")
        yield copies, work.blocks, work.issued, work.request_bytes


def _projection_work(phase, rows, width, coefficients, chunk, kernel):
    blocks = _projection_blocks(phase, rows, width, coefficients, chunk, kernel)
    return sum(copies*issued for copies, _, issued, _ in blocks)


def _stream_projection(price, phase, budget, kernel, threads=None, *, staged=False):
    """Bound FP32 cast/direct storage. Count every row, including the last partial tile."""
    audit = price["audit"]
    main = price["ops"][price["compute_index"]]
    inputs = audit["inputs"]
    shape = price["output"]["shape"]
    rows, width = shape if phase == "dx" else price["ops"][price["reads"]["x"]]["shape"]
    check(main["dtype"] == "fp32" and budget >= 4*width, "FP32 stream projection tile too small")
    tile = min(rows, budget//(4*width))
    chunks = _ceil(rows, tile)
    main.update(chunks=chunks, chunk_rows=tile)
    if kernel:
        useful = main["flops"]
        coefficients, remainder = divmod(useful, 2*rows*width)
        check(not remainder and coefficients, "invalid projection work")
        blocks = list(_projection_blocks(phase, rows, width, coefficients, tile, kernel))
        main["flops"] = sum(copies * work for copies, _, work, _ in blocks)
        audit.update(useful_flops=useful, flops=main["flops"], kernel_tile=kernel)
        main["l2_bytes"] = sum(copies*volume for copies, _, _, volume in blocks)
        if threads:
            main["gemm_grid"] = tuple((copies, count, threads, work) for copies, count, work, _ in blocks)
            audit.update(gemm_grid=main["gemm_grid"], l2_bytes=main["l2_bytes"])
            if staged:
                main["simt_issue"] = staged_simt_issue(kernel, threads)
                main["simt_tile"] = tuple(kernel)
                main["simt_direction"] = "forward" if phase == "recompute" else phase
                audit.update(simt_issue=main["simt_issue"])
    spans = price["spans"]
    if phase != "dx":
        index = price["reads"]["x"]
        cast = price["ops"][index]
        check(cast.get("conversion") and cast["bytes"] == 6*rows*width,
              "stream projection requires an unfused BF16 input cast")
        spans = [(kind, 4*tile*width if start == index else size, start, end)
                 for kind, size, start, end in spans]
        if phase == "dw":
            # The base GEMM already charges one output write. Account for
            # zeros_like plus a complete read and write on every addmm.
            accumulator = 4 * prod(shape)
            main["bytes"] += 2 * chunks * accumulator
            if kernel:
                # tiled_gemm(accumulate=True) already includes both accesses.
                main["l2_bytes"] += accumulator
                audit["l2_bytes"] = main["l2_bytes"]
        else:
            cast["flops"] += 2*rows*width+rows
            cast["bytes"] += 4*rows
            cast["parallel_ctas"] = tile
            price["material_bytes"] += 4*rows  # saved inverse RMS
    else:
        # GEMM writes FP32 direct gradients instead of the logical BF16 dX.
        # The epilogue reads them and the row correction, then writes BF16.
        main["bytes"] += 2*rows*width
        index = price["compute_index"]
        spans.append(("workspace", 4*tile*width, index, index+1))
        price["ops"].append(dict(name=audit["name"]+".correct", dtype="fp32", shape=shape,
                                 bytes=6*rows*width+4*rows, flops=2*rows*width))
        price["write_index"] = index+1
    if "w" in inputs:
        main["bytes"] += (chunks-1)*inputs["w"]["source_bytes"]
    price["spans"] = spans
    price["workspace_bytes"] = workspace_peak(spans)
    audit.update(chunks=chunks, chunk_rows=tile, bytes=main["bytes"], workspace_bytes=price["workspace_bytes"])


def _padded_rows(name, references, capacity, row_bytes):
    """Two equal-split buffers are filled, populated and compacted around an all-to-all."""
    active = references * row_bytes
    total = capacity * row_bytes
    pack = dict(name=name+".pad", shape=(capacity,), dtype="fp32", flops=0, bytes=2*total+2*active)
    unpack = dict(name=name+".compact", shape=(references,), dtype="fp32", flops=0, bytes=2*active)
    return dict(before=[pack], after=[unpack], send_buffer_bytes=total, receive_buffer_bytes=total,
                exchange_scratch=active)


def _owner_packets(move, reply, memory, elements, width, references):
    """Repack the owner shard, then gather and exchange only the selected rows."""
    encoding = reply["audit"]["wire"]["encoding"]
    check(encoding["format"] == "e4m3" and len(move["before"]) == 1,
          "owner packets require an explicit FP8 conversion")
    table = (elements//width, width)
    slab = layout(table, "fp8", encoding)["bytes"]
    memory["parameter_bytes"] += slab
    selected = move["before"][0]
    # The encoded table remains resident between invocations. The indexed
    # send buffer only survives until the variable-split all-to-all drains.
    pack = dict(selected, name="engram.pack_table", shape=table, bytes=2*elements+slab,
                flops=selected["flops"]*elements//(references*width), temporary_bytes=0)
    gather = dict(name="engram.packet_select", shape=(references, width), dtype="fp32",
                  bytes=8*references+2*move["bytes"], flops=0)
    move.update(before=[pack, gather], repeat_lookup=True)


def _stream_factors(price, node):
    """The fused conversion already computed the RMS. Only its inverse is needed."""
    audit = price["audit"]
    main = price["ops"][price["compute_index"]]
    state = node.inputs["state"].spec.shape
    rows, elements = state[0], prod(state)
    main["bytes"] += 4*rows - audit["inputs"]["state"]["source_bytes"]
    if node.op == "StreamFactors":
        main["flops"] -= 2*elements+rows
    elif len(price["output"]["shape"]) == 3:
        # Carry the scalar coefficient instead of an expanded correction;
        # the projection epilogue consumes it before the hidden-state sum.
        main["bytes"] += 4*rows - price["material_bytes"]
        price["material_bytes"] = 4*rows
    audit.update(bytes=main["bytes"], flops=main["flops"])


def _selected_router(node, base, score, phase, price, prices, structure, rows):
    """Checkpoint the selected logits, FP32 weights and int64 expert IDs.

    A replay consumes the original choices. The two derivatives multiply
    only the nonzero entries of the routing matrix. The streaming bound
    charges a vector per selected edge and a separate finite-value scan.
    """
    choices = structure["choices"]
    edges = rows * choices
    main = price["ops"][price["compute_index"]]
    if score:
        if phase == "forward":
            return
        check(phase in ("dx", "dw") and main["dtype"] == "fp32", "invalid selected router gradient")
        width = structure["hidden_size"]
        issued = 2 * edges * width
        # The ordinary dense read of W (dX) or X (dW) covers the finite
        # check. Sparse operands additionally gather one row per edge.
        main.update(name="router.selected." + phase, flops=issued,
                    bytes=main["bytes"] + 4*edges*width + 8*edges, nonzeros=edges)
        if phase == "dw":
            # Stable permutation + CSR row boundaries, column and value arrays.
            scratch = 16*edges + 4*(structure["experts"]+1)
            main["bytes"] += 2*scratch
            index = price["compute_index"]
            price["spans"].append(("workspace", scratch, index, index))
            price["workspace_bytes"] = workspace_peak(price["spans"])
    elif node.phase == "forward":
        saved = 16 * edges
        main["bytes"] += saved
        key = base.inputs["scores"].value_id.node
        projection = prices[key]
        replay = projection["recompute"]
        check(not replay.get("slots"), "selected replay cannot alias a cached score cast")
        # Preserve the logical score node and its dependency on the replayed
        # hidden state. Only its physical representation is compact.
        restore = dict(name="router.restore", shape=(rows, choices), dtype="fp32",
                       bytes=2*saved, flops=0)
        projection["recompute"] = dict(ops=[restore], compute_index=0, write_index=0, spans=[],
                                       selection_from=node.id, material_bytes=saved, workspace_bytes=0,
                                       output=dict(replay["output"], shape=(rows, choices)),
                                       audit=dict(restore, phase="recompute", output_shape=[rows, choices]))
        selection = price["recompute"]
        use = selection["ops"][selection["compute_index"]]
        use.update(name="router.reuse", flops=0,
                   bytes=saved + price["material_bytes"] + sum(price.get("auxiliary", {}).values()))
        selection["audit"].update(flops=0, bytes=use["bytes"])
    else:
        main.update(name="router.selected.grad", shape=(rows, choices), output="fp32",
                    bytes=main["bytes"] - price["material_bytes"] + 4*edges)
        price["material_bytes"] = 4*edges
        price["output"].update(shape=(rows, choices), dtype="fp32", encoding={"format": "fp32"})
        price["audit"].update(output_shape=[rows, choices], output="fp32")
    price["audit"].update(flops=main["flops"], bytes=main["bytes"])


def _chunk_head(price, rows, limit, head, phase):
    """Stream logits and dlogits. Keep full DX and one accumulated DW across tiles."""
    if not limit or rows <= limit:
        return
    audit = price["audit"]
    chunks = _ceil(rows, limit)
    audit.update(chunk_rows=limit, chunks=chunks)
    ops = price["ops"]
    main = ops[price["compute_index"]]
    main.update(chunk_rows=limit, chunks=chunks)
    if (head and phase == "forward") or (not head and phase == "backward"):
        tensor = price["output"]
        tile = (limit, *tensor["shape"][1:])
        price["material_bytes"] = layout(tile, tensor["dtype"], tensor["encoding"])["bytes"]
        audit["resident_bytes"] = price["material_bytes"]

    # The launch still accounts for all rows, including the short final tile.
    # Only transient casts of row operands shrink. Weight operands and caches survive.
    spans = []
    for kind, size, start, end in price["spans"]:
        op = ops[start]
        if (kind == "workspace" and op.get("conversion")
                and op["name"].startswith((audit["name"]+".x.", audit["name"]+".dy."))
                and op["shape"][0] == rows):
            size = _ceil(size * limit, rows)
        spans.append((kind, size, start, end))
    if head and phase in ("forward", "dx"):
        weight = audit["inputs"]["w"]
        read = weight["source_bytes"] if weight["fused"] else weight["result"]["access_bytes"]
        main["bytes"] += (chunks - 1) * read
        audit["bytes"] = main["bytes"]
    elif head and phase == "dw":
        # Each later tile writes a partial DW, reads both matrices and updates DW.
        size = price["material_bytes"]
        shape = price["output"]["shape"]
        extra = dict(name=audit["name"]+".chunk_sum", shape=shape, dtype="fp32",
                     bytes=4*size*(chunks-1), flops=prod(shape)*(chunks-1))
        spans.append(("workspace", size, price["write_index"], len(ops)))
        ops.append(extra)
        audit["chunk_reduction"] = extra
    price["spans"] = spans
    price["workspace_bytes"] = audit["workspace_bytes"] = workspace_peak(spans)


def _sparse_backward(forward, gradients, prices, pairs):
    """One score rebuild and one joint dQ/dKV kernel. Retire the outputs independently."""
    first = gradients[0]
    price = prices[first.id]
    audit = price["audit"]
    main = price["ops"][price["compute_index"]]
    # The compressed-bank gradient can cross pipeline stages. Its storage is
    # the primary material. The query and local KV gradients are local outputs.
    primary = next((g for g in gradients if g.attrs["target"] == "compressed"), first)
    outputs = {}
    auxiliary = {}
    for node in gradients:
        part = prices[node.id]
        check(len(part["ops"]) == 1 and not part["slots"] and "material_transfer" not in part,
              "fused sparse backward requires native inputs and outputs")
        tensor = part["output"]
        size = part["material_bytes"]
        outputs[node.attrs["target"]] = tensor["shape"]
        if node is not primary:
            auxiliary[tensor["id"]] = size
        if node is not first:
            main["flops"] += part["audit"]["flops"]
            main["bytes"] += size
    price["material_bytes"] = prices[primary.id]["material_bytes"]
    price["auxiliary"] = auxiliary
    for node in gradients[1:]:
        prices[node.id] = dict(ops=[], fused_into=first.id)
    # Delta = rowsum(O * dO). Rebuild QK using saved FP32 log-normalizers.
    y = forward.outputs["y"]
    price["input_reads"][y.value_id].append(price["compute_index"])
    main["bytes"] += byte_size(y.spec.shape, y.spec.dtype)
    rebuild = 2 * forward.domain["d"] * pairs
    main["flops"] += rebuild + 2 * prod(y.spec.shape)
    main.update(gradient_shapes=outputs, score_rebuild_flops=rebuild)
    audit.update(flops=main["flops"], bytes=main["bytes"], gradient_shapes=outputs,
                 score_rebuild_flops=rebuild)


def _mailbox_return(price, shared, tile, ep, choices, padded):
    """Publish every assigned BF16 vector once, then sum owner-local FP32 tiles."""
    rows, hidden = price["output"]["shape"]
    slots = 4*_ceil(rows, 4)
    check(price["output"]["dtype"] == "bf16" and len(price["ops"]) == 1,
          "tiled return requires native BF16 operands")
    ops, spans = [], []
    # The source map is built once and indexed by padded expert row.
    ops.append(dict(name="expert.return_map", dtype="fp32", flops=0, shape=(padded,),
                    bytes=4*padded+4*rows*choices+2*slots*choices*ep))
    for start in range(0, hidden, tile):
        width = min(tile, hidden-start)
        payload = 2*rows*choices*width
        # Joint publish starts after the mailbox is reusable on all peers.
        # Completion is the visibility fence before the local sum. In-rank
        # assignments still read and write HBM, but use no NVLink capacity.
        ops.append(dict(name="expert.publish", domain="ep", collective="all_to_all",
                        bytes=payload, hbm_bytes=2*payload+4*padded, group_size=ep,
                        stride=1, dtype="bf16", shape=(rows*choices, width)))
        partial = 4*slots*width
        ops.append(dict(name="expert.local_sum", dtype="fp32", flops=slots*choices*width,
                        bytes=payload+2*slots*choices+partial, shape=(slots, width)))
        ops.append(dict(name="expert.finish", dtype="fp32", output="bf16", flops=rows*width,
                        bytes=8*rows*width, shape=(rows, width)))
        spans.append(("workspace", partial, len(ops)-2, len(ops)-1))
    spans.append(("workspace", 4*padded, 0, len(ops)-3))
    for indices in price["input_reads"].values():
        indices[:] = [0, len(ops)-3]
    price["input_reads"][shared] = list(range(3, len(ops), 3))
    price.update(ops=ops, spans=spans, compute_index=0, write_index=3,
                 workspace_bytes=workspace_peak(spans), shared_input=shared.node)
    price["audit"].update(bytes=sum(op.get("hbm_bytes", op["bytes"]) for op in ops),
                          flops=sum(op.get("flops", 0) for op in ops),
                          workspace_bytes=price["workspace_bytes"])
    # One symmetric mailbox is reused by all layers in the same EP group.
    capacity = 1 << (slots-1).bit_length()
    return 2*capacity*choices*min(tile, hidden)


def _routes(rows, ep, node, protocol, experts, choices):
    if ep == 1:
        return ()
    if protocol == "assignment":
        return (("", ep, 1, rows * choices),)

    def destinations(groups):
        all_routes = comb(experts, choices)
        misses = comb(experts - experts//groups, choices)
        return _ceil(rows * groups * (all_routes - misses), all_routes)

    if protocol == "rank" or ep <= node or node == 1:
        return (("", ep, 1, destinations(ep)),)
    check(not ep % node, "node EP protocol requires full equal-sized nodes")
    nodes = ep // node
    return ((".node", nodes, node, destinations(nodes)), (".local", node, 1, destinations(ep)))


def _permute_traffic(rows, vectors, ep, hidden, experts, padded, fanout, backward, reduce, layout):
    """Fused node-local dispatch or its adjoint, with shared peer buffers.

    The sender pushes a row once per destination rank. The receiver
    fans it out to local experts. In reverse, local adds precede a peer
    pull. Count the intermediate write once in the streaming HBM
    estimate and its immediate read at L2. Include the local peer.
    """
    width = 2*hidden if backward else hidden + hidden//32
    source_probs = 0 if backward else 4*experts
    wire_probs = source_probs//ep if layout == "rank" else source_probs
    source = rows*(width + source_probs)
    staging = vectors*(width + wire_probs)
    # Map one received row to all potential local expert slots. Padding
    # is explicitly initialized on dispatch, skipped on unpermute.
    bank = (rows*fanout if reduce else padded)*(width + (0 if backward else 4))
    maps = 4*(rows*ep + vectors*(experts//ep))
    hbm = source + staging + bank + maps
    # Staging has a dense probability pitch even if only the local slice
    # crossed NVLink. Both FP32 reductions start with zero accumulators.
    cache = hbm + vectors*(width + source_probs)
    adds = (rows*fanout + vectors)*hidden if reduce else 0
    return vectors*wire_probs, dict(hbm_bytes=hbm, l2_bytes=cache, vector_flops=adds,
                                   fused_permute=backward)


def _matrix(compiler, role, shape, iterations, shards):
    """Distribute whole matrices over their owners, preserving reduction dimensions."""
    a, b = sorted(shape[-2:])
    matrices = prod(shape[:-2])
    for _, name, (m, k, n) in muon_products(a, b):
        inputs = dict(x=dict(shape=(matrices, m, k), dtype="fp32"), w=dict(shape=(matrices, k, n), dtype="fp32"))
        result = compiler.compile(role + ".muon." + name, "optimizer", inputs, (matrices, m, n),
                                  2*m*k*n*matrices, matrix=True)
        main = result["ops"][result["compute_index"]]
        for op in result["ops"]:
            op["bytes"] = _ceil(op["bytes"]*iterations, shards)
            if "instructions" in op:
                op["instructions"] = {key: _ceil(n*iterations, shards) for key, n in op["instructions"].items()}
                op["flops"] = sum(op["instructions"].values())
            else:
                op["flops"] = _ceil(op["flops"]*iterations, shards)
        result["audit"].update(iterations=iterations, owner_count=shards,
                               bytes=main["bytes"], flops=main["flops"], **conversion_cost(result["ops"]))
        yield result


_STORAGE_FIELDS = ("parameter_bytes", "gradient_bytes", "optimizer_bytes", "host_bytes",
                   "activation_bytes", "forward_workspace_bytes", "backward_workspace_bytes",
                   "optimizer_workspace_bytes", "retained_weight_bytes", "prefetch_bytes",
                   "replay_bytes", "forward_expanded_bytes", "backward_expanded_bytes",
                   "gradient_bucket_bytes")


def place(builder, task, template, counts):
    train, policy = task["placement"], task["policy"]
    frozen_vision = task["model"].get("vision_frozen", True)
    meta = builder.metadata
    structure = template.metadata["structure"]
    depth = structure["num_hidden_layers"]
    chunk = depth // (train["pp"] * train["vpp"])
    cp, ep, rows = meta["cp"], train["ep"], meta["tokens"]
    ranks, hidden = meta["replicas"], structure["hidden_size"]
    meta.update(heads=structure["heads"], head_width=structure["head_width"])
    if policy.get("stream_checkpoint_layers"):
        meta["stream_checkpoints"] = dict(layers=policy["stream_checkpoint_layers"],
                                          depth=policy["stream_checkpoint_depth"],
                                          resident=policy["stream_factor_cache_bytes"] // train["wave_count"],
                                          codec=policy["stream_checkpoint_codec"])
    if host := policy.get("host_inputs"):
        # Volume is the physical input on each member, which may include
        # padding and data subsequently discarded by the local partition.
        inputs = [n for n in builder.calls if n.op == "Input" and n.attrs["name"] in host]
        check(len(inputs) == len(host) == len({n.attrs["name"] for n in inputs}),
              "host inputs must identify unique logical sources")
        meta["host_inputs"] = {n.outputs["value"].value_id: (n.attrs["name"], host[n.attrs["name"]])
                               for n in inputs}
    if policy.get("ordered_sublayers"):
        meta["ordered_sublayers"] = True
    if policy.get("expert_prefetch_slots"):
        meta["expert_prefetch_slots"] = policy["expert_prefetch_slots"]
    if policy.get("expert_packet_layout", "codec") != "codec":
        meta["expert_packet_layout"] = policy["expert_packet_layout"]
        meta["expert_packet_changes"] = policy["expert_packet_changes"]
    if policy.get("fsdp_copy_buffers") and policy.get("ordered_sublayers"):
        meta["fsdp_copy_buffers"] = True
    placements, precision, transfers = {}, {}, defaultdict(list)
    storage = {i: dict.fromkeys(_STORAGE_FIELDS, 0) for i in range(-1, depth + 1)}
    compiler = PrecisionCompiler(policy["precision_policy"])
    values, replay_values, owners, buckets = {}, {}, {}, defaultdict(list)
    boundaries, pairs, attention = defaultdict(list), defaultdict(list), {}
    paired = {}
    packed_roles = {}
    if policy.get("shared_gate_up"):
        packed_roles.update(dict.fromkeys(("shared.gate", "shared.up", "shared.swiglu.grad"), "shared"))
    if policy["expert_gate_up"] and _packed_experts(compiler):
        packed_roles.update(dict.fromkeys(("expert.gate", "expert.up", "expert.swiglu.grad"), "expert"))
    check(not policy.get("reuse_dispatch_fp8") or "expert.gate" in packed_roles,
          "FP8 dispatch requires compatible packed expert projections")
    if policy.get("fused_weighted_swiglu"):
        weighted = {call.inputs["x"].value_id.node for call in builder.calls if call.op == "RouteScale"}
        activations = {call.id for call in builder.calls if call.op == "SwiGLU" and
                       template.metadata["regions"][call.id]["routed"]}
        check("expert.gate" in packed_roles and activations and activations == weighted,
              "fused weighted SwiGLU requires paired projections and weighting before down")
    calls = []
    grad_width = BITS[policy["gradient_dtype"]]//8
    routes = None
    extent_stages = set()
    return_tile = policy.get("expert_return_tile_columns", 0)
    permute = policy.get("ep_permute_buffer", "none")
    tiled_returns = set()
    head_sources = policy.get("head_source_rows")
    if head_sources:
        head_group = policy["fsdp"]
        check(policy["output_precision"] in ("fp32", "bf16"), "head redistribution needs dense rows")
        head_width = BITS[policy["output_precision"]]//8
        redistribute = policy.get("redistribute_head", True)
        head_targets, head_peers = balance_rows(head_sources, head_group, redistribute=redistribute)
        head_links = endpoint_rows(head_sources, head_targets, head_peers, train["gpus_per_node"])
        meta["head_balance"] = dict(sources=head_sources, targets=head_targets, peers=head_peers)
    compact_routes = policy.get("compact_ep_metadata") and ep > 1
    # The compact protocol pads the token extent to four rows. IDs are
    # signed 16-bit (including the dropped-slot sentinel), gradients FP32.
    route_slots = _ceil(rows, 4) * 4 * structure["choices"]
    route_entries = route_slots * ep

    def retained_phase(layer, group):
        if depth - policy["keep_" + group + "_layers"] <= layer < depth:
            return "setup" if group == "dense" and policy["dense_across"] else "forward"

    def assign(key, layer, phase, role, replay=False):
        region = min(max(0, layer), depth - 1) // chunk
        placements[key] = dict(layer=layer, pp=region % train["pp"], vpp=region // train["pp"],
                               role=role, phase=phase, replay=replay)
        boundaries[layer, phase].append(key)

    def move(key, name, domain, kind, size, group, stride=1, timing="after", **extra):
        if size and group > 1:
            if placements[key]["phase"] == "optimizer" and kind == "all_gather" and not train["overlap_param_gather"]:
                extra["slots"] = 1
            transfers[key].append(dict(name=name, domain=domain, collective=kind, bytes=size,
                                       group_size=group, stride=stride, timing=timing, cp_size=cp, **extra))

    def decoded(key, first):
        """Each explicit codec output survives to the next link in a route."""
        record = precision[key]
        last = len(transfers[key])-1
        for i in range(first,last):
            record.setdefault("handoffs", {})[i] = i+1
        active = any(m.get("before") or m.get("after") for m in transfers[key][first:])
        if active:
            record["route"] = first, last
        return active

    def packet(key, name, domain, kind, shape, group, codec, stride=1, timing="after", metadata=0,
               source="bf16", cached=False, collect=None, material=None, source_packets=None, **attrs):
        phase = placements[key]["phase"]
        if group <= 1:
            calls.append((name, phase, ()))
            return
        piece = (_ceil(shape[0], group), *shape[1:])
        if collect is not None:
            material = values[collect]
        tensor = dict(material or {"dtype":source}, shape=shape, id=None)
        send = () if cached else piece if kind == "all_gather" else shape
        receive = piece if kind == "reduce_scatter" else shape
        if source_packets:
            # The wire carries one vector per distinct destination rank.
            # Both endpoint conversions operate on their own local extents.
            send = (rows, hidden)
            receive = (meta["experts"]["padded"], hidden)
        result = compiler.transfer(name, phase, tensor,
                                   defaults=dict(communication=codec, output=source),
                                   send_shape=send, receive_shape=receive)
        if source_packets:
            check(result["audit"]["wire"]["encoding"]["group"] == 32
                  and result["audit"]["wire"]["encoding"]["scale_dtype"] == "ue8m0"
                  and len(result["before"]) == len(result["after"]) == 1,
                  "source dispatch requires explicit FP8 packet conversion")
            attrs.update(source_packets=source_packets)
        if domain == "host":
            # Conversion runs at the endpoint which owns the unencoded row.
            for op in result["before" if attrs["direction"] == "H2D" else "after"]:
                op["host"] = True
        calls.append((name, phase, result["audit"]["inputs"]))
        record = precision.setdefault(key, dict(ops=[]))
        record.setdefault("messages", []).append(result["audit"])
        if not cached:
            record.setdefault("packets", {})[len(transfers[key])] = result["audit"]["inputs"]
        if collect is not None and result["wire_bytes"]:
            index = len(transfers[key])
            record["collect"] = index, collect, result["output"]
            if replay := record.get("recompute"):
                local = values if placements[collect.node]["layer"] != placements[key]["layer"] else replay_values
                price = compiler.transfer(name, "recompute", dict(local[collect], shape=shape, id=None),
                                          defaults=dict(communication=codec, output=source), send_shape=piece)
                replay["collect"] = index, collect, price["output"]
                replay["packets"] = {index: price["audit"]["inputs"]}
                replay["messages"] = [price["audit"]]
                replay["replace_transfer"] = dict(bytes=price["wire_bytes"], encoding=price["audit"]["wire"]["encoding"],
                                                   before=price["before"], after=price["after"])
        workspace = phase + "_workspace_bytes"
        memory = storage[placements[key]["layer"]]
        memory[workspace] = max(memory.get(workspace, 0), result["workspace_bytes"])
        if cached:
            record.setdefault("gather", []).extend(result["after"])
        else:
            move(key, name, domain, kind, result["wire_bytes"] + metadata, group, stride, timing,
                 encoding=result["audit"]["wire"]["encoding"], before=result["before"], after=result["after"], **attrs)
        return result

    reductions, lookups = {}, {}
    sparse_gradients = defaultdict(list)
    sink_gradients = {}
    projections, corrections = set(), {}
    direct_gradients = {}
    vocabulary = {}
    masked = set()
    if policy.get("attention_output_mask"):
        for call in builder.calls:
            if call.op != "Linear" or template.metadata["regions"][call.id]["role"] != "attention.o2":
                continue
            output = call.outputs["y"].value_id
            masked.add(call.id)
            # dX and dW of the final projection consume the same masked adjoint.
            if output in builder.gradients:
                masked.add(builder.gradients[output].value_id.node)
        check(masked, "missing attention output for masking")
    if policy.get("stream_projection_tile_bytes"):
        projections = {call.inputs["coeff"].value_id.node for call in builder.calls if call.op == "StreamFactors"}
        check(projections and all(builder.calls[k.index].op == "Linear" for k in projections),
              "stream factor coefficients require a linear producer")
    for node in builder.calls:
        if node.phase not in ("forward", "backward"):
            continue
        base = builder.calls[node.forward.index] if node.forward is not None else node
        caps = template.metadata["regions"][base.id]
        if node.op == "AttentionSinkGrad":
            caps = dict(caps, sparse=False, role="attention.sink")
            sink_gradients[base.id] = node
        if base.id in projections:
            caps = dict(caps, tiled_projection=True)
        if node.id in masked:
            caps = dict(caps, masked_output=True)
        layer, role = caps["layer"], caps["role"]
        phase = meta.get("precision_gradients", {}).get(node.id, node.phase)
        if node.phase == "backward" and not base.inputs.parameters():
            phase = "backward"
            role = caps["grad"]
        replay = node.phase == "forward" and 0 <= layer < depth and (
            policy["recompute"] == "full" or policy["recompute"] == "selective" and caps["attention"])
        # Saving a combine result says nothing about the lifetime of the
        # dispatched inputs. A replay can reuse the handle and rerun the transfer.
        tail = policy.get("expert_checkpoint_tail", 0)
        if caps["dispatch"]:
            tail = policy.get("dispatch_checkpoint_tail", tail)
        resident = (node.phase == "forward" and depth-tail <= layer < depth
                    and (caps["dispatch"] or caps["combine"]))
        if resident:
            replay = False
            if caps["combine"]:
                caps = dict(caps, resident_return=True)
        if policy["index_cache"] and caps["index"]:
            replay = False
        assign(node.id, layer, node.phase, role, replay)
        if caps["visual"] and meta.get("vision_batches"):
            placements[node.id]["visual"] = True
        # Loss backward precedes the projection module's pre-backward hook.
        # A joint head also computes both adjoints with the forward weights.
        # Ordered modules and FSDP copy buffers expose the hook boundary.
        # An unordered prefetch plan may gather before the loss gradient.
        ordered_hook = policy.get("ordered_sublayers") or policy.get("fsdp_copy_buffers")
        if node.phase == "backward" and (
                (caps["ce"] and (ordered_hook or policy["joint_ce"])) or
                (caps["head"] and policy["joint_ce"])):
            placements[node.id]["before_unshard"] = True
        if caps["sparse"] or caps["scan"]:
            attention.setdefault((layer,node.phase,caps["scan"]),node.id)
        if caps["sparse"] and node.op == "SparseGrad" and policy.get("fused_sparse_backward"):
            sparse_gradients[base.id].append(node)
        if caps["pair"] and policy["expert_gate_up"] and role not in packed_roles:
            pairs[layer,phase].append(node.id)
        for value in node.inputs.parameters():
            ref = value.spec.parameter
            if ref.name not in owners:
                owners[ref.name] = role, caps["visual"]
                group = {"routed": "expert", "engram": "engram"}.get(ref.category, "dense")
                buckets[layer, group].append(ref)
                if group != "engram" and policy["expert_fsdp" if group == "expert" else "fsdp"] > 1:
                    retained = retained_phase(layer, group)
                    for target, direction in ((values, "forward"), (replay_values, "backward")):
                        spec = compiler.resolve(group + ".weights", retained or direction, dict(output="bf16"))["output"]
                        target[value.value_id] = dict(_tensor(value, {}, ep), dtype=spec["format"], encoding=spec)
        mem = storage[layer]
        source = values if node.phase == "forward" else replay_values
        if branch := packed_roles.get(role):
            key = layer, branch, phase
            if first := paired.get(key):
                original, first_role = first
                check(compiler.resolve(first_role, phase) == compiler.resolve(role, phase),
                      "incompatible gate/up precision")
                _paired_view(node, original, source, phase)
                if phase == "forward":
                    check(compiler.resolve(first_role, "recompute") == compiler.resolve(role, "recompute"),
                          "incompatible gate/up replay")
                    _paired_view(node, original, replay_values, phase)
                calls.append((role, phase, precision[original.id]["audit"]["inputs"]))
                precision[node.id] = dict(ops=[], fused_into=original.id)
                continue
            paired[key] = node, role
            caps = dict(caps, paired_projection=branch)
            if branch == "shared" and phase == "dx":
                caps["packed_from"] = paired[layer, branch, "forward"][0].id
        if cp > 1 and node.phase == "forward" and caps["sparse"] and (bank := node.inputs.get("compressed")):
            value = bank.value_id
            require(value in builder.gradients, "missing_payload_gradient", value, pending=True)
            grad = builder.gradients[value].value_id.node
            reductions[grad] = meta["attention"][caps["ratio"]]["groups"], meta["head_width"]
        # Price each distinct local shape against the same conversion-cache
        # snapshot. Only the common graph advances the shared compiler state.
        alternatives = {}
        streamed = policy.get("streamed_vocabulary") and (caps["head"] or caps["ce"])
        if streamed:
            vocabulary["head" if caps["head"] else "ce", phase] = node.id
        elif head_sources and (caps["head"] or caps["ce"]):
            for count in sorted(set(head_targets) - {meta["supervised"]}):
                local = copy(compiler)
                local.cache = compiler.cache.copy()
                lane = _compute(local, dict(source), node, role, phase, policy, ep, meta, caps, head_rows=count)
                _chunk_head(lane, count, policy["head_chunk_rows"], caps["head"], phase)
                if caps["ce"] and policy["ce_chunk_rows"]:
                    bounded_loss(lane, count, meta["supervised"], policy, phase)
                alternatives[count] = lane
        result = _compute(compiler, source, node, role, phase, policy, ep, meta, caps, reductions.get(node.id))
        if projections and node.phase == "backward":
            if node.op == "StreamFactorsGrad" and len(result["output"]["shape"]) == 3:
                value = result["output"]["id"]
                corrections[base.inputs["coeff"].value_id.node] = value
                result["output"]["row_correction"] = True
            if base.id in projections and phase == "dx":
                value = corrections[base.id]
                result["correction_from"] = value.node
                result["input_reads"][value].append(result["write_index"])
                if policy.get("stream_projection_reuse"):
                    direct_gradients[base.id] = node.id
            if base.id in projections and phase == "dw" and policy.get("stream_projection_reuse"):
                direct = direct_gradients.pop(base.id)
                stream_tiles(precision[direct], result)
                precision[node.id] = dict(ops=[], fused_into=direct, audit=result["audit"])
                calls.append((role, phase, result["audit"]["inputs"]))
                continue
            if node.op == "GradSum" and not result.get("alias"):
                # The direct contribution already includes the correction.
                for value in tuple(result["input_reads"]):
                    if source.get(value, {}).get("row_correction"):
                        del result["input_reads"][value]
                        main = result["ops"][result["compute_index"]]
                        main["bytes"] -= result["material_bytes"]
                        main["flops"] = max(0, main["flops"]-prod(result["output"]["shape"]))
                        result["audit"].update(bytes=main["bytes"], flops=main["flops"])
        if caps["scan"] and policy.get("index_query_tile_rows"):
            source = template.metadata["sources"][layer][3]
            candidate = "none" if source is None else "source" if layer == source else "reuse"
            vector_index(result, node, meta, structure, caps["ratio"], candidate, policy, train["micro_batch_size"])
        if not streamed and (caps["head"] or caps["ce"]):
            _chunk_head(result, meta["supervised"], policy.get("head_chunk_rows", 0), caps["head"], phase)
            if caps["ce"] and policy.get("ce_chunk_rows"):
                bounded_loss(result, meta["supervised"], meta["supervised"], policy, phase)
            if alternatives:
                alternatives[meta["supervised"]] = result
                attach_row_costs(result, alternatives, head_targets)
                result["member_prices"] = True
        if head_sources and base.op == "Segment" and base.attrs["kind"] == "supervised":
            forward_rows = node.phase == "forward"
            selected = head_sources if redistribute else head_targets
            select_rows(result, selected, head_targets, hidden, forward_rows, rows, head_width)
            result["member_prices"] = True
            if redistribute:
                meta.setdefault("row_exchanges", []).append(node.id)
            if forward_rows and redistribute:
                move(node.id, "head.counts", "dp", "all_gather", 8*head_group, head_group, timing="before")
            if any(head_peers):
                if forward_rows:
                    move(node.id, "head.hidden", "dp", "all_to_all", head_width*hidden*max(head_targets), head_group,
                         member_links=head_links, row_width=head_width*hidden)
                    move(node.id, "head.labels", "dp", "all_to_all", 8*max(head_targets), head_group,
                         member_links=head_links, row_width=8)
                else:
                    back = [(b,a,d,c,keep) for a,b,c,d,keep in head_links]
                    move(node.id, "head.restore", "dp", "all_to_all", head_width*hidden*max(head_targets), head_group,
                         member_links=back, row_width=head_width*hidden, timing="before")
        if head_sources and caps["ce"] and node.phase == "forward" and any(head_peers):
            move(node.id, "head.home_loss", "dp", "all_to_all", 8*head_group, head_group)
        mem["activation_bytes"] += result["cache_bytes"]
        mem["retained_weight_bytes"] += result["weight_cache_bytes"]
        calls.append((role, phase, result["audit"]["inputs"]))
        workspace = node.phase + "_workspace_bytes"
        if not streamed:
            mem[workspace] = max(mem[workspace], result["workspace_bytes"])
        precision[node.id] = result
        if node.phase == "forward":
            output_id = result["output"]["id"]
            if replay:
                result["recompute"] = _compute(compiler, replay_values, node, role, "recompute", policy, ep, meta, caps)
                if caps["scan"] and policy.get("index_query_tile_rows"):
                    vector_index(result["recompute"], node, meta, structure, caps["ratio"], candidate,
                                 policy, train["micro_batch_size"])
                mem["backward_workspace_bytes"] = max(mem["backward_workspace_bytes"],
                                                      result["recompute"]["workspace_bytes"])
            else:
                replay_values[output_id] = result["output"]
        elif caps["ce"] and not streamed:
            amount = result["material_bytes"]
            result["material_kind"] = "ce"
            if policy["joint_ce"]:
                extra = 6*result["audit"].get("chunk_rows", meta["supervised"])*hidden
                amount += extra
                index = result["compute_index"]
                result["spans"].append(("ce_workspace", extra, index, index))
            mem[workspace] = max(mem[workspace],amount)
        if policy.get("selected_router") and (caps["score"] or base.op == "Router"):
            _selected_router(node, base, caps["score"], phase, result, precision, structure, rows)
        if node.id in reductions and prod(reductions[node.id]):
            tensor = result["output"]
            wire = packet(node.id, "compressed.dkv", "cp", "reduce_scatter", reductions[node.id], cp, "bf16",
                          material=tensor)
            received = wire["output"]
            require(tuple(received["shape"]) == tuple(node.outputs.entries[0][1].spec.shape),
                    "gradient_shard", node.id, pending=True)
            replay_values[tensor["id"]] = dict(received, id=tensor["id"])
            result["send_bytes"] = result["material_bytes"]
            result["material_bytes"] = layout(received["shape"], received["dtype"], received["encoding"])["bytes"]
            result["material_transfer"] = len(transfers[node.id])-1
        if caps["lookup"] and node.phase == "forward":
            lookups[layer] = node.id
        if caps["dispatch"] and node.phase == "forward":
            if policy["hybrid_ep_metadata"]:
                # A batch-scoped maximum is shared only on the same physical
                # pipeline stage. The plan is instantiated anew for every wave.
                stage = placements[node.id]["pp"]
                shared = policy.get("cache_ep_extent", False)
                if not shared or stage not in extent_stages:
                    move(node.id, "expert.token_max", "ep", "all_reduce", 8, ep,
                         reduction="max", dtype="int64", replay=not shared)
                    extent_stages.add(stage)
                reuse = policy.get("reuse_dispatch_handle", False)
                if compact_routes:
                    move(node.id, "expert.routing_ids", "ep", "all_gather", 2*route_entries, ep,
                         dtype="int16", replay=not reuse, route_buffer=True)
                else:
                    slots = _ceil(rows, 16)*16
                    move(node.id, "expert.routing_map", "ep", "all_gather", slots*structure["experts"]*ep, ep,
                         dtype="bool", replay=not reuse)
            elif policy["dynamic_ep"]:
                move(node.id, "expert.counts", "ep", "all_to_all", 4*structure["experts"], ep)
        if compact_routes and caps["combine"] and node.phase == "forward":
            # The node-local return reconstructs the source of each assignment.
            move(node.id, "expert.return_ids", "ep", "all_gather", 2*route_entries, ep,
                 timing="before", dtype="int16", route_buffer=True, replay=not policy.get("reuse_dispatch_handle"))
        if compact_routes and caps["dispatch"] and node.phase == "backward":
            # Return one gradient per selected slot. The hidden-state path
            # runs concurrently and joins this side stream before consumption.
            move(node.id, "expert.gradient_ids", "ep", "all_gather", 2*route_entries, ep,
                 timing="parallel", dtype="int16")
            move(node.id, "expert.selected_gradients", "ep", "reduce_scatter", 4*route_entries, ep,
                 timing="parallel", reduction="sum", dtype="fp32")
            result["route_gradient"] = dict(entries=route_entries, slots=route_slots,
                                            active=rows*structure["choices"], dense=rows*structure["experts"])
        if return_tile and caps["combine"] and node.phase == "forward":
            tiled_returns.add(node.id)
        elif caps["dispatch"] or caps["combine"]:
            dispatch = caps["dispatch"]
            backward = node.phase == "backward"
            if backward and not dispatch and node.op == "GateGrad":
                continue
            name = ("expert.dispatch" if dispatch else "expert.combine") + (".grad" if backward else "")
            if routes is None:
                routes = _routes(rows, ep, train["gpus_per_node"], policy["ep_protocol"],
                                 structure["experts"], structure["choices"])
            if routes:
                first = len(transfers[node.id])
                incoming = dispatch == backward
                port = "dy" if backward else "x"
                operand = node.inputs[port].value_id if incoming else None
                tensor = source[operand] if incoming else result["output"]
                codec = policy["ep_dispatch"] if dispatch and not backward else "bf16"
                dispatch_input = None
                if dispatch and not backward and policy.get("reuse_dispatch_fp8"):
                    codec = _DISPATCH_FP8
                    dispatch_input = node.inputs["x"].value_id
                overhead = 8*meta["experts"]["assignments"] if dispatch and not backward else 0
                for suffix, group, stride, vectors in (routes if dispatch or backward else reversed(routes)):
                    traffic = {}
                    if permute != "none":
                        overhead, traffic = _permute_traffic(
                            rows, vectors, group, hidden, structure["experts"], meta["experts"]["padded"],
                            structure["choices"], backward, backward and dispatch, permute)
                        if not backward:
                            # Reserve BF16 and full FP32 probability slots once
                            # per pipeline stage. FP8 scales have a separate bank.
                            capacity = _ceil(rows, 4)*4*group
                            size = capacity*(2*hidden + 4*structure["experts"] + hidden//32)
                            meta.setdefault("ep_staging", {}).setdefault(placements[node.id]["pp"], (layer, size))
                    wire = packet(node.id, name+suffix, "ep", "all_to_all", (vectors, hidden), group, codec, stride,
                                  "before" if incoming else "after", overhead, material=tensor,
                                  source_packets=dispatch_input, **traffic)
                    if traffic.get("fused_permute"):
                        check(len(result["ops"]) == 1 and not wire["before"] and not wire["after"]
                              and wire["output"]["dtype"] == "bf16",
                              "fused EP gradients require native BF16 operands")
                        result["audit"].update(bytes=traffic["hbm_bytes"], flops=traffic["vector_flops"])
                    tensor = wire["output"]
                if decoded(node.id, first):
                    for price in (result, result.get("recompute")):
                        if price is None:
                            continue
                        if incoming:
                            target = source[operand]
                            boundary = compiler.convert(name, phase, dict(tensor, shape=target["shape"]),
                                                        target["encoding"])
                            if boundary["ops"]:
                                price.setdefault("adapters", {})[operand] = boundary["ops"]
                            price["ingress"] = operand
                        else:
                            desc = price["output"]
                            price["send_bytes"] = price["material_bytes"]
                            if dispatch_input:
                                # Hybrid dispatch scatters directly into the quantized receive buffer.
                                # Only the index map is materialized before source quantization.
                                main = price["ops"][price["compute_index"]]
                                main["bytes"] -= price["material_bytes"] + price["audit"]["inputs"]["x"]["source_bytes"]
                                main["flops"] = node.work.counts["bucket"]
                                price["audit"].update(bytes=main["bytes"], flops=main["flops"])
                                price["send_bytes"] = 0
                            price["material_bytes"] = layout(desc["shape"], tensor["dtype"], tensor["encoding"])["bytes"]
                            price["material_transfer"] = len(transfers[node.id])-1
                            for target in (source,) if backward else (values, replay_values):
                                target[desc["id"]] = dict(desc, dtype=tensor["dtype"], encoding=tensor["encoding"])
        if resident and caps["dispatch"]:
            # The route weights have the same padded extent as the hidden
            # rows. They travel with the packet and stay in FP32 for replay.
            check(result["output"]["dtype"] == "bf16", "resident dispatch requires BF16 activations")
            result["material_bytes"] += 4*meta["experts"]["padded"]
        prefix = policy.get("combine_host_layers", 0)
        if replay and caps["combine"] and layer < prefix:
            # Checkpoint the final BF16 epilogue. The shared expert and other
            # independently requested gradients retain their normal inputs.
            tensor = result["output"]
            size = 2*prod(tensor["shape"])
            if size <= policy["combine_host_bytes"] // prefix // train["wave_count"]:
                check(tensor["dtype"] == "bf16", "combine host checkpoint requires a BF16 output")
                mem["host_bytes"] += size*train["wave_count"]
                result["host_checkpoint"] = size
                reload = dict(name=role+".restore", domain="host", collective="p2p",
                              direction="H2D", group_size=2, stride=1, bytes=size)
                result["recompute"] = dict(ops=[reload], checkpoint_restore=True, spans=[],
                                           compute_index=0, write_index=0, output=tensor,
                                           material_bytes=size, workspace_bytes=0)
                replay_values[tensor["id"]] = tensor
        if node.phase == "forward" and not caps["view"] and not streamed:
            stored = result.get("recompute", result)
            size = stored["material_bytes"] + sum(stored.get("auxiliary", {}).values())
            mem["replay_bytes" if replay else "activation_bytes"] += size

        if tiled_returns and node.phase == "forward" and node.op == "Add":
            sources = result["input_reads"]
            for source_id in tuple(sources):
                if source_id.node not in tiled_returns:
                    continue
                shared, = (value for value in sources if value != source_id)
                price = precision[source_id.node]
                check("recompute" not in price or price.get("host_checkpoint"),
                      "tiled return exceeds checkpoint capacity")
                size = _mailbox_return(price, shared, return_tile, ep, structure["choices"],
                                       meta["experts"]["padded"])
                mem["forward_workspace_bytes"] = max(mem["forward_workspace_bytes"], price["workspace_bytes"])
                stage = placements[node.id]["pp"]
                reservations = meta.setdefault("return_mailboxes", {})
                reservations.setdefault(stage, (layer, size))
                # The framework addition receives an expanded zero scalar
                # from the shared branch. Backward still follows both edges.
                for addition in (result, result.get("recompute")):
                    if addition:
                        cost = addition["ops"][addition["compute_index"]]
                        cost["bytes"] = addition["audit"]["bytes"] = 2*addition["material_bytes"]+2
                tiled_returns.remove(source_id.node)
    check(not tiled_returns, "tiled return requires a shared expert addition")
    check(not direct_gradients, "missing weight adjoint for projection reuse")

    if vocabulary:
        targets = head_targets if head_sources else ()
        loss_owners = head_group if head_sources and any(head_peers) else 0
        projection, loss = stream_loss(precision, vocabulary, policy, targets, loss_owners)
        mem = storage[placements[loss]["layer"]]
        mem["activation_bytes"] += precision[projection]["material_bytes"] + precision[loss]["material_bytes"]
        mem["forward_workspace_bytes"] = max(mem["forward_workspace_bytes"], precision[loss]["workspace_bytes"])

    for first, second in pairs.values():
        site = placements[first]
        mem = storage[site["layer"]]
        left, right = precision[first], precision[second]
        key = site["phase"] + "_workspace_bytes"
        mem[key] = max(mem[key], _join(left, right))
        if "recompute" in left:
            peak = _join(left["recompute"], right["recompute"])
            mem["backward_workspace_bytes"] = max(mem["backward_workspace_bytes"], peak)
        precision[second] = dict(ops=[], fused_into=first)
    updates = {node.inputs["weight"].spec.parameter.name: node.id for node in builder.calls
               if node.phase == "update" and node.inputs.get("weight")}

    payload = dict(shape=(rows,structure["streams"],hidden),dtype="bf16")
    meta["pipeline"] = {phase:compiler.transfer("pipeline",phase,payload) for phase in ("forward","backward")}
    calls.extend(("pipeline",phase,()) for phase in meta["pipeline"])
    meta.update(placement=placements, precision=precision, storage=storage, transfers=transfers,
                pipeline_bytes=2*rows*structure["streams"]*hidden)
    initial = {n.outputs["done"].state: n.id for n in builder.calls if n.phase == "initialize"}
    aggregates = meta["aggregation"]
    owned = [0] * train["pp"]
    packets = [policy["expert_packet_cache_bytes"]] * train["pp"]
    host_packets = [policy.get("expert_packet_host_bytes", 0)] * train["pp"]
    units = policy.get("dense_fsdp_units", ())
    reduce_units = defaultdict(list)
    wrapped_layers = {unit["forward"] for unit in units}
    unit_gradients = bool(units and "trainable" in units[0])
    for unit in units:
        if unit_gradients and any(unit["trainable"]):
            sizes = reduce_units[unit["forward"]]
            size = _unit_elements(unit, policy["fsdp"], gradients=True)
            # Nested submodules close before the enclosing layer.
            if unit["backward"] == unit["forward"]:
                sizes.append(size)
            else:
                sizes.insert(0, size)
    packet_layers = policy.get("expert_muon_packet_layers", 0)
    expert_banks = defaultdict(list)
    dense_banks = defaultdict(list)
    route_budget = policy.get("engram_route_cache_bytes", 0)
    peer_rows = {k: n for (k, _), n in zip(structure["engram"], policy.get("engram_peer_rows", ()))}

    def unshard_entry(layer, phase):
        return next(key for key in boundaries[layer, phase] if not placements[key].get("before_unshard"))

    for (layer, group), refs in reversed(tuple(buckets.items())):
        forward = boundaries[layer, "forward"][0]
        backward = unshard_entry(layer, "backward")
        last = boundaries[layer, "backward"][-1]
        mem = storage[layer]
        expert = group == "expert"
        packing = policy.get("expert_owner_packing", "cast") if expert else "cast"
        bucket_width = grad_width if packing == "cast" else 2
        stride = ep if expert else 1
        participants = ranks // stride
        sparse = group == "engram"
        shards = policy["engram_shards" if sparse else "expert_fsdp" if expert else "fsdp"]
        owners_count = participants if policy["optimizer_shard"] and not sparse else shards
        accumulate = not sparse and policy[group + "_grad_accum"] and (
            expert or policy["dense_grad_scope"] == "all" or 0 <= layer < depth)
        count = active = trainable = matrix_elements = 0
        slices = []
        for ref in refs:
            name = ref.name
            role, visual = owners[name]
            elements = prod(ref.shape) // stride
            count += elements
            inactive = visual and not meta["patches"]
            active += 0 if inactive else elements
            full = _ceil(ref.shape[0], shards)*ref.shape[1] if sparse else _ceil(elements, shards)
            host = sparse and policy["engram_offload"] == "full"
            mem["host_bytes" if host else "parameter_bytes"] += 2*full
            if ref.frozen:
                continue
            key = updates[name]
            opts = builder.calls[key.index].attrs["group"]
            table = policy.get("sinkhorn_steps") and ref.category in ("engram", "embedding", "output")
            muon = "shape" in opts
            state_bytes = 8 if muon else 12
            if muon and (packet_layers if expert else policy.get("dense_muon_owners")):
                state_bytes = 6  # FP32 master plus BF16 momentum
            if table:
                # Linear stores [hidden, vocab], while owners shard vocabulary rows.
                table_shape = ref.shape[::-1] if ref.category == "output" else ref.shape
                master = ref.dtype.lower() == "fp32"
                state_bytes = 4 if master else 6
                allocated = _ceil(table_shape[0], owners_count)*table_shape[1]
                mem["parameter_bytes"] += (4 if master else 2)*(_ceil(table_shape[0], shards)*table_shape[1])-2*full
            local = _ceil(elements, owners_count)
            if sparse:
                maximum = max(shape[f"refs.{layer}"] for shape in counts)
                unique = min(full, maximum * train["wave_count"] * ref.shape[1] * (ranks//shards))
                local = full
            else:
                unique = elements if accumulate else full
            offload = sparse and policy["engram_offload"] != "none"
            grad_bytes = unique * grad_width + (8*(unique // ref.shape[1]) if sparse else 0)
            if table:
                local = allocated
                if sparse:
                    grad_bytes = 2*local
            mem["host_bytes" if offload else "gradient_bytes"] += grad_bytes
            mem["host_bytes" if offload else "optimizer_bytes"] += local*state_bytes
            if inactive:
                meta.setdefault("inactive", []).append(key)
                continue
            trainable += elements
            producer = builder.calls[aggregates[name].index].inputs["gradient"].value_id.node
            precision[producer].pop("material_bytes", None)
            slices.append((producer, elements * bucket_width))
            owned[placements[forward]["pp"]] += min(elements, unique * shards) if sparse else elements * stride
            if sparse:
                local = unique
            assign(key, layer, "optimizer", role)
            shape = (local // ref.shape[1], ref.shape[1]) if sparse else (local,)
            name = ("engram" if sparse else role) + (".momentum" if muon else ".adamw")
            ops = [dict(name=name, shape=shape,
                        inputs=("fp32", policy["gradient_dtype"]), output_encoding={"format": "bf16"},
                        flops=(8 if muon else 16)*local, bytes=(2*state_bytes+grad_width+2)*local, dtype="fp32")]
            precision[key] = dict(ops=[dict(ops[0], host=True)] if offload else ops, matrices=[],
                                  audit=dict(ops[0], phase="optimizer", output_shape=shape, host=offload))
            if table:
                prefix = "engram" if sparse else role
                record = sinkhorn_update(prefix+".sinkhorn", table_shape, owners_count, ranks, policy,
                                         fused=sparse, master=master, gradient_bytes=2 if sparse else grad_width)
                precision[key] = record
                mem["optimizer_workspace_bytes"] = max(mem["optimizer_workspace_bytes"], record["workspace_bytes"])
                if sparse:
                    owned[placements[forward]["pp"]] += max(0, elements - unique*shards)
            if muon and expert and packet_layers:
                stage = placements[key]["pp"]
                shape = (ref.shape[0]//stride, *sorted(ref.shape[-2:]))
                layout_name = "gate_up" if role in ("expert.gate", "expert.up") else role
                expert_banks[stage, layer, layout_name].append((key, role, shape))
            elif muon and not expert and policy.get("dense_muon_owners"):
                dense_banks[placements[key]["pp"]].append((key, role, ref.shape))
            elif muon:
                shape = (ref.shape[0]//stride, *ref.shape[1:]) if expert else ref.shape
                matrix_elements += elements
                a, b = sorted(shape[-2:])
                mem["optimizer_workspace_bytes"] = max(mem["optimizer_workspace_bytes"], 4*(a*b+a*a))
                spans = precision[key]["spans"] = []
                for result in _matrix(compiler, role, shape, opts["iterations"], owners_count):
                    # Each owner iterates complete matrices with the same scratch.
                    for kind, size, start, end in result["spans"]:
                        spans.append((kind, _ceil(size, prod(shape[:-2])), len(ops)+start, len(ops)+end))
                    ops.extend(result["ops"])
                    audit = result["audit"]
                    precision[key]["matrices"].append(audit)
                    calls.append((audit["name"], audit["phase"], audit["inputs"]))
                spans.append(("optimizer_workspace", 4*(a*b+a*a), 0, len(ops)-1))

            if not sparse and train["wave_count"] > 1 and (accumulate or shards == 1):
                record = precision[last]
                record.setdefault("accumulates", {})[len(record["ops"])] = producer, elements * grad_width
                record["ops"].append(_accumulate(role, elements, policy["gradient_dtype"]))

        mem.setdefault("parameter_groups", {})[group] = dict(elements=count, trainable=trainable, shards=shards)
        if sparse:
            references = meta[f"refs.{layer}"]
            width = structure["table_width"]
            touched = unique // width if trainable else 0
            # Owner sharding pads whole rows. Padding occupies storage without
            # becoming a logical embedding or receiving a gradient.
            mem["parameter_groups"][group].update(references=references, touched_rows=touched,
                                                   owner_rows=full//width, allocated_elements=full*shards,
                                                   padding_elements=full*shards-count)
            padded = layer in peer_rows and references > 0
            if padded:
                # The global maximum source→owner count sets the stride. A zero
                # capacity requests the smallest possible stride, never padding
                # inferred from elapsed times or from a different input.
                capacity = (peer_rows[layer] or _ceil(references, shards))*shards
                check(capacity >= references, "Engram peer capacity below the reference count")
                mem["parameter_groups"][group].update(exchange_rows=capacity, balanced=not peer_rows[layer])
                move(forward, "engram.counts", "dp", "all_gather", 8*shards*shards, shards, timing="before")
                move(forward, "engram.request", "dp", "all_to_all", capacity*8, shards, timing="before",
                     **_padded_rows("engram.request", references, capacity, 8))
            else:
                move(forward, "engram.request", "dp", "all_to_all", references*8, shards, timing="before")
            rows_packet = None
            if policy["engram_offload"] == "full":
                move(forward, "engram.ids", "host", "p2p", references*8, 2, timing="before", direction="D2H")
                rows_packet = packet(forward, "engram.rows", "host", "p2p", (references,width), 2,
                                     policy["engram_row_comm"], timing="before", direction="H2D")
            if rows_packet and shards > 1 and references:
                i = len(transfers[forward])-1
                precision[forward].setdefault("handoffs", {})[i] = i+1
            lookup = lookups[layer]
            # A route cache retains IDs and permutations, not the remote values.
            # Recompute must re-fetch fresh packets at the actual lookup site.
            cached_route = bool(policy.get("engram_route_cache_bytes") and references)
            sender = lookup if cached_route else forward
            if cached_route:
                size = 3*references*8  # ID snapshot, local indices, inverse order
                check(size <= route_budget, "Engram route cache cannot hold all requested routes")
                route_budget -= size
                mem["activation_bytes"] += size
                move(sender, "engram.route_match", "dp", "all_reduce", 4, shards,
                     timing="before", repeat_lookup=True)
                precision[sender]["saved_route"] = size, last
            reply = packet(sender, "engram.reply", "dp", "all_to_all", (references,width), shards,
                           policy["engram_row_comm"], timing="before", material=rows_packet and rows_packet["output"])
            if (rows_packet or shards > 1) and references:
                index = len(transfers[sender])-1
                precision[sender].setdefault("row_packets", {})[index] = lookup
                if cached_route:
                    _owner_packets(transfers[sender][index], reply, mem, full, width, references)
                received = reply["output"] if shards > 1 else rows_packet["output"]
                for price in (precision[lookup], precision[lookup].get("recompute")):
                    if price:
                        price["row_read"] = price["reads"]["table"]
                        price["fresh_rows"] = cached_route
                        trace = price["audit"]["inputs"]["table"]
                        if received["dtype"] != trace["source"]:
                            change = compiler.convert("engram.reply", price["audit"]["phase"], received, trace["source"])
                            price["row_adapter"] = change["ops"]
            if trainable:
                sync = aggregates[refs[0].name]
                assign(sync, layer, "sync", "engram.replicas")
                fmt = policy["gradient_dtype"]
                first = len(transfers[last])
                if padded:
                    # Owner indices survive the forward. Return only dY, before
                    # embedding_dense_backward scatters into a zeroed shard.
                    move(producer, "engram.grad", "dp", "all_to_all", capacity*width*2, shards, timing="before",
                         **_padded_rows("engram.grad", references, capacity, width*2))
                    price = precision[producer]
                    check(price["audit"]["inputs"]["dy"]["source"] == "bf16", "expected BF16 table adjoints")
                    price["ops"][price["compute_index"]]["bytes"] += full*2
                    price["audit"]["bytes"] += full*2
                else:
                    grad = packet(last, "engram.grad", "dp", "all_to_all", (references,width), shards, fmt,
                                  metadata=8*references, source=fmt)
                packet(sync, "engram.replicas", "dp", "all_reduce", (touched,width), ranks//shards, fmt,
                       stride=shards, metadata=8*touched, source=fmt)
                if offload:
                    if references:
                        precision[last]["row_gradient"] = first, producer, references*(grad_width*width + 8)
                        if shards > 1:
                            precision[last].setdefault("handoffs", {})[first] = first+1
                            precision[last]["row_tags"] = first, 8*references
                    packet(last, "engram.grad.offload", "host", "p2p", (references,width), 2, fmt,
                           metadata=8*references, source=fmt, direction="D2H",
                           material=grad["output"] if shards > 1 else None)
                    if policy["engram_offload"] == "optimizer":
                        move(key, "engram.refresh", "host", "p2p", 2*touched*width, 2, direction="H2D")
            continue
        domain = "edp" if expert else "dp"
        codec = policy["expert_weight_comm" if expert else "weight_comm"]
        if expert and "expert_packet_layout" in meta:
            codec = dict(format="fp4", group=32, scale_dtype="ue8m0")
        gradient = policy["expert_gradient_comm" if expert else "gradient_comm"]
        phase = retained_phase(layer, group)
        retained = phase is not None
        if shards > 1 and active and (expert or layer not in wrapped_layers):
            if phase == "setup":
                forward = initial[refs[0].name]
                assign(forward, layer, "setup", group + ".weights")
            width = structure["intermediate"] if expert else 1
            shape = (active//width, width) if expert else (active,)
            name = group + ".weights"
            fetch = packet(forward, name, domain, "all_gather", shape, shards, codec, stride, "before", prefetch=True)
            expanded = layout(shape, fetch["output"]["dtype"], fetch["output"]["encoding"])["bytes"]
            weight = dict(group=group, size=expanded, retained=retained, index=len(transfers[forward])-1)
            precision[forward].setdefault("weights", []).append(weight)
            if retained:
                mem["retained_weight_bytes"] += expanded
            else:
                mem["forward_expanded_bytes"] += expanded
                mem["prefetch_bytes"] += fetch["wire_bytes"]
                rank = placements[forward]["pp"]
                rule = compiler.resolve(name, "backward", dict(communication=codec))["communication"]
                wire = layout(shape, rule["format"], rule)
                cached = expert and wire == fetch["audit"]["wire"] and packets[rank] >= wire["bytes"]
                if cached:
                    packets[rank] -= wire["bytes"]
                    mem["retained_weight_bytes"] += wire["bytes"]
                if trainable and (layer != -1 or meta["patches"] and not frozen_vision):
                    # GPU-resident packets take priority. A pinned host slot
                    # keeps the exact wire representation alive across replay.
                    spilled = (expert and not cached and wire == fetch["audit"]["wire"]
                               and host_packets[rank] >= wire["bytes"])
                    result = packet(backward, name, domain, "all_gather", shape, shards, codec, stride, "before",
                                    cached=cached or spilled, prefetch=True)
                    if spilled:
                        host_packets[rank] -= wire["bytes"]
                        mem["host_bytes"] += wire["bytes"]
                        weight["spill"] = wire["bytes"]
                        # Restore the encoded packet before the original receive
                        # codec. It has no new sender or collective rendezvous.
                        target = precision[backward]
                        target.setdefault("packets", {})[len(transfers[backward])] = result["audit"]["inputs"]
                        move(backward, name+".restore", "host", "p2p", wire["bytes"], 2,
                             timing="before", direction="H2D", prefetch=True, restore=True,
                             before=(), after=target.pop("gather"))
                    value = result["output"]
                    size = layout(shape, value["dtype"], value["encoding"])["bytes"]
                    mem["backward_expanded_bytes"] += size
                    weight["cached"] = cached
                    index = None if cached else len(transfers[backward])-1
                    precision[backward].setdefault("weights", []).append(
                        dict(group=group, size=size, cached=cached, index=index))
        if trainable:
            owner = next(ref.name for ref in refs if ref.name in updates)
            sync = aggregates[owner]
            assign(sync, layer, "sync", group + ".gradients")
            if group == "dense" and unit_gradients and layer in wrapped_layers:
                # HSDP first reduces a full gradient bucket across shards. The
                # replicas exchange only the resulting local padded shard.
                sizes = reduce_units.pop(layer, [])
                check(sizes, "missing gradient unit for a trainable layer")
                for size in sizes:
                    packet(last, "dense.gradients", domain, "reduce_scatter", (size,), shards,
                           gradient, source=policy["gradient_dtype"])
                    local_bytes = layout((size // shards,), gradient)["bytes"]
                    move(sync, "dense.replicas", domain, "all_reduce", local_bytes, participants//shards, shards)
                # Logical gradients within a boundary share the last release
                # fence. All producers must precede its first reduction.
                mem["gradient_bucket_bytes"] += trainable * grad_width
                record = precision[last]
                record.setdefault("buckets", {})[len(transfers[last])-1] = slices
            elif shards > 1:
                key = sync if accumulate else last
                wire_source = None if packing == "cast" else dict(dtype=gradient)
                result = packet(key, group + ".gradients", domain, "reduce_scatter", (trainable,), shards,
                                gradient, stride, source=policy["gradient_dtype"], material=wire_source)
                if expert and policy.get("expert_owner_exchange"):
                    transfer = transfers[key][-1]
                    fused = packing == "direct_accumulate"
                    if fused:
                        check(result["output"]["dtype"] == "fp32" and not transfer["before"],
                              "direct accumulation requires a native BF16 send and FP32 destination")
                        transfer["after"] = []
                        result["audit"].update(conversion_cost([]), workspace_bytes=0)
                    _owner_exchange(transfer, trainable, shards, gradient, accumulate=fused)
                    if not accumulate and train["overlap_grad_reduce"]:
                        precision[key]["async_reduction"] = len(transfers[key])-1
                if not accumulate:
                    mem["gradient_bucket_bytes"] += trainable*bucket_width
                    precision[key].setdefault("buckets", {})[len(transfers[key])-1] = slices
                    if train["wave_count"] > 1:
                        amount = _ceil(trainable, shards)
                        record = precision[key]
                        record.setdefault("post_reduce", {})[len(record["ops"])] = len(transfers[key])-1, amount * grad_width
                        record["ops"].append(_accumulate(group+".gradients", amount, policy["gradient_dtype"]))
            replicas = participants//shards
            collective = "reduce_scatter" if policy["optimizer_shard"] else "all_reduce"
            if group != "dense" or not unit_gradients or layer not in wrapped_layers:
                move(sync, group+".gradients", domain, collective,
                     layout((_ceil(trainable, shards),), gradient)["bytes"], replicas, stride*shards)
            if matrix_elements:
                for direction, timing in (("assemble", "before"), ("scatter", "after")):
                    move(updates[owner], group+".muon."+direction, domain, "all_to_all",
                         2*_ceil(matrix_elements, owners_count), owners_count, stride, timing)
            if policy["optimizer_shard"]:
                move(updates[owner], group+".publish", domain, "all_gather", 2*_ceil(trainable,shards),
                     replicas, stride*shards)

    anchors = {}
    for stage, weights in dense_banks.items():
        anchors[stage] = dense_packet(precision, weights, policy, ranks, train["gpus_per_node"], grad_width)
    if expert_banks:
        expert_packets(precision, expert_banks, packet_layers, policy["expert_fsdp"], ep,
                       policy["muon_steps"], grad_width, previous=anchors,
                       compute=policy.get("expert_muon_compute", "bf16"),
                       pipeline=policy.get("expert_muon_pipeline", 0))

    # FSDP wraps modules, not necessarily decoder layers. Each parameter is
    # sharded along dim 0 *before* the local shards are packed into a bucket.
    check(not reduce_units, "gradient unit has no logical producer")
    for phase in ("forward", "backward"):
        # Visit outer layers in reverse, but preserve the module registration
        # order inside a layer even when two wrappers share a boundary.
        ordered = units if phase == "forward" else sorted(units, key=lambda u: -u["forward"])
        for unit in ordered:
            shards = policy["fsdp"]
            dtype = unit["dtype"]
            elements = _unit_elements(unit, shards)
            retained = unit["backward"] is None
            layer = unit[phase]
            if layer is None:
                continue
            key = unshard_entry(layer, phase)
            name = "dense.weights." + dtype
            fetch = packet(key, name, "dp", "all_gather", (elements,), shards, dtype,
                           source=dtype, timing="before", prefetch=True)
            if policy.get("fsdp_copy_buffers"):
                _copy_bucket(transfers[key][-1], dtype, elements, shards)
            size = elements * BITS[dtype] // 8
            weight = dict(group="dense", size=size, retained=retained, index=len(transfers[key])-1,
                          module=True)
            precision[key].setdefault("weights", []).append(weight)
            if retained:
                storage[layer]["retained_weight_bytes"] += size
            else:
                storage[layer][phase + "_expanded_bytes"] += size
                if phase == "forward":
                    storage[layer]["prefetch_bytes"] += fetch["wire_bytes"]

    # Each gradient element contributes once, independently of optimizer state replication.
    norm = next(n for n in builder.calls if n.traits.get("norm_owners"))
    assign(norm.id, 0, "barrier", norm.op)
    size = norm.traits["reduce_bytes"]
    precision[norm.id] = dict(ops=[
        dict(name=norm.op, shape=(n,), dtype="fp32", flops=sum(norm_work(n).counts.values()),
             bytes=n*grad_width+size)
        for n in (_ceil(elements, ranks) for elements in owned)])
    move(norm.id, norm.op+".reduce", "global", "all_reduce", size, train["world_size"])
    shared = set()
    for layer, (ratio, kv, index, candidate) in enumerate(template.metadata["sources"]):
        forward = attention[layer, "forward", False]
        backward = attention[layer, "backward", False]
        if cp > 1:
            size = 2*meta["halo"]*structure["head_width"]*train["micro_batch_size"]
            if policy.get("halo_all_gather"):
                # All lanes send their tail, including the last lane. The
                # receiver selects its predecessor (successor for gradients).
                tail = min(rows, (structure["window"]-1)*train["micro_batch_size"])
                total = 2*tail*structure["head_width"]*cp
                retain = policy.get("retain_window_prefix")
                keep = dict(after=[dict(name="window.save", dtype="bf16", bytes=2*total//cp, flops=0)],
                            prefix_bytes=total//cp, replay=False) if retain else {}
                move(forward, "window.halo", "cp", "all_gather", total, cp, timing="before",
                     exchange_scratch=total, **keep)
                move(backward, "window.halo.grad", "cp", "all_gather", total, cp, exchange_scratch=total)
            else:
                move(forward, "window.halo", "cp", "p2p", size, 2, timing="before")
                move(backward, "window.halo.grad", "cp", "p2p", size, 2)
        if not ratio:
            continue
        groups = meta[f"global_groups.{index}"]
        width = structure["index_width"]
        latent = template.metadata["index_projection"] == "latent"
        key_width = width if latent else width*structure["index_heads"]
        for name, source, consumer, port in (
                ("kv", kv, forward, "compressed"),
                ("index", index, forward, "index"),
                ("index.keys", kv if latent else index, attention.get((layer,"forward",True)), "keys"),
                ("candidate", candidate, attention.get((candidate,"forward",True)), "candidates")):
            if source is None or (name == "index.keys" and layer != index):
                continue
            origin = attention[source, "forward", False]
            src, dst = placements[origin]["pp"], placements[forward]["pp"]
            if (source, name, dst) in shared:
                continue
            shared.add((source, name, dst))
            payload = builder.calls[consumer.index].inputs.get(port) if consumer else None
            require(payload is not None, "missing_payload", (layer, port), pending=True)
            value = payload.value_id
            if cp > 1 and name in ("kv", "index.keys"):
                label, cols = ("compressed.kv", structure["head_width"]) if name == "kv" else (name, key_width)
                packet(consumer, label, "cp", "all_gather", (groups, cols), cp, "bf16", timing="before", collect=value)
            amount = (precision[value.node]["material_bytes"] if value.node in placements
                      else byte_size(payload.spec.shape, payload.spec.dtype))
            if src != dst and amount:
                stride = abs(src-dst)*ranks
                # Keep the source value's identity across layers. The transfer
                # anchor may be a different operation from the tensor writer.
                if value.node not in placements:
                    require(builder.calls[value.node.index].phase == "source" and placements[consumer]["pp"] == src,
                            "missing_payload", value, pending=True)
                    precision[consumer].setdefault("staged_inputs", {})[value] = amount
                precision[origin].setdefault("payloads", {})[len(transfers[origin])] = (value,)
                move(origin, name+".send", "pp", "p2p", amount, 2, stride, source=src, destination=dst, replay=False,
                     target_pp_rank=dst, target_layer=layer)
                if name == "kv":
                    require(value in builder.gradients, "missing_payload_gradient", value, pending=True)
                    grad = builder.gradients[value].value_id.node
                    terms = tuple(v.value_id for _,v in builder.calls[grad.index].inputs.items()
                                  if hasattr(v, "value_id") and v.value_id.node in placements
                                  and placements[v.value_id.node]["pp"] == dst)
                    precision[backward].setdefault("payloads", {})[len(transfers[backward])] = terms
                    grad_size = sum(precision[term.node]["material_bytes"] for term in terms)
                    move(backward, "kv.grad", "pp", "p2p", grad_size, 2, stride, source=dst, destination=src,
                         target_pp_rank=src, target_layer=source)
        if policy.get("paired_fp4_cache") and kv == layer:
            scan = attention.get((layer, "forward", True))
            pair_context_sources(precision, transfers, scan, forward, cp)
    for key, gradients in sparse_gradients.items():
        forward = builder.calls[key.index]
        pairs = forward.domain["pairs"]
        if policy["attention_padding"] and pairs:
            ratio = template.metadata["regions"][key]["ratio"]
            pairs = _ceil(meta["attention"][ratio]["slots"], cp) * meta["heads"]
        _sparse_backward(forward, gradients, precision, pairs)
        if tile := policy.get("sparse_query_tile_rows"):
            joint = precision[gradients[0].id]
            if sink := sink_gradients.get(key):
                # dSink and the joint gradient use the same Delta = <O,dO>.
                # The tiled implementation already produces the per-head
                # gradient. Keep its value ID for downstream reductions.
                other = precision[sink.id]
                check(not transfers.get(sink.id) and len(other["ops"]) == 1 and
                      other["input_reads"].keys() <= joint["input_reads"].keys(),
                      "incompatible tiled attention sink gradient")
                # Parameter-gradient buffers already own the value when
                # its producer's material allocation was removed above.
                if size := other.get("material_bytes"):
                    joint["auxiliary"][other["output"]["id"]] = size
                joint["audit"]["gradient_shapes"]["sink"] = other["output"]["shape"]
                precision[sink.id] = dict(ops=[], fused_into=gradients[0].id)
            sparse_mqa(forward, precision[key], precision[gradients[0].id], pairs, tile,
                       policy["sparse_kv_access"], policy.get("sparse_mask_format"))
            if policy.get("materialize_rotary") and forward.attrs.get("rotary"):
                rotary_passes(forward, gradients[0], precision)
            if policy["sparse_kv_access"] == "window":
                sparse_window(forward, precision[key], precision[gradients[0].id], meta, structure,
                              template.metadata["regions"][key]["ratio"], tile,
                              train["micro_batch_size"], policy["attention_cache"])
    # Resolve every consumer against the materialized value on this rank.
    # Only the producer's own region can use a recomputed local copy.
    gathered = {}
    for key, record in precision.items():
        site = placements[key]
        for replay, price in ((False, record), (True, record.get("recompute"))):
            if not price or "shared_reads" not in price:
                continue
            layer = site["layer"] if replay or site["phase"] == "backward" else None
            if "collect" in price:
                _, value, tensor = price["collect"]
                gathered[site["pp"], value, layer] = (key, replay), tensor
            for value, (name, target) in price.pop("shared_reads").items():
                if value not in price["input_reads"]:
                    continue
                if cp > 1:
                    location = site["pp"], value, layer
                    if location not in gathered:
                        location = site["pp"], value, None
                    require(location in gathered, "missing_collect", location, pending=True)
                    anchor, actual = gathered[location]
                    price.setdefault("aggregate_from", {})[value] = anchor
                else:
                    local = replay_values if placements[value.node]["layer"] == layer else values
                    actual = local[value]
                require(tuple(actual["shape"]) == tuple(target["shape"]), "shared_shape", value, pending=True)
                spec = target.get("encoding", {"format":target["dtype"]})
                conversion = compiler.convert(name, "recompute" if replay else site["phase"], actual, spec)
                if conversion["ops"]:
                    price.setdefault("adapters", {})[value] = conversion["ops"]
    total = meta["vision_total_rows"]
    if batches := meta.get("vision_batches"):
        from ..planning.vision import bind_images
        bind_images(builder, placements, meta)
        batches["bytes"] = tuple(2*hidden*rows for rows in batches["totals"])
        move(batches["markers"], "vision.features", "cp", "all_reduce", 2*total*hidden, cp,
             timing="before", dtype="bf16", reduction="sum")
    elif total:
        replicas = meta["replicas"] // cp
        local_rows = meta["merged"] * cp
        products = 1 if frozen_vision else 3
        # Compensate the local row count for every linear in the post-merge projector.
        projector = sum(prod(n.inputs["w"].spec.shape) for n in builder.calls
                        if n.op == "Linear" and placements[n.id]["role"] in ("vision.align", "vision.project"))
        meta["group_flops"] = (total - local_rows)*2*products*projector*replicas
        for phase in ("forward",) if frozen_vision else ("forward", "backward"):
            name = "vision.features" if phase == "forward" else "vision.features.grad"
            packet(boundaries[-1, phase][-1], name, "cp", "all_reduce", (total, hidden), cp, "bf16")
    if head_sources:
        # The shared graph spans the largest target. Effective FLOPs use
        # the number of actually supervised rows, including both adjoints.
        products = sum(node.work.flops for node in builder.calls
                       if node.phase in ("forward", "backward") and placements[node.id]["role"] == "head.output")
        extra = ranks*meta["supervised"] - sum(head_sources)
        meta["group_flops"] = meta.get("group_flops", 0) - extra*(products//meta["supervised"])
    # Decode scratch expires before gradient reduction consumes the bucket.
    for mem in storage.values():
        mem["forward_workspace_bytes"] += mem["forward_expanded_bytes"]
        mem["backward_workspace_bytes"] = (mem["backward_expanded_bytes"] + mem["replay_bytes"]
            + max(mem["backward_workspace_bytes"], mem["gradient_bucket_bytes"]))
        mem["workspace_bytes"] = max(mem[k+"_workspace_bytes"] for k in ("forward", "backward", "optimizer"))
    validate_policy(policy["precision_policy"], calls)


def _accumulate(role, elements, dtype):
    return dict(name=role + ".add_previous", dtype="fp32", inputs=(dtype, dtype), output_encoding={"format": dtype},
                shape=(elements,), flops=elements, bytes=BITS[dtype]//8*elements, after_first_wave=True)


def _join(first, second):
    """Two homogeneous projections share a single packed physical launch."""
    left, right = first["audit"], second["audit"]
    a, b = first["compute_index"], second["compute_index"]
    op, other = first["ops"][a], second["ops"][b]
    check(all(left[k] == right[k] for k in ("compute","output_encoding","accumulate","output_shape"))
          and op["inputs"] == other["inputs"] and op["output_encoding"] == other["output_encoding"],
          "incompatible paired projection formats")
    # Both conversion chains survive. Only the two matrix operations share a leaf.
    ops = first["ops"][:a] + second["ops"][:b] + [op] + first["ops"][a+1:] + second["ops"][b+1:]
    positions = {id(item): i for i, item in enumerate(ops)}
    positions[id(other)] = a + b
    spans, reads, slots, inputs = [], {}, {}, {}
    input_reads, weight_reads = defaultdict(list), defaultdict(list)
    for part, prefix in ((first, ""), (second, right["name"] + ".")):
        index = [positions[id(item)] for item in part["ops"]]
        spans.extend((kind, size, index[i], index[j]) for kind, size, i, j in part["spans"])
        reads.update((prefix + port, index[i]) for port, i in part["reads"].items())
        slots.update((prefix + port, slot) for port, slot in part["slots"].items())
        inputs.update((prefix + port, trace) for port, trace in part["audit"]["inputs"].items())
        for target, field in ((input_reads, "input_reads"), (weight_reads, "weight_reads")):
            for key, readers in part[field].items():
                target[key].extend(index[i] for i in readers)
    first.update(ops=ops, compute_index=a+b, write_index=max(i for i, item in enumerate(ops) if not item.get("fused")),
                 spans=spans, reads=reads, slots=slots, input_reads=input_reads, weight_reads=weight_reads)
    if "material_bytes" in second:
        first["material_bytes"] += second["material_bytes"]
    first["workspace_bytes"] = left["workspace_bytes"] = workspace_peak(spans)
    for key in ("cache_bytes", "weight_cache_bytes"):
        first[key] += second[key]
        left[key] = first[key]
    left["name"] = op["name"] = "expert.gate_up"
    left["output_shape"] = op["shape"] = (*op["shape"][:-1], 2 * op["shape"][-1])
    left.update(inputs=inputs, **conversion_cost(ops))
    for key in ("flops", "bytes"):
        op[key] += other[key]
        left[key] = op[key]
    return first["workspace_bytes"]


def bind_regions(graph, task, catalog):
    """Bind an explicitly replicated single-stage region through ordinary kernel rules."""
    train = task.get("placement", {})
    fields(train, "region", ("pp", "world_size"), ("vpp", "cp", "wave_count", "expand_replicas"))
    if (graph.attempts or "placement" in graph.metadata or task.get("precision_policy")
            or task.get("precision_overrides") or graph.metadata.get("precision_instances")
            or any(type(train.get(k, 1)) is not int or train.get(k, 1) != 1
                   for k in ("pp", "vpp", "cp", "wave_count"))):
        raise InputError("unsupported_region", "placement")
    placement, precision, transfers, storage = {}, {}, {}, {}
    for node in graph.calls:
        choices = [] if node.phase == "source" else [r for r in catalog.kernels(node, None) if "region" in r]
        if not choices:
            continue
        validate(len(choices)==1, "ambiguous_region", node.id)
        rule, = choices
        fields(rule, "kernel", ("op","id","version","region","family"), ("match",))
        region = rule["region"]
        fields(region, "region", ("bytes","dtype"), ("storage","transfers"))
        phase = {"initialize":"setup","update":"optimizer"}.get(node.phase, node.phase)
        placement[node.id] = dict(layer=0, pp=0, vpp=0, phase=phase)
        output = node.outputs.entries[0][1]
        op = dict(name=node.op, shape=getattr(getattr(output, "spec", None), "shape", ()),
                  implementation=(rule["id"],rule["version"]), dtype=region["dtype"],
                  bytes=count(region["bytes"]), flops=node.work.flops or sum(node.work.counts.values()))
        precision[node.id] = dict(ops=(op,))
        transfers[node.id] = region.get("transfers", ())
        for move in transfers[node.id]:
            fields(move, "transfer", ("name","bytes","domain","collective","group_size","stride"))
            validate(move["domain"]=="dp" and move["group_size"]==train["world_size"]
                     and move["stride"]==1 and count(move["bytes"]), "placement", node.id)
        for name, size in region.get("storage", {}).items():
            if name in storage or name not in ("parameter_bytes","activation_bytes","gradient_bytes","optimizer_bytes"):
                raise InputError("storage", node.id, name)
            storage[name] = count(size)
    required = {"activation_bytes","parameter_bytes"} if graph.parameters else {"activation_bytes"}
    validate(required <= storage.keys(),"storage","region")
    return replace(graph, metadata=dict(graph.metadata, placement=placement, precision=precision,
                                       storage={0:storage}, transfers=transfers, replicas=train["world_size"], waves=(0,)))
