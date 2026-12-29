"""Execution costs for packed, tiled attention. Only local plans see context shards."""
from functools import lru_cache
from itertools import accumulate, pairwise

from ..common.contracts import check
from ..model.precision import workspace_peak


def ceildiv(n, d):
    return (n+d-1)//d


@lru_cache(maxsize=512)
def index_tiles(documents, ratio, cp, lane, tile_rows, topk, block_width, blocks, physical=None, score_bytes=4):
    """Intersect contiguous CP intervals with documents. Keys keep the full document width.

    A query CTA takes the maximum causal bound over eight queries. The vector
    scorer rounds the bound up to 128 keys, even when a later mask rejects
    most candidates. The last CTA still issues a complete matrix product.
    """
    check(score_bytes in (2, 4), "unsupported index score format")
    length = sum(documents)
    check(physical is None or length <= physical, "invalid document lengths")
    shard, remainder = divmod(length if physical is None else physical, cp)
    check(not remainder and 0 <= lane < cp and ratio > 0, "invalid context shard")
    lo, hi = lane*shard, (lane+1)*shard
    slots = issued = live = chosen = block_scores = selected_blocks = 0
    tiles = scratch = sort_scratch = key_rows = 0
    for left, right in pairwise(accumulate(documents, initial=0)):
        width = (right-left)//ratio
        if not width:
            continue
        for start in range(max(lo, left), min(hi, right), tile_rows):
            end = min(start+tile_rows, hi, right)
            rows = end-start
            tiles += 1
            slots += rows*width
            key_rows += width
            chosen += rows*min(topk, width)
            groups = ceildiv(width, block_width)
            block_scores += rows*groups
            selected_blocks += rows*min(blocks, groups)
            scratch = max(scratch, rows*width)
            live_bytes = (1+score_bytes)*width + (24+score_bytes)*min(topk, width)
            sort_scratch = max(sort_scratch, rows*live_bytes)
            for q in range(start, end, 8):
                stop = min(q+8, end)
                limit = ((stop-left)//ratio)
                padded = ceildiv(limit, 128)*128
                issued += 8*padded
                live += (stop-q)*min(width, padded)
    return slots, issued, live, chosen, block_scores, selected_blocks, tiles, scratch, key_rows, sort_scratch


def vector_index(price, node, meta, structure, ratio, candidate, tile_rows, batch, *, score_dtype="fp32"):
    """Mask, fill and select in the stored score format, independent of accumulation.

    The scorer streams K once per query tile under ideal intra-tile reuse.
    The packed flags are a post-score filter. A multiblock radix selector
    reads the row for each 8-bit digit and once more to gather winners.
    """
    at = price["compute_index"]
    check(at == price["write_index"], "index selection requires native integer output")
    main = price["ops"][at]
    heads, dim, topk = (node.attrs[k] for k in ("heads", "width", "k"))
    score_bytes = {"bf16": 2, "fp32": 4}[score_dtype]
    # One radix digit per byte, then one final gather of the winners.
    passes = score_bytes
    scan_bytes = (passes+1)*score_bytes
    pair_bytes = score_bytes+8
    price["audit"].update(score_dtype=score_dtype, radix_passes=passes)
    # The logical index is int32. The selector actually stores a padded
    # int64 packet until the sparse slot builder narrows its addresses.
    width = min(topk, meta[f"global_groups.{node.attrs['layer']}"])
    output_bytes = 8*meta["tokens"]*width
    price["material_bytes"] = price["output"]["storage_bytes"] = output_bytes
    price["audit"].update(storage_dtype="int64", resident_bytes=output_bytes)
    lanes = []
    cp = meta["cp"]
    packs = meta.get("index_documents_by_dp", (meta["documents"],))
    for member in range(cp*len(packs)):
        replica, lane = divmod(member, cp)
        stats = index_tiles(tuple(packs[replica]), ratio, cp, lane, tile_rows, topk,
                            structure["block_size"], structure["blocks"], meta["tokens"]*cp//batch, score_bytes)
        slots, issued, visible, chosen, groups, kept, tiles, scratch, keys, sort_scratch = stats
        # Causal bool mask and -inf initialization. Computed scores are written
        # only for CTAs below the bound. Unpack/pack uses eight flags per byte.
        mask = dict(name=main["name"]+".mask", shape=(batch*slots,), dtype="fp32",
                    flops=batch*slots, bytes=(1+score_bytes)*batch*slots, tiles=batch*tiles)
        operands = 2*(meta["tokens"]*heads*(dim+1) + batch*keys*node.inputs["keys"].spec.shape[1])
        scan = dict(main, flops=2*batch*issued*heads*dim, bytes=operands+(1+score_bytes)*batch*visible,
                    issued_pairs=batch*issued, score_elements=batch*slots, tiles=batch*tiles,
                    vector_flops=batch*issued*(3*heads-1))
        # Each selected score is paired with one int64 index.
        selection = scan_bytes*slots + pair_bytes*chosen
        if candidate == "source":
            # Block maxima, block selection and scatter to packed flags.
            selection += (score_bytes*slots + (score_bytes+scan_bytes)*groups +
                          2*pair_bytes*kept + slots + ceildiv(slots, 8))
        elif candidate == "reuse":
            # Unpack a byte mask and masked_fill a new scores tensor.
            selection += ceildiv(slots, 8) + (2+2*score_bytes)*slots
        select = dict(name=main["name"]+".topk", shape=(batch*slots, topk), dtype="fp32",
                      flops=0, bytes=batch*selection, tiles=batch*tiles,
                      candidate=candidate, score_dtype=score_dtype, radix_passes=passes)
        # Sorted key order is required even though topk is unsorted.
        # Minimum sort traffic: input, sorted values and permutation.
        # Gather a score, test finiteness, replace invalid indices by -1.
        winners = batch*chosen
        order = dict(name=main["name"]+".order", shape=(winners,), dtype="fp32",
                     flops=0, bytes=winners*(24 + 8+2*score_bytes + 1+score_bytes + 17), tiles=batch*tiles)
        # Initialize the destination (including pad), test sign, add the
        # document offset, select the sentinel and copy into the slice.
        remap = dict(name=main["name"]+".rebase", shape=(winners,), dtype="fp32",
                     flops=0, bytes=output_bytes+winners*(9+16+17+16), tiles=batch*tiles)
        # One document tile at a time. Keep the larger of scoring and filtering.
        # Keep a nonempty allocation descriptor even for a padding-only
        # lane. Its zero-byte physical reservation is bound per replica.
        # During the sort the mask and score tile are still live, as
        # are both topk outputs and the two int64 sort outputs.
        score_buffers = 2 if candidate == "reuse" else 1
        work = max(scratch*(1+score_buffers*score_bytes), sort_scratch)
        ops = [*price["ops"][:at], mask, scan, select, order, remap]
        spans = [(kind, size, start, end+1 if end == at else end)
                 for kind, size, start, end in price["spans"]]
        spans.append(("workspace", work, at, at+4))
        lanes.append(dict(ops=ops, spans=spans, workspace_bytes=workspace_peak(spans)))
    for ids in price["input_reads"].values():
        ids[:] = [i+1 if i == at else i for i in ids]
    price["compute_index"] = at+1
    price["write_index"] = at+4
    price["context_prices"] = lanes
    price["workspace_bytes"] = max(p["workspace_bytes"] for p in lanes)
    price["audit"]["context_work"] = [
        dict(flops=sum(op["flops"] for op in row["ops"]), bytes=sum(op["bytes"] for op in row["ops"]),
             workspace=row["workspace_bytes"]) for row in lanes]


def packed_attention(node, price):
    """Stream separate images without an explicit square score or index buffer."""
    domain = node.domain
    main = price["ops"][price["compute_index"]]
    # Per-score scale, row maximum, shift, exponential and sum. The final
    # normalization acts on the output vector of each row.
    vector = 5*domain["pairs"] + domain["rows"]*domain["heads"]*domain["d"]
    if main["dtype"] == "fp32":
        main["flops"] += vector
    else:
        main["vector_flops"] = vector
    price["audit"].update(vector_flops=vector, flops=main["flops"])
    if not domain["rotary"]:
        return
    check(len(price["ops"]) == 1 and main["output"] == "bf16" and main["dtype"] == "bf16",
          "in-place packed QK rotation requires native BF16")
    rows, heads, tail = domain["rows"], domain["heads"], domain["rotary"]
    # Rotate Q,K in their joint buffer. Share one FP32 sin/cos pair across heads.
    op = dict(name=main["name"] + ".rotate", dtype="fp32", shape=(rows, 2*heads*tail),
              bytes=rows*tail*(8*heads+4), flops=node.work.counts["rotary"])
    if node.phase == "forward":
        price["ops"].insert(0, op)
        price["compute_index"] = price["write_index"] = 1
        price["input_reads"][node.inputs["qkv"].value_id] = [0, 1]
    else:
        price["ops"].append(op)
    price["audit"]["rotation"] = op


def sparse_mqa(forward, price, adjoint, issued, tile_rows, access):
    """Padded BF16 sparse MQA with shared K/V and FP32 scatter-add.

    Count one cache-line stream per distinct query/slot, shared by the
    heads of one CTA. The resident alternative only charges bank traffic,
    bounding the uncertainty in converting global accesses to HBM bytes.
    """
    dim, heads = forward.attrs["d"], forward.attrs["heads"]
    rows = forward.inputs["q"].spec.shape[0]
    visible = forward.domain["pairs"] // heads
    tiles = ceildiv(rows, tile_rows)
    slots = issued // heads
    groups = ceildiv(heads, 64)
    check(slots >= visible, "sparse tiles do not cover visible pairs")

    for record in (price, price.get("recompute"), adjoint):
        if not record:
            continue
        backward = record is adjoint
        audit = record["audit"]
        main = record["ops"][record["compute_index"]]
        check(main["dtype"] == "bf16" and main["output"] == "bf16", "BF16 sparse MQA required")
        bank = sum(audit["inputs"][k]["result"]["access_bytes"]
                   for k in ("kv", "global_kv") if k in audit["inputs"])
        # A query CTA issues on all slots. Invalid gather addresses are
        # predicated off. A shared KV vector is fetched once for QK and PV.
        gather = 2*dim*visible*groups if access == "streaming" else bank
        # Fused slot construction writes int32 addresses which the gather reads.
        main["bytes"] += gather-bank + (4 if backward else 8)*slots
        main.update(query_tiles=tiles, issued_slots=slots, valid_slots=visible,
                    gather_bytes=gather, vector_flops=(7 if backward else 5)*issued)
        if backward:
            scatter = 8*dim*visible*groups if access == "streaming" else 4*bank
            main.update(scatter_bytes=scatter)
            main["bytes"] += scatter
            _dkv_steps(record, rows, heads, dim, bank, tile_rows)
        audit.update(gather_bytes=gather, issued_slots=slots, valid_slots=visible,
                     bytes=sum(op["bytes"] for op in record["ops"]),
                     workspace_bytes=record["workspace_bytes"])


def rotary_passes(forward, gradient, prices):
    """Out-of-place partial RoPE around a tiled attention implementation.

    The BF16 prefix is copied unchanged. Each pair in the rotated tail uses
    four multiplies and two adds. Charge one FP32 sin/cos table per token
    per pass (shared across heads), and one full read and write per vector.
    """
    rows, width = forward.inputs["q"].spec.shape
    dim, tail = forward.attrs["d"], forward.attrs["rotary"]
    check(tail % 2 == 0, "rotary channels must form pairs")

    def rotation(name, columns):
        return dict(name="rotary." + name, shape=(rows, columns), dtype="fp32",
                    flops=3 * rows * (columns // dim) * tail,
                    bytes=4 * rows * (columns + tail))

    def finalize(record):
        record["workspace_bytes"] = workspace_peak(record["spans"])
        record["audit"].update(bytes=sum(op["bytes"] for op in record["ops"]),
                               flops=sum(op["flops"] for op in record["ops"]),
                               workspace_bytes=record["workspace_bytes"])

    # Keep the original writer/reader mapping for the instruction's final
    # tensor. Each unrotated intermediate lives until its separate copy.
    for name, columns, key in (("q", width, forward.inputs["q"].value_id.node),
                               ("kv", dim, forward.inputs["kv"].value_id.node),
                               ("out", width, forward.id)):
        price = prices[key]
        for record in (price, price.get("recompute")):
            if record is None:
                continue
            check(record["output"]["dtype"] == "bf16" and record["material_bytes"] == 2*rows*columns,
                  "explicit rotary requires materialized BF16 inputs")
            if name == "out":
                # Remove Q/K arithmetic previously fused into attention.
                record["ops"][record["compute_index"]]["flops"] -= forward.work.counts["rotary"]
            end = len(record["ops"])
            record["spans"].append(("workspace", 2*rows*columns, record["write_index"], end))
            record["ops"].append(rotation(name, columns))
            record["write_index"] = end
            finalize(record)

    adjoint = prices[gradient.id]
    main = adjoint["ops"][adjoint["compute_index"]]
    main["flops"] -= forward.work.counts["rotary"]
    adjoint["ops"].insert(0, rotation("dout", width))
    adjoint["compute_index"] += 1
    for value, reads in adjoint["input_reads"].items():
        reads[:] = [0 if value == gradient.inputs["dy"].value_id else i+1 for i in reads]
    adjoint["spans"] = [(kind, size, a+1, b+1) for kind, size, a, b in adjoint["spans"]]
    adjoint["spans"].append(("workspace", 2*rows*width, 0, adjoint["compute_index"]))
    for port, columns in (("q", width), ("kv", dim)):
        if port in main["gradient_shapes"]:
            start = adjoint["compute_index"] if port == "q" else adjoint["write_index"] + 1
            adjoint["spans"].append(("workspace", 2*rows*columns, start, len(adjoint["ops"])))
            adjoint["ops"].append(rotation("d" + port, columns))
    adjoint["write_index"] = len(adjoint["ops"]) - 1
    finalize(adjoint)


def _dkv_steps(record, rows, heads, dim, bank, tile_rows):
    """FP32 dKV buffer per query tile, reuse it after conversion and summation."""
    main, = record["ops"]
    tiles = ceildiv(rows, tile_rows)
    scratch = 2*bank  # one FP32 per BF16 bank element
    elements = rows*heads
    scalar = 4*elements
    output = elements*dim
    name = main["name"]

    def step(suffix, volume, work=0):
        return dict(name=name+"."+suffix, shape=main["shape"], dtype="fp32",
                    bytes=volume, flops=work, query_tiles=tiles)

    # Account for the original O read and row dot product here, not twice.
    # dO is read in both the dot kernel and the matrix kernel. dKV is
    # actually written by the conversion, not by the atomic scatter.
    main["bytes"] += scalar - 2*output - bank
    main["flops"] -= 2*output
    check(main["bytes"] >= 0 and main["flops"] >= 0, "inconsistent sparse adjoint")
    ops = [step("clear_dkv", tiles*scratch),
           step("delta", 4*output+scalar, 2*output), main,
           step("convert_dkv", tiles*(scratch+bank), tiles*bank//2),
           step("sink_reduce", 2*scalar+4*tiles*heads, elements)]
    spans = [("workspace", scratch, 0, 3),
             ("workspace", 4*min(rows, tile_rows)*heads, 1, 4)]
    if tiles > 1:
        # Each additional BF16 partial reads both inputs and writes a sum.
        ops.append(step("sum_dkv", 3*bank*(tiles-1), bank//2*(tiles-1)))
        spans.append(("workspace", bank, 3, len(ops)-1))
    for indices in record["input_reads"].values():
        indices[:] = [2 for _ in indices]
    record.update(ops=ops, compute_index=2, write_index=len(ops)-1,
                  spans=spans, workspace_bytes=workspace_peak(spans))
