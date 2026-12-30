"""Execution costs for packed, tiled attention. Only local plans see context shards."""
from collections import Counter
from functools import lru_cache

from ..common.contracts import check
from ..model.precision import layout, workspace_peak


def ceildiv(n, d):
    return (n+d-1)//d


def pair_context_sources(prices, transfers, scan, attention, cp):
    """One CP packet of NVFP4 KV and MXFP4 keys. Cache its codes for replay."""
    check(scan in prices and "collect" in prices[scan] and "collect" in prices[attention],
          "a paired packet needs two local sources")
    encode, decode, components = [], [], []
    for key, group, scale in ((attention, 16, "e4m3"), (scan, 32, "ue8m0")):
        i, _, tensor = prices[key]["collect"]
        message = transfers[key][i]
        rows, width = tensor["shape"]
        check(tensor["dtype"] == "bf16" and not rows % cp and not width % group
              and message["bytes"] == rows*width*2 and not message["before"] and not message["after"],
              "paired FP4 packets require whole groups and native BF16 endpoints")
        code = layout((rows, width), "fp4", dict(group=group, scale_dtype=scale))
        components.append(code)
        total = message["bytes"] + code["bytes"]
        # Fused quantize and pack: absolute value, max, scale and conversion.
        encode.append(dict(name=message["name"]+".encode", dtype="fp32", scalar_issue=True,
                           shape=(rows//cp, width), bytes=total//cp, flops=4*rows*width//cp))
        decode.append(dict(name=message["name"]+".decode", dtype="fp32", scalar_issue=True,
                           shape=(rows, width), bytes=total, flops=2*rows*width))

    ki, value, _ = prices[attention]["collect"]
    si = prices[scan]["collect"][0]
    total = sum(part["bytes"] for part in components)
    packet = transfers[scan][si]
    packet.update(name="context.paired", bytes=total, before=encode, after=decode,
                  encoding=tuple(c["encoding"] for c in components),
                  paired_source=(value.node, attention), decoded_bytes=transfers[attention][ki]["bytes"])
    # The second logical read is served by the same gather. In the replay
    # only the KV part is unpacked, with no new sender or rendezvous.
    local = dict(decode[0], domain="cache", timing="before", replay_only=True, packet_from=scan)
    transfers[attention][ki] = local
    replay = prices[attention]["recompute"]
    replay.pop("replace_transfer")
    for record, name, wire, ops in (
        (prices[scan], "index.keys", total, encode+decode),
        (prices[attention], "compressed.kv", 0, ()),
        (replay, "compressed.kv", 0, (decode[0],)),
    ):
        audit = next(item for item in record["messages"] if item["name"] == name)
        audit.update(communication="paired_fp4", wire=dict(bytes=wire, access_bytes=wire, components=components),
                     conversions=ops, conversion_bytes=sum(op["bytes"] for op in ops),
                     conversion_instructions=sum(op["flops"] for op in ops))


def _documents(lengths, alignment):
    """Padding changes the next physical offset, never the valid key count."""
    left = 0
    for length in lengths:
        yield left, left+length
        left += ceildiv(length, alignment)*alignment


@lru_cache(maxsize=4096)
def index_tiles(documents, ratio, cp, lane, tile_rows, topk, block_width, blocks, physical=None,
                score_bytes=4, sms=0, *, full_query_rows=0, alignment=1):
    """Intersect contiguous CP intervals with documents. Keys keep the full document width.

    A query CTA takes the maximum causal bound over eight queries. The vector
    scorer rounds the bound up to 128 keys, even when a later mask rejects
    most candidates. The last CTA still issues a complete matrix product.
    The nonpersistent variant uses full_query_rows queries per CTA and
    computes all key tiles before masking, including future keys.
    """
    check(score_bytes in (2, 4), "unsupported index score format")
    length = sum(ceildiv(n, alignment)*alignment for n in documents)
    check(physical is None or length <= physical, "invalid document lengths")
    shard, remainder = divmod(length if physical is None else physical, cp)
    check(not remainder and 0 <= lane < cp and ratio > 0, "invalid context shard")
    lo, hi = lane*shard, (lane+1)*shard
    slots = issued = live = chosen = block_scores = selected_blocks = 0
    tiles = scratch = sort_scratch = key_rows = 0
    query_loads = key_loads = radix_requests = radix_peak = 0
    selections, sorts = Counter(), Counter()
    range_bytes = 0
    for left, right in _documents(documents, alignment):
        width = (right-left)//ratio
        if not width:
            continue
        for start in range(max(lo, left), min(hi, right), tile_rows):
            end = min(start+tile_rows, hi, right)
            rows = end-start
            tiles += 1
            slots += rows*width
            key_rows += width
            if sms:
                # The persistent scorer loads the query and its weights
                # before the serial loop, including CTAs with zero iterations.
                query_loads += rows*ceildiv(width, 128 if full_query_rows else 128*64)
                extra, requests = _radix_storage(rows, width, score_bytes, sms)
                count_radix_grids(selections, sorts, rows, width, score_bytes, topk, sms)
                range_bytes += 8*min(width, topk)
                radix_peak = max(radix_peak, extra + rows*((1+score_bytes)*width +
                                                           (8+score_bytes)*min(width, topk)))
                radix_requests += requests
            chosen += rows*min(topk, width)
            groups = ceildiv(width, block_width)
            block_scores += rows*groups
            selected_blocks += rows*min(blocks, groups)
            scratch = max(scratch, rows*width)
            live_bytes = (1+score_bytes)*width + (24+score_bytes)*min(topk, width)
            sort_scratch = max(sort_scratch, rows*live_bytes)
            if full_query_rows:
                grid_x = ceildiv(rows, full_query_rows)
                issued += grid_x*full_query_rows*ceildiv(width, 128)*128
                live += rows*width
                key_loads += grid_x*width
                continue
            for q in range(start, end, 8):
                stop = min(q+8, end)
                limit = ((stop-left)//ratio)
                padded = ceildiv(limit, 128)*128
                issued += 8*padded
                live += (stop-q)*min(width, padded)
                key_loads += min(width, padded)
    counts = slots, issued, live, chosen, block_scores, selected_blocks, tiles, scratch, key_rows, sort_scratch
    if not sms:
        return counts
    return counts + (query_loads, key_loads, radix_requests, radix_peak,
                     tuple(selections.items()), tuple(sorts.items()), range_bytes)


@lru_cache(maxsize=4096)
def _radix_items(rows, width, sms):
    # TensorTopK.cu, should_use_multiblock and get_items_per_thread.
    threshold = next((width_min for upper, width_min in ((20, 20000), (40, 10000), (80, 8000),
                      (199, 5000), (799, 3000), (4000, 800)) if rows <= upper), 400)
    if width < threshold or max(rows, width) >= 2**32:
        return 0
    threads = 256
    blocks = 65536//(threads*40)
    return min(64, max(4, ceildiv(rows*width, sms*blocks*threads)))


def count_radix_grids(selections, sorts, rows, width, item, k, sms):
    """Accumulate dependent loops by geometry, keeping launch boundaries.

    A work item describes the full CTAs and the short final CTA of each
    row separately. The following sort always uses int64 indices, even
    for 32-bit tensor addressing. Counts exclude the padded sort slots
    from the logical key and value volumes.
    """
    items = _radix_items(rows, width, sms)
    if items:
        full, extra = divmod(width, 256*items)
        address = 32 if rows*width < 2**31-1 else 64
        dtype = "bf16" if item == 2 else "fp32"
        grid = rows*full, items, rows if extra else 0, ceildiv(extra, 256), rows*width*item
        selections[(f"histogram.{dtype}.i{address}", *grid)] += item
        selections[(f"gather.{dtype}.i{address}", *grid)] += 1
    # CUDA small-sort dispatch rounds 129..1024 keys to one 32-thread
    # block of 32 items/thread. Four bits of the 64-bit key per iteration.
    if 128 < min(k, width) <= 1024 and rows*min(k, width) < 2**31-1:
        sorts[("sort.i64.1024", rows, 16, 0, 0, 0)] += 1


def _radix_storage(rows, width, item, sms):
    """CUDA multiblock TopK (TensorTopK.cu), conservative counter traffic.

    The 8-bit histogram uses 256 short counters per CTA. Prefix state
    uses one uint32 per digit per slice. Both are scratch, not model tensors.
    """
    items = _radix_items(rows, width, sms)
    if not items:
        return 0, 0
    ctas = rows*ceildiv(width, 256*items)
    histogram, prefix = 256*2*ctas, 256*4*rows
    scratch = histogram + prefix + rows*(item+8+8) + 8*ctas
    return scratch, 2*item*(histogram+prefix)


def vector_index(price, node, meta, structure, ratio, candidate, policy, batch):
    """Mask, fill and select in the stored score format, independent of accumulation.

    The scorer streams K once per query tile under ideal intra-tile reuse.
    The packed flags are a post-score filter. A multiblock radix selector
    reads the row for each 8-bit digit and once more to gather winners.
    """
    at = price["compute_index"]
    check(at == price["write_index"], "index selection requires native integer output")
    main = price["ops"][at]
    heads, dim, topk = (node.attrs[k] for k in ("heads", "width", "k"))
    tile_rows = policy["index_query_tile_rows"]
    score_dtype = policy.get("index_score_dtype", "fp32")
    cache = policy.get("attention_cache")
    full = policy.get("index_score_kernel") == "full"
    full_query_rows = max(128//heads, 1) if full else 0
    score_bytes = {"bf16": 2, "fp32": 4}[score_dtype]
    # One radix digit per byte, then one final gather of the winners.
    passes = score_bytes
    scan_bytes = (passes+1)*score_bytes
    pair_bytes = score_bytes+8
    price["audit"].update(score_dtype=score_dtype, radix_passes=passes, query_block=full_query_rows or 8,
                          causal_pruning=not full)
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
                            structure["block_size"], structure["blocks"], meta["tokens"]*cp//batch,
                            score_bytes, cache[0] if cache else 0, full_query_rows=full_query_rows,
                            alignment=meta.get("index_document_alignment", 1))
        slots, issued, visible, chosen, groups, kept, tiles, scratch, keys, sort_scratch = stats[:10]
        # Causal bool mask and -inf initialization. Computed scores are written
        # only for CTAs below the bound. Unpack/pack uses eight flags per byte.
        fill = 0 if full else score_bytes
        mask = dict(name=main["name"]+".mask", shape=(batch*slots,), dtype="fp32",
                    flops=batch*slots, bytes=(1+fill)*batch*slots, tiles=batch*tiles)
        operands = 2*(meta["tokens"]*heads*(dim+1) + batch*keys*node.inputs["keys"].spec.shape[1])
        scan = dict(main, flops=2*batch*issued*heads*dim, bytes=operands+(1+score_bytes)*batch*visible,
                    issued_pairs=batch*issued, score_elements=batch*slots, tiles=batch*tiles,
                    mma_tile=(128, (full_query_rows or 8)*heads, dim),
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
        if cache:
            query_loads, key_loads, radix_requests, radix_peak, selections, sorts, range_bytes = stats[10:]
            requests = 2*(query_loads*heads*(dim+1) + key_loads*dim)
            scan.update(l2_bytes=batch*(requests+(1+score_bytes)*visible), scalar_issue=True)
            select["l2_bytes"] = select["bytes"] + batch*radix_requests
            select["loop_grids"] = tuple((grid, batch*n) for grid, n in selections)
            order["loop_grids"] = tuple((grid, batch*n) for grid, n in sorts)
            # Copy keys, broadcast arange to the indices, in-place KV sort,
            # gather, abs / ne / eq / mul for isfinite, and where. These are
            # requests to the cache, not necessarily additional HBM traffic.
            order["l2_bytes"] = batch*range_bytes + winners*(16+16+32 + 8+2*score_bytes +
                                                           5*score_bytes+5 + 17)
            work = max(work, radix_peak)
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


def sparse_mqa(forward, price, adjoint, issued, tile_rows, access, mask_format="native"):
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
        gather = bank if access == "resident" else 2*dim*visible*groups
        # Fused slot construction writes int32 addresses which the gather reads.
        main["bytes"] += gather-bank + (4 if backward else 8)*slots
        main.update(query_tiles=tiles, issued_slots=slots, valid_slots=visible,
                    gather_bytes=gather, vector_flops=(7 if backward else 5)*issued, sfu_ops=issued)
        if mask_format == "int32_bitset":
            main["word_mask"] = True
            if not backward:
                steps = slots//64 * heads
                # The streaming softmax rescales every accumulated output
                # vector per 64-key block. Include sink, normalization and LSE.
                main["vector_flops"] += steps*(dim+4) + rows*heads*(dim+5)
                main["sfu_ops"] += steps + 3*rows*heads
        if backward:
            scatter = 4*bank if access == "resident" else 8*dim*visible*groups
            main.update(scatter_bytes=scatter)
            main["bytes"] += scatter
            _dkv_steps(record, rows, heads, dim, bank, tile_rows)
        if mask_format == "int32_bitset":
            _prepare_slots(record, main, slots, rows, tile_rows, backward)
        audit.update(gather_bytes=gather, issued_slots=slots, valid_slots=visible,
                     bytes=sum(op["bytes"] for op in record["ops"]),
                     workspace_bytes=record["workspace_bytes"])


def _prepare_slots(record, main, slots, rows, tile_rows, backward):
    """Account for the standalone index clamp and validity mask kernels."""
    if backward:
        # Simultaneous int32 clamp and packed 32-bit validity words.
        written = 4*slots + 4*(slots//32)
        traffic = 4*slots + written
        main["bytes"] += 4*(slots//32)
    else:
        # Two comparisons, boolean AND, int32 conversion and int32 clamp.
        # Read the dense validity mask once in the main kernel.
        written = 8*slots
        traffic = (5+5+3+5+8)*slots
        main["bytes"] += 4*slots
    op = dict(name=main["name"]+".prepare_indices", dtype="fp32", flops=0,
              bytes=traffic, shape=(slots,))
    record["ops"].insert(0, op)
    record["compute_index"] += 1
    record["write_index"] += 1
    for name in ("input_reads", "weight_reads"):
        for indices in record[name].values():
            indices[:] = [i+1 for i in indices]
    spans = [(kind, n, a+1, b+1) for kind, n, a, b in record["spans"]]
    spans.append(("workspace", written*min(tile_rows, rows)//rows, 0, record["compute_index"]))
    record.update(spans=spans, workspace_bytes=workspace_peak(spans))


def _word_prefix(n, ratio, limit, word=32):
    """Sum ceil(min(floor(i/ratio),limit)/word) over 1..n, without enumerating queries."""
    # Word j becomes live at i = ratio*(j*word+1).
    words = ceildiv(min(n//ratio, limit), word)
    return words*(n+1-ratio) - ratio*word*words*(words-1)//2


@lru_cache(maxsize=4096)
def _live_slots(documents, shard, lane, window, ratio, topk, alignment):
    """A word-predicated backward kernel executes complete nonempty 32-key blocks.

    Raw and selected slots form two separately aligned, left-justified
    prefixes. The sorted compressed keys precede masked future keys.
    """
    lo, hi = shard*lane, shard*(lane+1)
    words = 0
    for left, right in _documents(documents, alignment):
        start, stop = max(lo, left)-left, min(hi, right)-left
        if start >= stop:
            continue
        words += _word_prefix(stop, 1, window)-_word_prefix(start, 1, window)
        if ratio:
            words += _word_prefix(stop, ratio, topk)-_word_prefix(start, ratio, topk)
    return words*32


@lru_cache(maxsize=4096)
def _window_counts(documents, shard, lane, tile, wave, window, ratio, topk, alignment=1):
    """Count requests and the union of adjacent sliding bands per wave.

    Only nearby queries in the same launch can share the raw KV band.
    Unknown compressed indices get no reuse credit. Never join documents,
    CP partitions, launches or waves, even when their endpoints touch.
    """
    from ..model.workload import _prefix

    lo, hi = lane*shard, (lane+1)*shard
    raw = union = compressed = 0
    for left, right in _documents(documents, alignment):
        a, b = max(left, lo), min(right, hi)
        if a >= b:
            continue
        raw += _prefix(b-left, 1, window) - _prefix(a-left, 1, window)
        if ratio:
            compressed += _prefix(b-left, ratio, topk) - _prefix(a-left, ratio, topk)
        if not window:
            continue
        while a < b:
            offset = (a-lo) % tile
            end = min(b, a+tile-offset, a+wave-offset % wave)
            union += end-a + min(a-left, window-1)
            a = end
    return raw, union, compressed


def sparse_window(forward, price, adjoint, meta, structure, ratio, tile, batch, cache):
    """Capacity-limited sliding-band reuse. Keep every CTA request at L2."""
    sms, capacity = cache
    cp, rows = meta["cp"], meta["tokens"]
    dim, heads = forward.attrs["d"], forward.attrs["heads"]
    packs = meta.get("index_documents_by_dp", (meta["documents"],)*(meta["replicas"]//cp))
    for record in (price, price.get("recompute"), adjoint):
        if not record:
            continue
        main = record["ops"][record["compute_index"]]
        # One shared K/V vector, plus read-modify-write of the FP32
        # gradient for backward. Count address traffic in the fixed part.
        unit = dim*(10 if record is adjoint else 2)*ceildiv(heads, 64)
        base = main["bytes"]-main["gather_bytes"]-main.get("scatter_bytes", 0)
        check(base >= 0, "inconsistent sparse traffic")
        footprint = ceildiv(base + main["issued_slots"]*unit, rows)
        wave = min(sms, max(1, capacity//max(1, footprint)))
        bitset = main.get("word_mask")
        predicate = bitset and record is adjoint
        alignment = meta.get("index_document_alignment", 1)
        if predicate:
            check(main["flops"] == 10*dim*heads*main["issued_slots"], "expected five complete MQA products")
            main["sfu_ops"] -= main["issued_slots"]*heads
            main["sfu_flops_per_op"] = 10*dim
        work, requests = [], []
        for pack in packs:
            for lane in range(cp):
                raw, union, selected = _window_counts(tuple(pack), rows//batch, lane, tile, wave,
                                                       structure["window"], ratio, structure["topk"],
                                                       alignment)
                volume = base + batch*unit*(union+selected)
                flops, vector, slots = main["flops"], main["vector_flops"], main["issued_slots"]
                if predicate:
                    slots = batch*_live_slots(tuple(pack), rows//batch, lane, structure["window"], ratio,
                                              structure["topk"], alignment)
                    skipped = (main["issued_slots"]-slots)*heads
                    check(skipped >= 0, "validity mask exceeded sparse slot capacity")
                    flops -= 10*dim*skipped
                    vector -= 7*skipped
                work.append((flops, volume, vector))
                # The clamped path loads the sentinel KV row for masked
                # lanes too. Predicated scatter only writes valid lanes.
                extra = slots-batch*(raw+selected) if bitset else 0
                requests.append(base + batch*unit*(raw+selected) + 2*dim*ceildiv(heads,64)*extra
                                + main.get("sink_atomic_bytes", 0))
        main.update(member_work=tuple(work), member_l2=tuple(requests), scalar_issue=True,
                    flops=work[0][0], bytes=work[0][1], vector_flops=work[0][2], l2_bytes=requests[0])
        record["member_prices"] = True
        record["audit"].update(cache_wave=wave, member_hbm=tuple(row[1] for row in work),
                               flops=sum(op["flops"] for op in record["ops"]),
                               member_l2=tuple(requests), bytes=sum(op["bytes"] for op in record["ops"]))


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
    if "sink" in main["gradient_shapes"]:
        # Reuse Delta and LSE in -Delta*exp(sink-LSE). Only the scalar
        # expression remains in addition to the existing final reduction.
        main["vector_flops"] += 3*elements
        main["sfu_ops"] += elements
    check(main["bytes"] >= 0 and main["flops"] >= 0, "inconsistent sparse adjoint")
    atomic_sink = main.get("word_mask") and "sink" in main["gradient_shapes"]
    if atomic_sink:
        # A per-head atomic uses the just-computed exponential. It needs
        # one initialized FP32 vector per tile, no standalone row reduction.
        main["vector_flops"] += elements
        main["bytes"] += 4*tiles*heads
        main["sink_atomic_bytes"] = 8*elements
    ops = [step("clear_dkv", tiles*scratch + (4*tiles*heads if atomic_sink else 0)),
           step("delta", 4*output+scalar, 2*output), main,
           step("convert_dkv", tiles*(scratch+bank), tiles*bank//2)]
    if not atomic_sink:
        ops.append(step("sink_reduce", 2*scalar+4*tiles*heads, elements))
    spans = [("workspace", scratch, 0, 3),
             ("workspace", 4*min(rows, tile_rows)*heads, 1, 2 if atomic_sink else 4)]
    if tiles > 1:
        # Each additional BF16 partial reads both inputs and writes a sum.
        sink_size = 4*heads if "sink" in main["gradient_shapes"] else 0
        ops.append(step("sum_dkv", 3*(bank+sink_size)*(tiles-1), (bank//2+sink_size//4)*(tiles-1)))
        spans.append(("workspace", bank, 3, len(ops)-1))
    for indices in record["input_reads"].values():
        indices[:] = [2 for _ in indices]
    for indices in record["weight_reads"].values():
        indices[:] = [2 for _ in indices]
    record.update(ops=ops, compute_index=2, write_index=len(ops)-1,
                  spans=spans, workspace_bytes=workspace_peak(spans))
