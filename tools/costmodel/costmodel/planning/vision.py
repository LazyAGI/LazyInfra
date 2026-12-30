"""Frozen image batches. The logical tower is shared by all CP owners."""

from collections import defaultdict
from math import prod

from ..common.contracts import check


def image_batches(packs, cp, scale, limits):
    """Assign whole images by pair count, then batch equal-length images in input order."""
    owners = []
    totals = []
    for grids in packs:
        lanes = [[] for _ in range(cp)]
        loads = [0] * cp
        for i in sorted(range(len(grids)), key=lambda j: -prod(grids[j])):
            rank = min(range(cp), key=loads.__getitem__)
            loads[rank] += prod(grids[i]) ** 2
            lanes[rank].append(i)
        merged = 0
        for indices in lanes:
            buckets = defaultdict(list)
            for index in sorted(indices):
                h, w = grids[index]
                rows = ((h + scale - 1) // scale) * ((w + scale - 1) // scale)
                buckets[h * w].append(rows)
                merged += rows
            groups = []
            for size, rows in buckets.items():
                width = 1
                if size >= limits.get("min_patches", 1):
                    width = min(limits.get("images", 1), max(1, limits.get("patches", size) // size))
                for i in range(0, len(rows), width):
                    groups.append((size, tuple(rows[i : i + width])))
            owners.append(tuple(groups))
        totals.extend([merged] * cp)
    return dict(owners=tuple(owners), totals=tuple(totals))


def extents(batches):
    """Bound the shared IR. Only the individual owners' work reaches the device."""
    sizes = []
    for lane in batches["owners"]:
        sizes.append(
            (
                sum(n * len(rows) for n, rows in lane),
                sum(n * n * len(rows) for n, rows in lane),
                sum(sum(rows) for _, rows in lane),
            )
        )
    patches, pairs, merged = zip(*sizes)
    return dict(
        patches=max(patches),
        vision_pairs=max(pairs),
        merged=max(merged),
        vision_total_rows=max(batches["totals"]),
        vision_batches=batches,
    )


def bind_images(builder, positions, meta):
    """Preserve the distinct FLOP denominators for patch, attention and merged rows."""
    batches = meta["vision_batches"]
    visual = [node for node in builder.calls if positions.get(node.id, {}).get("visual")]
    start = next(i for i, node in enumerate(visual) if node.op == "Segment")
    check(visual[-1].op == "SegmentWithMarkers", "missing image placement")
    batches.update(
        tower=tuple(n.id for n in visual[:start]),
        align=tuple(n.id for n in visual[start:-1]),
        markers=visual[-1].id,
    )
    pairs = sum(n * n * len(rows) for lane in batches["owners"] for n, rows in lane)
    patches = sum(n * len(rows) for lane in batches["owners"] for n, rows in lane)
    rows = sum(sum(rows) for lane in batches["owners"] for _, rows in lane)
    delta = 0
    for i, node in enumerate(visual):
        if node.op == "PackedAttention":
            count, bound = pairs, meta["vision_pairs"]
        elif i <= start:
            count, bound = patches, meta["patches"]
        else:
            count, bound = rows, meta["merged"]
        work = node.work.flops
        check(work % bound == 0, "unsupported nonlinear visual work")
        delta += work // bound * count - work * meta["replicas"]
    meta["group_flops"] = delta


def launch_order(keys, batches):
    """Yield a tower per equal-patch batch and an aligner per individual image."""
    if not batches:
        for key in keys:
            yield key, None
        return
    tower, align = batches["tower"], batches["align"]
    start = keys.index(tower[0])
    stop = keys.index(batches["markers"])
    check(tuple(keys[start:stop]) == tower + align, "non-contiguous frozen vision scope")
    for key in keys[:start]:
        yield key, None
    owners = batches["owners"]
    for i in range(max(map(len, owners))):
        items = [lane[i] if i < len(lane) else (0, ()) for lane in owners]
        sizes = tuple((n * len(rows), n * n * len(rows), 0) for n, rows in items)
        for key in tower:
            yield key, sizes
        for j in range(max(len(rows) for _, rows in items)):
            sizes = tuple((n, n * n, rows[j]) if j < len(rows) else (0, 0, 0) for n, rows in items)
            for key in align:
                yield key, sizes
    sizes = tuple((0, 0, sum(sum(rows) for _, rows in lane)) for lane in owners)
    yield batches["markers"], sizes
    for key in keys[stop + 1 :]:
        yield key, None


def _work(node, op, primary, fixed, output, bound, meta, sizes):
    """Rows scale activation traffic. A projection reads its parameters once per nonempty launch."""
    patches, pairs, merged = sizes
    if node.op == "SegmentWithMarkers":
        return merged, fixed + output + (op["bytes"] - fixed - output) // bound * merged, 0
    if not patches:
        return 0, 0, 0
    if node.op == "Segment":
        volume = (op["bytes"] - output) // meta["patches"] * patches + output // bound * merged
        return patches, volume, 0
    rows = merged or patches
    volume = fixed + (op["bytes"] - fixed) // bound * rows
    if node.op == "PackedAttention" and primary:
        heads, width = node.domain["heads"], node.domain["d"]
        return 4 * width * heads * pairs, volume, (5 * pairs + rows * width) * heads
    return op["flops"] // bound * rows, volume, 0


def image_price(price, node, meta, sizes):
    """Reuse one declaration for all equal geometries, including inactive owners."""
    if price.get("alias"):
        return price
    batches = meta["vision_batches"]
    check(
        not price.get("weights") and not price.get("spans") and not price.get("slots"),
        "frozen image batches require native inputs and one enclosing weight gather",
    )
    inputs = price["audit"]["inputs"]
    fixed = sum(
        inputs[str(port)]["source_bytes"]
        for port, ref in node.inputs.items()
        if hasattr(ref, "spec") and ref.spec.parameter
    )
    bound = meta["patches"] if node.id in batches["tower"] else meta["merged"]
    output = price["material_bytes"]
    ops = []
    for i, op in enumerate(price["ops"]):
        main = i == price["compute_index"]
        check(
            main or node.op == "PackedAttention" and op["name"].endswith(".rotate"),
            "batched vision requires native BF16 storage",
        )
        weights = fixed if main else 0
        table = {s: _work(node, op, main, weights, output, bound, meta, s) for s in set(sizes)}
        work = tuple(table[s] for s in sizes)
        ops.append(dict(op, member_work=work))
    result = dict(price, ops=ops, member_prices=True)
    if node.op == "SegmentWithMarkers":
        # Each owner has already copied its projections into the common
        # buffer. The marker scatter reads the reduced features in place.
        result["input_reads"] = {}
        return result
    actual = tuple((merged if node.id in batches["align"] else patches) for patches, _, merged in sizes)
    result["member_material"] = tuple(output // bound * n for n in actual)
    if price.get("auxiliary"):
        # Frozen statistics have no backward users. Their lifetime ends
        # on completion of the producer, separately from the output tensor.
        size = sum(price["auxiliary"].values())
        index = price["compute_index"]
        ops[index]["member_workspace"] = tuple(size // bound * n for n in actual)
        result.update(auxiliary={}, spans=(("workspace", size, index, index),))
    if node.id == batches["align"][-1]:
        traffic = tuple((0, 2 * size, 0) for size in result["member_material"])
        ops.append(dict(name="vision.store", dtype="bf16", flops=0, bytes=2 * output, member_work=traffic))
    return result
