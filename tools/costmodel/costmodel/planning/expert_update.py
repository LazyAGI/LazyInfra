"""Place complete expert matrices on gradient owners for a BF16 Newton–Schulz update."""
from collections import defaultdict
from functools import lru_cache
from itertools import batched

from ..common.contracts import check, freeze


def _step(name, ops, batch, rows, columns, iterations):
    """The norm is computed once. Ping-pong BF16 buffers span every iteration."""
    elements = batch*rows*columns
    square = batch*rows*rows
    gram = (batch, rows, rows)
    matrix = (batch, rows, columns)

    def operation(label, shape, kind, work, traffic):
        return dict(name=name+"."+label, shape=shape, dtype=kind, flops=work, bytes=traffic)

    ops.append(operation("normalize", matrix, "fp32", elements, 6*elements+4*batch))
    for _ in range(iterations):
        ops.extend((
            operation("gram", gram, "bf16", 2*square*columns, 2*(2*elements+square)),
            operation("gram_square", gram, "bf16", 2*square*rows, 6*square),
            operation("polynomial", gram, "fp32", 3*square, 6*square),
            operation("left", matrix, "bf16", 2*square*columns, 2*(2*elements+square)),
            operation("combine", matrix, "fp32", 3*elements, 6*elements)))
    ops.append(operation("restore", matrix, "fp32", elements, 6*elements))
    return 2*(3*square+4*elements)


@lru_cache(maxsize=64)
def _compensated_block(role, rows, columns, iterations, symmetric):
    """One owner-local FP32 matrix using high + residual BF16 products.

    Only the first Gram product admits transposed cross-term reuse.
    The polynomial is stored in split form. All three product outputs
    and the merged iterate are FP32. Reuse the immutable launch list
    across matrices, with independent lifetimes at each occurrence.
    """
    matrix, square = rows*columns, rows*rows
    ops, spans = [], []

    def emit(label, work, volume, *, shape):
        ops.append(dict(name=role+".muon."+label, shape=shape, dtype="fp32", scalar_issue=True,
                        flops=work, bytes=volume))
        return len(ops)-1

    def product(label, inner, width, index):
        output = rows*width
        copies = 2 if symmetric and label=="gram" else 3
        start = len(ops)
        for term in range(copies):
            ops.append(dict(name=role+".muon."+label, shape=(rows, width), dtype="bf16", gemm="bf16",
                            flops=2*output*inner, bytes=2*inner*(rows+width)+4*output,
                            term=term, accumulate="fp32", output="fp32"))
        # Merge reads three terms even when the last one is a transpose.
        # The polynomial also loads the old Gram, and the final product
        # loads X. Only the final iteration can omit splitting the new X.
        split = label!="left" or index+1<iterations
        elements = 3 + (label!="gram") + (label!="polynomial") + split
        scalar = 2 + {"gram":0, "polynomial":3, "left":2}[label] + split
        end = emit(label+".merge", scalar*output, 4*elements*output, shape=(rows,width))
        for i in range(start, end):
            spans.append((4*output, i, end))
        return end

    emit("norm", 2*matrix, 4*(matrix+1), shape=())
    x = emit("normalize", matrix+1, 8*matrix+4, shape=(rows,columns))
    pair = emit("split", matrix, 8*matrix, shape=(rows,columns))
    for iteration in range(iterations):
        gram = product("gram", columns, rows, iteration)
        poly = product("polynomial", rows, rows, iteration)
        updated = product("left", rows, columns, iteration)
        spans.extend(((4*matrix, x, updated), (4*matrix, pair, updated-1),
                      (8*square, gram, poly), (4*square, poly, updated-1)))
        x = pair = updated
    last = emit("scale", matrix, 8*matrix, shape=(rows,columns))
    spans.append((4*matrix, x, last))
    return freeze(ops), tuple(spans)


def _packet(banks, owners, stride, iterations, grad_width, recipe):
    # One bank can contain several independent projections (e.g. gate and up).
    first = banks[0]
    matrices, rows, columns = first[0][2]
    owned, tail = divmod(matrices*len(banks), owners)
    check(not tail, "expert packets need complete matrices per owner")
    count = len(first)*owned
    elements = count*rows*columns
    ops = []
    spans = []

    def compute(name, work, traffic):
        ops.append(dict(name="expert.muon."+name, shape=(elements,), dtype="fp32", flops=work, bytes=traffic))

    def exchange(name, width):
        if owners > 1:
            ops.append(dict(name="expert.muon."+name, collective="all_to_all", domain="edp",
                            group_size=owners, stride=stride, bytes=width*elements))

    # Nesterov update formed from BF16 momentum in FP32. Transfer unscaled
    # FP32 elements to owners and transpose the received fragments.
    compute("momentum", 6*elements, (8+grad_width)*elements)
    if len(banks) > 1:
        compute("pack", 0, 8*elements)
    exchange("assemble", 4)
    unpack = len(ops)
    compute("unpack", 0, 8*elements)
    spans.append(("optimizer_workspace", (8 if len(banks) > 1 else 4)*elements, 1, len(ops)-1))
    audit = dict(name="expert.muon", phase="optimizer", banks=len(banks), projections=len(first),
                 matrices=count, iterations=iterations, elements=elements, owner_count=owners, compute=recipe)
    if recipe != "bf16":
        for _ in range(owned):
            for _, role, _ in first:
                work, buffers = _compensated_block(role, rows, columns, iterations, recipe=="bf16x3_symmetric")
                offset = len(ops)
                ops.extend(work)
                spans.extend(("optimizer_workspace", size, offset+a, offset+b) for size,a,b in buffers)
        start = len(ops)
        compute("permute", 0, 8*elements)
        exchange("scatter", 4)
        compute("apply", 3*elements, 14*elements)
        spans.extend((("optimizer_workspace", 4*elements, 0, unpack),
                      ("optimizer_workspace", 4*elements, unpack, start),
                      ("optimizer_workspace", 4*elements, start, len(ops)-2),
                      ("optimizer_workspace", 4*elements, len(ops)-2, len(ops)-1)))
        return dict(ops=ops, spans=spans, matrices=[], audit=audit)

    compute("stack", 0, 8*elements)
    compute("norm", 2*elements, 4*(elements+count))
    # Preserve the two-layer launch batching where layers independently
    # divide over owners. Otherwise a packet is the allocation unit.
    launch_width = 2 if matrices % owners == 0 else len(banks)
    for pair in batched(banks, launch_width):
        for _, role, _ in first:
            begin = len(ops)
            size = _step(role+".muon", ops, matrices*len(pair)//owners, rows, columns, iterations)
            spans.append(("optimizer_workspace", size, begin, len(ops)-1))
    # The unscaled last iterate is exactly representable in BF16. Convert
    # back to FP32 and apply the update scale only after the inverse exchange.
    start = len(ops)
    compute("encode", elements, 6*elements)
    compute("permute", 0, 4*elements)
    if len(banks) > 1:
        compute("pack_return", 0, 4*elements)
    exchange("scatter", 2)
    if len(banks) > 1:
        compute("split_return", 0, 4*elements)
    compute("decode", 2*elements, 14*elements)
    compute("apply", 3*elements, 14*elements)
    spans.extend((("optimizer_workspace", 4*elements, 0, len(ops)-1),
                  ("optimizer_workspace", 4*elements, unpack, len(ops)-1),
                  ("optimizer_workspace", 4*elements, start, len(ops)-2)))
    return dict(ops=ops, spans=spans, matrices=[], audit=audit)


def _window(packets):
    """Preserve the launches and lifetimes of every packet in a bounded window."""
    ops, spans, segments = [], [], []
    audit = dict(packets[0]["audit"], packets=len(packets))
    for field in ("elements", "banks", "matrices"):
        audit[field] = sum(packet["audit"][field] for packet in packets)
    for packet in packets:
        start = len(ops)
        ops.extend(packet["ops"])
        gather, scatter = (i for i in range(start, len(ops)) if "collective" in ops[i])
        segments.append((start, gather, scatter, len(ops)))
        spans.extend((kind, size, start+a, start+b) for kind, size, a,b in packet["spans"])
    return dict(ops=ops, spans=spans, packet_window=segments, audit=audit, matrices=[])


def pipeline_update(price, parents, emit, allocate):
    """Issue one asynchronous all-to-all ahead of the current orthogonalization.

    The math stream prepares the next input before waiting for the current
    receive. Both directions share one ordered communicator. Retain every
    reply through the join, then consume the updates in packet order.
    """
    segments = price["packet_window"]
    ops = price["ops"]
    leaves = {}

    def submit(start, end, after, *, wire=False):
        ticket = emit(after, ops[start:end], gradient_stream=wire)
        for i in range(start, end):
            leaves[i] = ticket, i-start
        return ticket

    math = set(parents)
    wire = set()
    ready = {}

    def prefetch(segment):
        nonlocal math, wire
        start, gather, _, _ = segment
        pack = submit(start, gather, math)
        math = {pack}
        ready[gather] = submit(gather, gather+1, wire | math, wire=True)
        wire = {ready[gather]}

    prefetch(segments[0])
    for index, (_, gather, scatter, _) in enumerate(segments):
        if index+1 < len(segments):
            prefetch(segments[index+1])
        body = submit(gather+1, scatter, math | {ready[gather]})
        math = {body}
        wire = {submit(scatter, scatter+1, wire | math, wire=True)}
    math.update(wire)
    for _, _, scatter, stop in segments:
        result = submit(scatter+1, stop, math)
        math = {result}
    for kind, size, first, last in price["spans"]:
        allocate(leaves[first], kind, size, (leaves[last],))
    return result


def expert_packets(prices, layers, width, owners, stride, iterations, grad_width, *, previous=None,
                   compute="bf16", pipeline=0):
    """Group compatible banks within one pipeline stage, keeping every gradient edge."""
    groups = defaultdict(list)
    for (stage, layer, layout), bank in sorted(layers.items()):
        signature = tuple((role, shape) for key, role, shape in bank)
        check(len({shape for role, shape in signature}) == 1, "incompatible grouped expert matrices")
        groups[stage, layout, signature].append(bank)
    packets = []
    for (stage, _, _), banks in groups.items():
        for groups_in_window in batched(batched(banks, width), pipeline or 1):
            keys = sorted((key for group in groups_in_window for bank in group for key, _, _ in bank),
                          key=lambda k: k.index)
            anchor = keys[0]
            items = [_packet(group, owners, stride, iterations, grad_width, compute)
                     for group in groups_in_window]
            prices[anchor] = _window(items) if len(items) > 1 else items[0]
            for key in keys[1:]:
                prices[key] = dict(ops=[], fused_into=anchor)
            packets.append((stage, anchor))
    previous = dict(previous or {})
    for stage, key in sorted(packets, key=lambda item: item[1].index):
        if stage in previous:
            prices[key]["packet_after"] = previous[stage]
        previous[stage] = key
