"""Place complete expert matrices on gradient owners for a BF16 Newton–Schulz update."""
from collections import defaultdict
from itertools import batched

from ..common.contracts import check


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


def _packet(banks, owners, stride, iterations, grad_width):
    # One bank can contain several independent projections (e.g. gate and up).
    first = banks[0]
    matrices, rows, columns = first[0][2]
    check(matrices % owners == 0, "expert packets need complete matrices per owner")
    local = matrices//owners
    count = len(banks)*len(first)*local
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
    compute("stack", 0, 8*elements)
    compute("norm", 2*elements, 4*(elements+count))
    for pair in batched(banks, 2):
        for _, role, _ in first:
            begin = len(ops)
            size = _step(role+".muon", ops, local*len(pair), rows, columns, iterations)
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
    return dict(ops=ops, spans=spans, matrices=[],
                audit=dict(name="expert.muon", phase="optimizer", banks=len(banks), projections=len(first),
                           matrices=count, iterations=iterations, elements=elements, owner_count=owners))


def expert_packets(prices, layers, width, owners, stride, iterations, grad_width, *, previous=None):
    """Group compatible banks within one pipeline stage, keeping every gradient edge."""
    groups = defaultdict(list)
    for (stage, layer, layout), bank in sorted(layers.items()):
        signature = tuple((role, shape) for key, role, shape in bank)
        check(len({shape for role, shape in signature}) == 1, "incompatible grouped expert matrices")
        groups[stage, layout, signature].append(bank)
    packets = []
    for (stage, _, _), banks in groups.items():
        for group in batched(banks, width):
            keys = sorted((key for bank in group for key, _, _ in bank), key=lambda k: k.index)
            anchor = keys[0]
            prices[anchor] = _packet(group, owners, stride, iterations, grad_width)
            for key in keys[1:]:
                prices[key] = dict(ops=[], fused_into=anchor)
            packets.append((stage, anchor))
    previous = dict(previous or {})
    for stage, key in sorted(packets, key=lambda item: item[1].index):
        if stage in previous:
            prices[key]["packet_after"] = previous[stage]
        previous[stage] = key
