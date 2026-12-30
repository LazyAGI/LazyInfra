"""Tensor and wire byte counts, including group metadata, padding and alignment."""
from .contracts import Incompatible, count, elements, require


def align(n, unit=1):
    require(type(unit) is int and unit > 0 and type(n) is int and n >= 0, "alignment", unit, n)
    return (n + unit - 1) // unit * unit


def contiguous_strides(shape):
    strides = [1] * len(shape)
    for i in range(len(shape) - 1, 0, -1):
        strides[i - 1] = (shape[i] or 1) * strides[i]
    return tuple(strides)


def encoded(elements, bits, fmt=None, columns=None):
    """Each encoding row starts a new group. Pad the row only for fixed groups."""
    fmt = fmt or {}
    count(elements)
    bits = fmt.get("bits", bits)
    width = columns if columns is not None else elements
    if not elements and type(width) is int and not width:
        width = 1
    group = fmt.get("group", width)
    pad = fmt.get("pad", False)
    require(type(pad) is bool and all(type(v) is int and v > 0 for v in (bits, group, width)),
            "encoding", (bits, group, width), pad)
    meta = sum(count(fmt.get(k, 0), k) for k in ("scale", "zero", "index")) if fmt else 0

    def row(n):
        if not n:
            return 0
        groups = (n + group - 1) // group
        if pad:
            n = groups * group
        payload = (n * bits + 7) // 8
        return align(payload + groups * meta, fmt.get("row_alignment", 1))

    rows, tail = divmod(elements, width)
    return align(rows * row(width) + row(tail), fmt.get("alignment", 1))


BITS = {"bool": 8, "effect": 0, "FP8": 8, "FP16": 16, "BF16": 16,
        "FP32": 32, "FP64": 64, "int32": 32, "int64": 64, "uint32": 32,
        "uint64": 64, "int8": 8, "uint8": 8}


def byte_size(shape, dtype, fmt=None):
    if dtype == "effect":
        return 0
    if dtype not in BITS and not (fmt and fmt.get("bits")):
        raise Incompatible("format", dtype, pending=True)
    return encoded(elements(shape), BITS.get(dtype), fmt, shape[-1] if shape else None)
