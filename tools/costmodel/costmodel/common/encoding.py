"""Tensor and wire byte counts, including group metadata, padding and alignment."""
from math import prod

from .contracts import Incompatible, require


def align(n, unit=1):
    require(unit > 0, "alignment", unit)
    return (n + unit - 1) // unit * unit


def contiguous_strides(shape):
    return tuple(prod(shape[i + 1:]) for i in range(len(shape)))


def encoded(elements, bits, fmt=None, columns=None):
    """Each encoding row starts a new group. Pad the row only for fixed groups."""
    fmt = fmt or {}
    bits = fmt.get("bits", bits)
    width = columns or elements or 1
    group = fmt.get("group", width)
    require(bits > 0 and group > 0 and width > 0, "encoding", (bits, group, width))

    def row(n):
        if not n:
            return 0
        groups = (n + group - 1) // group
        if fmt.get("pad"):
            n = groups * group
        payload = (n * bits + 7) // 8
        meta = sum(fmt.get(k, 0) for k in ("scale", "zero", "index"))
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
    return encoded(prod(shape), BITS.get(dtype), fmt, shape[-1] if shape else None)
