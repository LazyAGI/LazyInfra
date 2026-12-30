"""Physical launch geometry for a local, tiled matrix product."""

from dataclasses import dataclass
from functools import lru_cache
from math import isqrt, prod

from ..common.contracts import check


@dataclass(frozen=True, slots=True)
class MatrixWork:
    blocks: int
    issued: int
    compulsory_bytes: int
    request_bytes: int
    working_set: int


def _ceil(n, d):
    return (n + d - 1) // d


def staged_simt_issue(tile, threads):
    """Optimistic FFMA issue share for a staged FP32 outer product.

    Each thread forms a rectangular fragment of the output. To produce
    p scalar products per reduction index it needs at least ceil(2√p)
    scalars from shared memory. Count one instruction per 128-bit load
    and per 128-bit global-to-shared copy. Ignore address arithmetic,
    predicates and barriers. Both inputs must pass through shared memory.
    """
    tm, tn, tk = tile
    elements, remainder = divmod(tm * tn, threads)
    check(not remainder and elements > 0 and tk > 0, "SIMT tile must partition into whole thread fragments")
    fma = elements * tk
    fragment = isqrt(4 * elements - 1) + 1
    shared = _ceil(fragment * tk, 4)
    staging = _ceil((tm + tn) * tk, 4 * threads)
    return fma, fma + shared + staging


@lru_cache(maxsize=4096)
def tiled_gemm(
    shape,
    tile,
    item,
    *,
    accumulate=False,
    multicast=(1, 1),
    split_k=1,
    serial_split=False,
    partial_bytes=4,
    panel_rows=None,
    capacity=0,
):
    """Compute C = A B or C += A B with masked loads and full MMA tiles.

    Shape and tile are in logical M, N, K order after transposition. Each
    K tile is assigned to exactly one split. Multicast shares a single
    operand request inside an aligned M x N cluster. The CTA requests
    exclude L1 hits and sector padding. Out-of-place split-K reductions
    write and re-read every partial, then write C once. With serial
    split-K each successor reads its predecessor's update to C in place.
    Locks and initial copies of C belong to the caller.

    For ordered, non-overlapping panels of output tile rows, at most
    'capacity' bytes of B can survive a panel boundary. A boundary with
    overlapping panels must be omitted. This counts compulsory transfers
    only. It assumes every reusable A row survives its inner loop.
    """
    m, n, k = shape
    tm, tn, tk = tile
    cm, cn = multicast
    check(
        all(type(i) is int and i > 0 for i in (*shape, *tile, *multicast, item, split_k, partial_bytes)),
        "invalid matrix launch geometry",
    )
    check(type(capacity) is int and capacity >= 0, "invalid cache capacity")
    x, y, z = _ceil(m, tm), _ceil(n, tn), _ceil(k, tk)
    check(split_k <= z, "more splits than K tiles")
    panels = 1
    if panel_rows is not None:
        check(
            type(panel_rows) is int and panel_rows > 0 and panel_rows % cm == 0,
            "panel rows must contain whole clusters",
        )
        panels = _ceil(x, panel_rows)

    lhs, rhs = item * m * k, item * k * n
    output = item * m * n * (1 + int(accumulate))
    partials = 2 * split_k * partial_bytes * m * n if split_k > 1 else 0
    workspace = partials // 2
    if serial_split:
        workspace = 0
        partials = 2 * (split_k - 1) * item * m * n
    transfer = lhs + rhs + output + (panels - 1) * max(0, rhs - capacity)
    requests = lhs * _ceil(y, cn) + rhs * _ceil(x, cm) + output + partials
    return MatrixWork(
        blocks=x * y * split_k,
        issued=2 * x * y * z * prod(tile),
        compulsory_bytes=transfer,
        request_bytes=requests,
        working_set=workspace,
    )
