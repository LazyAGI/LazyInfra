"""Physical launch order of streamed FP32 projections over BF16 activations."""

from collections import defaultdict

from ..common.contracts import check
from .matrix import tiled_gemm


def geometry(phase, rows, width, columns):
    if phase == "dw":
        return columns, width, rows
    if phase == "dx":
        return rows, width, columns
    return rows, columns, width


def _matrix(price, rows, width, columns):
    audit = price["audit"]
    phase = audit["phase"]
    m, n, k = geometry(phase, rows, width, columns)
    op = price["ops"][price["compute_index"]]
    # The direct adjoint is FP32 up to the correction kernel. An addmm
    # both reads and writes the same full accumulator on every iteration.
    size = 4 * (m * k + k * n + m * n * (1 + int(phase == "dw")))
    result = dict(
        op,
        shape=(m, n),
        output="fp32",
        output_encoding={"format": "fp32", "alignment": 1},
        flops=2 * m * n * k,
        bytes=size,
        chunks=1,
        chunk_rows=rows,
    )
    if tile := audit.get("kernel_tile"):
        work = tiled_gemm((m, n, k), tuple(tile), 4, accumulate=phase == "dw")
        result.update(flops=work.issued, l2_bytes=work.request_bytes)
        if grid := op.get("gemm_grid"):
            result["gemm_grid"] = ((1, work.blocks, grid[0][2], work.issued),)
    return result


def _readers(dest, source, positions):
    for name in ("input_reads", "weight_reads"):
        for value, indices in source[name].items():
            for index in indices:
                dest[name][value].extend(positions[index])


def stream_tiles(price, gradient=None):
    """Expand a projection or a joint dX/dW, retaining one scratch tile.

    The forward producer writes a cast tile and its inverse RMS. In the
    adjoint the correction reads the FP32 direct gradient and replaces it
    with the converted activation. The next addmm consumes that same tile
    before another dX can overwrite it. Logical outputs remain distinct.
    """
    audit = price["audit"]
    backward = gradient is not None
    if backward:
        rows, width = price["output"]["shape"]
        columns = gradient["output"]["shape"][-1]
        check(
            audit["phase"] == "dx"
            and gradient["audit"]["phase"] == "dw"
            and gradient["output"]["shape"] == (width, columns)
            and gradient["audit"]["chunk_rows"] == audit["chunk_rows"],
            "inconsistent projection adjoints",
        )
        matrix, correction = price["ops"]
        cast, update = gradient["ops"]
        check(
            not gradient["slots"] and update["output"] == "fp32" and matrix["output"] == "bf16",
            "projection reuse requires native BF16 dX and FP32 dW",
        )
    else:
        cast, matrix = price["ops"]
        rows, width = cast["shape"]
        columns = price["output"]["shape"][-1]
        check(matrix["output"] == "fp32", "projection requires FP32 coefficients")
    check(
        not price["slots"] and cast["conversion"] == "Cast" and cast["src_dtype"] == "bf16",
        "a streamed tile cannot be a cached conversion",
    )
    tile = audit["chunk_rows"]
    ops = []
    spans = []
    if backward:
        ops.append(
            {
                "name": update["name"] + ".zero",
                "shape": (columns, width),
                "dtype": "fp32",
                "flops": 0,
                "bytes": 4 * columns * width,
            }
        )
    templates = {}
    for offset in range(0, rows, tile):
        count = min(tile, rows - offset)
        if count not in templates:
            gemm = _matrix(price, count, width, columns)
            elements = count * width
            if backward:
                finish = dict(
                    correction,
                    shape=(count, width),
                    flops=3 * elements,
                    bytes=12 * elements + 4 * count,
                    output="bf16",
                    instructions={"cast": elements},
                )
                templates[count] = (gemm, finish, _matrix(gradient, count, width, columns))
            else:
                prepare = dict(
                    cast,
                    shape=(count, width),
                    flops=3 * elements + count,
                    bytes=6 * elements + 4 * count,
                    temporary_bytes=4 * elements,
                    parallel_ctas=count,
                    instructions={"cast": elements},
                )
                templates[count] = (prepare, gemm)
        start = len(ops)
        ops.extend(templates[count])
        spans.append(("workspace", 4 * count * width, start, len(ops) - 1))

    # All consumers of each logical port must hold its storage until their
    # final tile. The output buffers are allocated before the first launch.
    readers = {"input_reads": defaultdict(list), "weight_reads": defaultdict(list)}
    if backward:
        direct = range(1, len(ops), 3)
        correction = range(2, len(ops), 3)
        update = range(3, len(ops), 3)
        _readers(readers, price, (direct, correction))
        _readers(readers, gradient, (correction, update))
        price["reads"] = {"dy": 1, "w": 1, "x": 2}
    else:
        _readers(readers, price, (range(0, len(ops), 2), range(1, len(ops), 2)))
    price.update(readers, ops=ops, spans=spans, compute_index=1, write_index=0)
