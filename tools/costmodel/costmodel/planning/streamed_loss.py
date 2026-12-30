"""Plan a bounded vocabulary loss that saves both adjoints during forward."""

from collections import defaultdict

from ..common.contracts import check
from ..model.precision import conversion_cost, workspace_peak
from .matrix import tiled_gemm
from .vocabulary import _log_softmax, attach_row_costs


def _product(main, direction, shape, kernels):
    """The GEMM implementation consumes FP32 operands directly.

    In emulation mode the nine products are issued inside the GEMM. The
    isolated backend ceiling includes its nonfinite correction pass. Count
    the extra input scan on the memory ports of that same service.
    """
    m, n, k = shape
    tile = tuple(kernels[direction])
    work = tiled_gemm(shape, tile, 4) if min(shape) else None
    products = main.get("products", 1)
    scan = (
        4 * (m + n) * k
        if work and products > 1 and kernels.get("scan_nonfinite")
        else 0
    )
    op = dict(
        main,
        shape=(m, n),
        direction=direction,
        tile=tile,
        flops=work.issued * products if work else 0,
        bytes=work.compulsory_bytes + scan if work else 0,
        l2_bytes=work.request_bytes + scan if work else 0,
        scan_bytes=scan,
        useful_flops=2 * m * n * k,
    )
    if direction == "forward":
        threads = kernels["forward_threads"]
        op["gemm_grid"] = ((1, work.blocks, threads, work.issued),) if work else ()
    else:
        op["name"] += "." + direction
    return op


def _program(rows, maximum, hidden, vocab, policy, matrices, owners):
    """One serial program with zero-work dependency slots for short members."""
    ops, spans = [], []
    limit = policy["head_chunk_rows"]
    kernels = policy["streamed_vocabulary"]
    cache = policy["ce_cache"]
    weights = 4 * hidden * vocab

    def emit(name, shape, volume, flops=0):
        ops.append(
            {
                "name": name,
                "shape": shape,
                "bytes": volume,
                "flops": flops,
                "dtype": "fp32",
            }
        )
        return len(ops) - 1

    def product(phase, shape):
        ops.append(_product(matrices[phase], phase, shape, kernels))
        return len(ops) - 1

    def store(size, start, last):
        spans.append(("workspace", size, start, last))

    # The dX buffer is initialized before any of its indexed writes.
    dx_size = 4 * rows * hidden
    emit("head.dx.zero", (rows, hidden), dx_size)
    indices = emit("head.indices", (rows,), 8 * rows)
    gathers, weight_reads = [], []
    first_update = None
    for start in range(0, maximum, limit):
        count = min(limit, max(0, rows - start))
        active = int(count > 0)
        values = 4 * count * hidden
        scores = 4 * count * vocab
        gather = emit("head.gather", (count, hidden), 2 * values + 8 * count)
        labels = emit("head.gather_labels", (count,), 24 * count)
        gathers.append(gather)
        forward = product("forward", (count, vocab, hidden))
        ops.append(
            dict(name="loss.cross_entropy", **_log_softmax(count, vocab, cache, True))
        )
        softmax = len(ops) - 1
        nll = emit("loss.nll", (count,), 16 * count, count)
        reduce = emit("loss.rows", (count,), 12 * count + 4 * active, max(0, count - 1))
        clear = emit("loss.clear", (count, vocab), scores)
        scatter = emit("loss.nll_grad", (count,), 16 * count, count)
        ops.append(dict(name="loss.grad", **_log_softmax(count, vocab, cache, False)))
        grad = len(ops) - 1
        dx = product("dx", (count, hidden, vocab))
        copy = emit("head.dx.scatter", (count, hidden), 2 * values + 8 * count)
        dw = product("dw", (vocab, hidden, count))
        weight_reads.extend((forward, dx))

        # The first contribution *is* the weight gradient. Each subsequent
        # contribution is a temporary, followed by a read/read/write add.
        if first_update is None:
            first_update = dw
        else:
            update = emit(
                "head.output.chunk_sum",
                (vocab, hidden),
                3 * weights * active,
                hidden * vocab * active,
            )
            store(weights * active, dw, update)
        store(values, gather, dw)
        store(8 * count, labels, scatter)
        store(scores, forward, grad)
        store(scores, softmax, grad)
        store(4 * count, nll, reduce)
        store(scores, clear, grad)
        store(scores, grad, dw)
        store(values, dx, copy)
    store(8 * rows, indices, copy)
    if owners:
        # FP64 prefix sums restore the original loss ownership. The peer
        # exchange is still bound after this program by the normal planner.
        prefix = emit("loss.prefix", (rows,), 12 * rows, rows)
        difference = emit("loss.owner_sums", (owners,), 32 * owners, owners)
        store(4 * rows, 0, prefix)
        store(8 * (rows + 1), prefix, difference)
    return {
        "ops": ops,
        "spans": spans,
        "workspace_bytes": workspace_peak(spans),
        "write_index": 0,
        "gradient_index": first_update,
        "compute_index": weight_reads[0],
        "material_bytes": dx_size,
        "material_kind": "adjoint",
        "gather_reads": gathers,
        "matrix_reads": weight_reads,
    }


def stream_loss(precision, keys, policy, targets, owners):
    """Replace the execution prices only. Keep the five logical call identities."""
    projection = keys["head", "forward"]
    loss = keys["ce", "forward"]
    dx = keys["head", "dx"]
    dw = keys["head", "dw"]
    backward = keys["ce", "backward"]
    head, ce = precision[projection], precision[loss]
    matrices = {}
    for direction, key in (("forward", projection), ("dx", dx), ("dw", dw)):
        price = precision[key]
        op = price["ops"][price["compute_index"]]
        check(
            not price["slots"]
            and op["output"] == "fp32"
            and op["gemm"] in ("fp32", "bf16x9"),
            "streamed vocabulary needs native FP32 or internally emulated FP32 GEMMs",
        )
        matrices[direction] = op
    check(
        matrices["forward"]["gemm"] == "fp32"
        and head["compute_index"] == 1
        and head["reads"]["w"] == 0
        and head["ops"][0].get("conversion") == "Cast",
        "streamed vocabulary expects one FP32 weight cast and FP32 activations",
    )
    maximum, vocab = head["output"]["shape"]
    hidden = precision[dx]["output"]["shape"][-1]
    check(
        maximum > 0 and (not targets or max(targets) == maximum),
        "invalid supervised extent",
    )
    alternatives = {
        n: _program(n, maximum, hidden, vocab, policy, matrices, owners)
        for n in sorted(set(targets) | {maximum})
    }
    program = alternatives[maximum]
    if len(alternatives) > 1:
        attach_row_costs(program, alternatives, targets)
        program["member_prices"] = True

    # The projection prepares its weight once. The following call owns
    # every block, so its weight and the selected hidden rows stay live
    # through the final dX and dW, respectively.
    reads = defaultdict(list)
    for value in head["input_reads"]:
        reads[value].extend(program["gather_reads"])
    for value in ce["input_reads"]:
        if value.node == projection:
            reads[value].extend(program["matrix_reads"])
        else:
            reads[value].extend(i + 1 for i in program["gather_reads"])
    cast = head["ops"][0]
    head.update(
        ops=[cast],
        input_reads={},
        spans=[],
        compute_index=0,
        write_index=0,
        workspace_bytes=0,
        material_bytes=cast["temporary_bytes"],
    )
    head["audit"].update(flops=cast["flops"], bytes=cast["bytes"], workspace_bytes=0)
    ce.update(program, input_reads=reads)
    ce["audit"].update(
        flops=sum(op["flops"] for op in program["ops"]),
        bytes=sum(op["bytes"] for op in program["ops"]),
        workspace_bytes=program["workspace_bytes"],
        ce_chunks=len(program["gather_reads"]),
    )
    for key in (backward, dx, dw):
        audit = precision[key]["audit"]
        audit.update(conversion_cost([]), workspace_bytes=0, flops=0, bytes=0)
        precision[key] = {"ops": [], "fused_into": loss, "audit": audit}
    return projection, loss
