"""Local vector kernels emitted after shape binding."""

from math import prod

from ..hardware.specification import positive


def _index_chunks(shape, strides, element_bytes):
    """ATen TensorIterator splits on the largest byte extent, not the payload.

    Narrowing one operand preserves the other operands' strides. In a
    transpose a second dimension may still overflow signed 32-bit indexing.
    """
    limit = 2**31 - 1
    if all(
        1 + sum((n - 1) * s * element_bytes for n, s in zip(shape, stride)) <= limit for stride in strides
    ):
        yield shape
        return
    axis = max(range(len(shape)), key=lambda i: (shape[i] - 1) * max(s[i] for s in strides))
    first = shape[axis] // 2
    for size in (first, shape[axis] - first):
        yield from _index_chunks((*shape[:axis], size, *shape[axis + 1 :]), strides, element_bytes)


def _iterator_grid(name, dtype, size, span):
    # Four scalar items per thread. Partial CTAs execute a shorter path.
    blocks, tail = divmod(size, 512)
    return dict(
        kernel_variant=name + "." + dtype,
        parallel_ctas=blocks + bool(tail),
        loop_grids=(((name + "." + dtype, blocks, 4, int(bool(tail)), (tail + 127) // 128, span), 1),),
    )


def grouped_transpose(shape, dtype, element_bytes, *, weight=False):
    """BMM writes group-major output and dX, and a transposed dW.

    Expose a contiguous token-major output (or a row-major parameter).
    Count unique HBM bytes. A warp reading a strided weight tile may
    request one 32-byte L2 sector per lane before neighboring rows reuse it.
    """
    a, b, c = shape
    if min(shape) <= 0 or (min(b, c) if weight else min(a, b)) == 1:
        return
    output = (b * c, c, 1)
    source = (b * c, 1, b) if weight else (c, a * c, 1)
    for part in _index_chunks(shape, (output, source), element_bytes):
        count = prod(part)
        size = count * element_bytes
        fetch = count * min(32, b * element_bytes) if weight else size
        yield dict(
            name="layout.transpose",
            shape=part,
            source_strides=source,
            target_strides=output,
            dtype="fp32",
            output=dtype,
            flops=0,
            bytes=2 * size,
            l2_bytes=fetch + size,
            **_iterator_grid("iter.copy3", dtype, count, 2 * size),
        )


def masked_output(shape, dtype, element_bytes):
    """Out-of-place row mask. Forward and its adjoint each clone then fill."""
    rows, width = shape
    count = rows * width
    if not count:
        return
    size = count * element_bytes
    yield dict(name="layout.clone", shape=shape, dtype="fp32", output=dtype, flops=0, bytes=2 * size)
    for part in _index_chunks(shape, ((width, 1), (1, 0)), element_bytes):
        count = prod(part)
        size = count * element_bytes
        yield dict(
            name="layout.masked_fill",
            shape=part,
            dtype="fp32",
            output=dtype,
            flops=0,
            bytes=2 * size + part[0],
            l2_bytes=2 * size + count,
            **_iterator_grid("iter.mask2", dtype, count, 2 * size + part[0]),
        )


def weighted_swiglu_steps(rows, width):
    """Inductor's clamped BF16 activation with FP32 mixture scores.

    Forward fuses both projections' activation with the mixture weight.
    Backward emits one row reduction for the score and a second kernel
    writing concatenated gate and up gradients. Both read the projections
    and upstream gradient. In the latter, each half loads the same inputs
    with complementary predicates. Count both requests at L2 and the
    unique input once at HBM. The two branches execute before selection.
    """
    n = positive(rows, "rows", integer=True) * positive(width, "width", integer=True)
    common = dict(dtype="fp32", scalar_issue=True)
    # Three clamps, sigmoid (scale, exp2, add, reciprocal), three multiplies.
    yield dict(
        **common,
        kernel_variant="weighted_swiglu.forward",
        flops=10 * n,
        sfu_ops=2 * n,
        bytes=6 * n + 4 * rows,
        l2_bytes=10 * n,
    )
    yield dict(
        **common,
        kernel_variant="weighted_swiglu.scores",
        flops=11 * n - rows,
        sfu_ops=2 * n,
        bytes=6 * n + 4 * rows,
        l2_bytes=6 * n + 4 * rows,
    )
    # Two sigmoid evaluations per output lane, plus clamp, predicate,
    # product and product-rule arithmetic for both derivative expressions.
    yield dict(
        **common,
        kernel_variant="weighted_swiglu.pair",
        flops=2 * 25 * n,
        sfu_ops=8 * n,
        bytes=10 * n + 4 * rows,
        l2_bytes=16 * n + 8 * n,
    )


def narrow_rms_norm(rows, width, max_gradient_ctas, *, backward):
    """Transformer Engine general BF16 path with four rows per CTA.

    The backward occupancy limit is a property of the compiled main kernel
    and the device. The finalizer instead assigns 32 columns to a block of
    four warps. It scans FP32 partial gradients on the same stream.
    """
    positive(rows, "rows", integer=True)
    positive(width, "width", integer=True, maximum=128)
    positive(max_gradient_ctas, "max_gradient_ctas", integer=True)
    if not backward:
        yield from rms_norm_steps(rows, width)
        return
    groups = min((rows + 3) // 4, max_gradient_ctas)
    partial = 4 * groups * width
    n = rows * width
    yield dict(
        name="RMSNorm.grad",
        pass_name="dgamma_part",
        dtype="fp32",
        scalar_issue=True,
        flops=10 * n,
        bytes=6 * n + 4 * rows + 2 * width + partial,
        parallel_ctas=groups,
        workspace=partial,
    )
    yield dict(
        name="RMSNorm.finalize",
        dtype="fp32",
        scalar_issue=True,
        kernel_variant="rmsnorm.bf16.finalize.4x32",
        parallel_ctas=(width + 31) // 32,
        flops=(groups + 3) * width,
        useful=(groups - 1) * width,
        bytes=partial + 2 * width,
    )


def rotary_steps(rows, heads, kv_heads, width, *, backward):
    """Pair Q and K along the head axis, rotate three axes, and restore Q and K.

    This eager implementation uses BF16 storage and FP32 math. Cosines and
    sines are cached BF16 constants shared by every head. Their FP32 casts
    are saved for backward. Each half rotation negates half the channels.
    """
    if width % 8:
        raise ValueError("temporal and spatial axes require whole channel pairs")

    def vector(phase, work, volume, **extra):
        return dict(
            name="RoPE", pass_name=phase, dtype="fp32", scalar_issue=True, flops=work, bytes=volume, **extra
        )

    for divider in (2, 4, 4):
        table = rows * (width // divider)
        n = table * (heads + kv_heads)
        # In backward, the split of the paired heads becomes a concatenation.
        yield vector("pair", 0, 4 * n)
        yield vector("promote", 0, 6 * n)
        if not backward:
            yield vector("cos", 0, 6 * table)
        yield vector("first", n, 8 * n + 4 * table, l2_bytes=12 * n)
        if not backward:
            yield vector("negate", n // 2, 4 * n)
            yield vector("rotate", 0, 8 * n)
            yield vector("sin", 0, 6 * table)
        yield vector("second", n, 8 * n + 4 * table, l2_bytes=12 * n)
        if backward:
            yield vector("negate", n // 2, 4 * n)
            yield vector("rotate", 0, 8 * n)
        yield vector("sum", n, 12 * n)
        yield vector("round", 0, 6 * n)
    # Forward materializes Q and K. Their adjoints reassemble only the
    # two spatial parts before the spatial RMSNorm backward.
    for channels in (heads, kv_heads):
        count = rows * channels * width
        yield vector("concat", 0, (2 if backward else 4) * count)


def rms_norm_steps(rows, width, *, backward=False, composite=False):
    """BF16 activations and gamma, FP32 reductions and intermediate math.

    The explicit composite path follows ATen's opmath implementation with
    an affine weight. Count a broadcast vector once at HBM and the logical
    tensor requests at cache. A fused kernel never materializes the chain.
    """
    rows = positive(rows, "rows", integer=True)
    width = positive(width, "width", integer=True)
    n = rows * width

    def kernel(operation, work, volume, **extra):
        return dict(
            name="RMSNorm." + operation, dtype="fp32", scalar_issue=True, flops=work, bytes=volume, **extra
        )

    if not composite:
        if backward:
            yield kernel("grad", 10 * n, 6 * n + 4 * rows + 4 * width)
        else:
            yield kernel("forward", 4 * n + 2 * rows, 4 * n + 4 * rows + 2 * width)
        return

    yield kernel("cast_in", 0, 6 * n)
    if not backward:
        yield kernel("square", n, 8 * n)
        yield kernel("mean", n, 4 * (n + rows), reduce_shape=(rows, width))
        yield kernel("epsilon", rows, 8 * rows)
        yield kernel("inverse_rms", rows, 8 * rows)
        yield kernel("normalize", n, 8 * n + 4 * rows, l2_bytes=12 * n)
        yield kernel("affine", n, 8 * n + 2 * width, l2_bytes=10 * n)
    else:
        # Differentiate y = (x * inv_rms) * gamma. The two sums are
        # across different axes. Only the second is contiguous.
        yield kernel("d_scale", n, 12 * n)
        yield kernel("d_normalized", n, 8 * n + 2 * width, l2_bytes=10 * n)
        yield kernel("d_gamma", n - width, 4 * (n + width))
        yield kernel("cast_gamma", 0, 6 * width)
        yield kernel("d_inverse", n, 12 * n)
        yield kernel("direct", n, 8 * n + 4 * rows, l2_bytes=12 * n)
        yield kernel("d_inverse_sum", n - rows, 4 * (n + rows), reduce_shape=(rows, width))
        yield kernel("cube", 2 * rows, 8 * rows)
        yield kernel("coefficient", rows, 8 * rows)
        yield kernel("d_mean", rows, 12 * rows)
        yield kernel("expand", n, 4 * (n + rows), l2_bytes=8 * n)
        # Eager pow(x, 2) backward makes a private copy for the power
        # of one, scales it, then multiplies by the expanded adjoint.
        yield kernel("copy", 0, 8 * n)
        yield kernel("twice", n, 8 * n)
        yield kernel("through_square", n, 12 * n)
        yield kernel("add", n, 12 * n)
    yield kernel("cast_out", 0, 6 * n)
