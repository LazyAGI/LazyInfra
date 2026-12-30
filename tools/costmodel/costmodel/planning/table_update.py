"""Owner-local row and column scaling of a dense table update."""
from ..common.contracts import check


def sinkhorn_update(name, shape, shards, replicas, policy, *, fused, master, gradient_bytes):
    """Scan the logical rows of each shard. Keep padding out of global statistics."""
    rows, width = shape
    check(replicas % shards == 0 and len(shape) == 2, "invalid row owner layout")
    extent = (rows + shards - 1)//shards
    valid = [min(extent, max(0, rows-(rank % shards)*extent)) for rank in range(replicas)]
    chunk = min(extent, policy["optimizer_chunk_rows"])
    block = policy["sinkhorn_block_rows"]
    steps = policy["sinkhorn_steps"]
    momentum = 4 if master else 2
    full = extent*width
    ops = []

    def scan(label, work):
        sizes = {r: work(r, r*width) for r in set(valid)}
        flops, volume = sizes[extent]
        op = dict(name=name+"."+label, dtype="fp32", shape=(extent, width), flops=flops, bytes=volume)
        if len(sizes) > 1:
            op["member_work"] = tuple((*sizes[r], 0) for r in valid)
        ops.append(op)

    def reduce(label, count):
        if shards > 1:
            ops.append(dict(name=name+"."+label, collective="all_reduce", domain="dp", bytes=4*count,
                            group_size=shards, stride=1))

    # One multiply and one scaled add on an FP32 temporary. BF16 momentum
    # needs two casts. The owner has a full dense gradient, including zeros.
    reads = momentum + gradient_bytes
    update_bytes = (2*momentum + gradient_bytes + 24 if momentum == 2 else 16 + gradient_bytes)
    scan("momentum", lambda r, n: (3*full, update_bytes*full))
    # Eager read_rows casts to a private FP32 buffer, then performs two
    # in-place operations and a vector norm. A fused scan reads m and g once.
    norm_bytes = reads if fused else reads+24
    scan("norm", lambda r, n: (5*n+r, norm_bytes*n + 4*r))
    reduce("mean", 1)
    scan("active", lambda r, n: (r, 8*r))
    for iteration in range(steps):
        if iteration % 2 == 0:
            scan("rows", lambda r, n: (7*n+3*r, (norm_bytes + (0 if fused else 16))*n + 8*r + 4*width))
        else:
            # Each CTA writes a partial vector before the rank-local sum.
            def columns(r, n):
                scratch = 8*((r+block-1)//block)*width if fused else 0
                return 7*n, (norm_bytes + (0 if fused else 24))*n + 4*r + 8*width + scratch
            scan("columns", columns)
            reduce("squared", width)
            scan("rescale", lambda r, n: (4*width, 12*width))
    # Reconstruct Nesterov, multiply by the two factors, add to the master
    # and cast the updated weights back if the model uses a BF16 copy.
    scan("apply", lambda r, n: (7*n, (reads+48)*n + 4*(r+width) + (0 if master else 6*full)))
    factors = 4*(extent+width)
    partial = 4*((extent+block-1)//block)*width if fused else 0
    workspace = factors + max(partial, 4*chunk*width*(1 if fused else 2))
    return dict(ops=ops, matrices=[], member_prices=True,
                spans=[("optimizer_workspace", workspace, 0, len(ops)-1)], workspace_bytes=workspace,
                audit=dict(name=name, phase="optimizer", output_shape=(extent, width), host=False,
                           iterations=steps, valid_rows=valid, block_rows=block if fused else None,
                           flops=sum(op.get("flops", 0) for op in ops),
                           bytes=sum(op["bytes"] for op in ops if "collective" not in op)))
