"""Explicit BF16 CTA launch experiments with a fixed K loop and tile order.

The boundary sweep changes only M. The panel sweep changes order while
holding inputs, precision, tile, useful work and output size constant.
"""

import argparse

import torch
import triton
import triton.language as tl

from measure import experiment, measure


@triton.jit
def _gemm(
    left,
    right,
    result,
    rows,
    columns,
    depth,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
    GROUP: tl.constexpr,
):
    index = tl.program_id(0)
    x, y = tl.cdiv(rows, TM), tl.cdiv(columns, TN)
    start = index // (GROUP * y) * GROUP
    height = tl.minimum(x - start, GROUP)
    local = index % (GROUP * y)
    m = (start + local % height) * TM + tl.arange(0, TM)
    n = (local // height) * TN + tl.arange(0, TN)
    accumulator = tl.full((TM, TN), 0.0, tl.float32)
    for step in range(tl.cdiv(depth, TK)):
        k = step * TK + tl.arange(0, TK)
        a = tl.load(
            left + m[:, None] * depth + k[None, :],
            mask=(m[:, None] < rows) & (k[None, :] < depth),
            other=0.0,
        )
        b = tl.load(
            right + n[:, None] * depth + k[None, :],
            mask=(n[:, None] < columns) & (k[None, :] < depth),
            other=0.0,
        )
        accumulator = tl.dot(a, tl.trans(b), accumulator)
    tl.store(
        result + m[:, None] * columns + n[None, :],
        accumulator.to(tl.bfloat16),
        mask=(m[:, None] < rows) & (n[None, :] < columns),
    )


def probe(args, m, n, k, groups):
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    c = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    # Compare the tile boundaries with FP64, including masked tails.
    rows = torch.tensor([0, m // 2, m - 1], device="cuda")
    cols = torch.tensor([0, n // 2, n - 1], device="cuda")
    reference = a[rows].double() @ b[cols].double().T
    first = None
    tm, tn, tk = args.tile
    grid = triton.cdiv(m, tm) * triton.cdiv(n, tn)
    for group in groups:

        def run():
            return _gemm[(grid,)](
                a, b, c, m, n, k, tm, tn, tk, group, num_warps=args.warps, num_stages=args.stages
            )

        compiled = run()
        torch.testing.assert_close(
            c[rows[:, None], cols[None, :]].double(), reference, rtol=0.01, atol=0.015
        )
        if len(groups) > 1:
            if first is None:
                first = c.clone()
            else:
                torch.testing.assert_close(c, first, rtol=0, atol=0)
        shape = dict(
            m=m,
            n=n,
            k=k,
            fmt="bf16",
            tile=args.tile,
            group=group,
            grid=grid,
            registers=compiled.n_regs,
            shared=compiled.metadata.shared,
            spills=compiled.n_spills,
            warps=args.warps,
            stages=args.stages,
        )
        measure(
            f"tile.{m}.{n}.{k}.{group}",
            run,
            args,
            flops=2 * m * n * k,
            volume=2 * (m * k + k * n + m * n),
            shape=shape,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--target-ms", type=float, default=1.0)
    p.add_argument("--tile", nargs=3, type=int, default=[128, 128, 64])
    p.add_argument("--warps", type=int, default=4)
    p.add_argument("--stages", type=int, default=3)
    p.add_argument("--mode", choices=["waves", "order", "both"], default="both")
    args = p.parse_args()
    if any(x < 16 or x & (x - 1) for x in args.tile):
        p.error("tile dimensions must be powers of two, at least 16")
    with experiment(args), torch.no_grad():
        if args.mode != "order":
            sms = torch.cuda.get_device_properties(0).multi_processor_count
            tm, tn, tk = args.tile
            for tiles in (1, 2, 8, 32, sms // 2, sms, 2 * sms, 3 * sms):
                for delta in (-1, 0, 1):
                    probe(args, tm * tiles + delta, tn, 4096, [1])
            for depth in (4095, 4096, 4097):
                probe(args, tm * 8, tn * 16, depth, [8])
        if args.mode != "waves":
            for n in (2048, 4096, 8192, 16384, 32768):
                for k in (1024, 4096):
                    probe(args, 4096, n, k, [1, 4, 8, 32])
