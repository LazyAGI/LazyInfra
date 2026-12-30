"""Mixed-precision issue experiments, with no GEMM library dispatch.

Each block performs many FMAs on a single pair of tiles, keeping global
traffic small. Change resident demand with --blocks-per-sm. Time and
profile in separate invocations. See compete.run_case for stream ordering.
"""

import argparse
import os

import torch
import triton
import triton.language as tl

from compete import run_case
from measure import experiment


@triton.jit
def _mma(a, b, c, steps, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    k = tl.arange(0, K)
    x = tl.load(a + (pid * M + m[:, None]) * K + k[None, :])
    y = tl.load(b + (pid * N + n[:, None]) * K + k[None, :])
    z = tl.full((M, N), 0.0, tl.float32)
    for i in range(steps):
        z = tl.dot(x, tl.trans(y), z)
    tl.store(c + (pid * M + m[:, None]) * N + n[None, :], z)


@triton.jit
def _simt(a, b, c, steps, L: tl.constexpr):
    idx = tl.program_id(0) * L + tl.arange(0, L)
    x = tl.load(a + idx)
    y = tl.load(b + idx)
    acc = tl.full((L,), 0.0, tl.float32)
    for i in range(steps):
        acc = tl.fma(x, y, acc)
    tl.store(c + idx, acc)


def primitive(fmt, copies):
    dims = dict(bf16=torch.bfloat16, fp16=torch.float16, fp32=torch.float32)
    blocks = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count * copies
    m, n, k = 64, 128, 64
    steps = 2048
    if fmt == "fp32":
        m, n, k = 128, 16, 1
        steps *= 16

    def ones(size):
        return torch.ones((blocks, size), device="cuda", dtype=dims[fmt])

    if fmt == "fp32":
        a, b = ones(m * n), ones(m * n)
    else:
        a, b = ones(m * k), ones(n * k)
    c = torch.empty((blocks, m * n), device="cuda", dtype=torch.float32)

    def launch():
        if fmt == "fp32":
            return _simt[(blocks,)](a, b, c, steps, m * n, num_warps=4, num_stages=1)
        return _mma[(blocks,)](a, b, c, steps, m, n, k, num_warps=4, num_stages=1)

    compiled = launch()
    if not torch.all(c == k * steps):
        raise ArithmeticError("unexpected accumulation")
    return launch, dict(
        name=fmt,
        ctas=blocks,
        threads=128,
        registers=compiled.n_regs,
        shared=compiled.metadata.shared,
        spills=compiled.n_spills,
        flops=2 * m * n * k * steps * blocks,
        hbm=sum(x.numel() * x.element_size() for x in (a, b, c)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--blocks-per-sm", type=int, default=1)
    p.add_argument("--offset-cycles", type=int, default=495000)
    p.add_argument("--connections", type=int, choices=range(1, 33), default=8)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    if args.blocks_per_sm < 1:
        p.error("expected a positive CTA count")
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = str(args.connections)
    with experiment(args):
        for case in ("bf16+bf16", "bf16+fp16", "bf16+fp32", "fp32+fp32", "bf16+fp16+fp32"):
            names = case.split("+")
            run_case(names, [args.blocks_per_sm] * len(names), args, factory=primitive)
