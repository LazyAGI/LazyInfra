"""Probe memory-level parallelism and cache capacity with explicit requests.

Run with torchrun --standalone --nproc-per-node=1 locality.py.
The CG load is volatile, so the requested bytes are known even on a warm hit.
The checksum consumes every access. No device counters are required.
"""

import argparse
import math

import torch
import triton
import triton.language as tl

from measure import experiment, measure


@triton.jit
def _visit(data, out, lines, steps, width: tl.constexpr):
    who = tl.program_id(0)
    lane = tl.arange(0, width)
    acc = tl.full((width,), 0.0, tl.float32)
    for i in tl.range(0, steps, num_stages=3):
        row = (who + i * tl.num_programs(0)) % lines
        acc += tl.load(data + row * width + lane, cache_modifier=".cg", volatile=True)
    tl.store(out + who, tl.sum(acc, axis=0))


def sweep(args):
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    width = 2048
    x = torch.randn(2**27, device="cuda")

    def probe(mode, mb, blocks, reads):
        lines = mb * 2**20 // (4 * width)
        steps = math.ceil(reads * 2**20 / (4 * blocks * width))
        out = torch.empty(blocks, device="cuda")

        def visit():
            _visit[(blocks,)](x, out, lines, steps, width, num_warps=8)

        visit()
        for who in [0, blocks - 1]:
            rows = (torch.arange(steps, device="cuda") * blocks + who) % lines
            expected = x.view(-1, width)[rows].double().sum()
            torch.testing.assert_close(out[who].double(), expected, atol=0.005, rtol=0.0002)
        measure(
            f"{mode}.{mb}.{blocks}",
            visit,
            args,
            volume=4 * blocks * (width * steps + 1),
            working_set=mb * 2**20,
            access="CG",
            ctas=blocks,
            steps=steps,
            block_width=width,
            reads=4 * blocks * width * steps,
        )

    # Same total request count up to a CTA wave. Working set alone changes.
    for mib in (1, 4, 8, 16, 24, 32, 40, 44, 48, 49, 50, 51, 52, 56, 64, 80, 96, 128, 256, 512):
        probe("capacity", mib, sm * 8, 512)
    for mib in (16, 512):
        for blocks in sorted({1, 2, 4, 8, 16, 32, 64, sm - 1, sm, sm + 1, sm * 2, sm * 4, sm * 8}):
            probe("parallel", mib, blocks, 32 if blocks < 8 else 256)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--blocks", type=int, default=40)
    parser.add_argument("--target-ms", type=float, default=1.0)
    args = parser.parse_args()
    with experiment(args), torch.no_grad():
        sweep(args)
