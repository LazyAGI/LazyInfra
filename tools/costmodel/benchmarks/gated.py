"""Evaluate a clamped, routed SwiGLU and its two adjoints outside training."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch
from torch.nn.functional import silu

from measure import emit, experiment, measure


def activation(x, scores, limit):
    left, right = x.chunk(2, dim=-1)
    gate = left.float().clamp(max=limit)
    up = right.float().clamp(-limit, limit)
    return (silu(gate) * up * scores).to(x.dtype)


def sample(args, op, rows):
    shape = (rows, args.width)
    x = torch.randn(rows, 2 * args.width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    scores = torch.rand(rows, 1, device="cuda", requires_grad=True)
    upstream = torch.randn(shape, device="cuda", dtype=x.dtype)
    if args.dynamic:
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_dynamic(scores, 0)

    def forward():
        return op(x, scores, args.limit)

    y = forward()

    def backward():
        return torch.autograd.grad(y, (x, scores), upstream, retain_graph=True)

    for _ in range(4):
        forward()
        backward()
    if args.verify:
        dx, ds = backward()
        expected = activation(x, scores, args.limit)
        reference = torch.autograd.grad(expected, (x, scores), upstream)
        emit(
            shape=shape,
            max_error=[
                float((a - b).abs().max().item()) for a, b in zip((y, dx, ds), (expected, *reference))
            ],
        )
    if args.profile:
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            forward()
            backward()
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "activation.json"
            prof.export_chrome_trace(str(path))
            for row in json.loads(path.read_text())["traceEvents"]:
                if row.get("cat") in ("kernel", "gpu_memcpy"):
                    emit(shape=shape, kernel=row["name"], args=row["args"], us=row["dur"])
        return
    measure("weighted.forward", forward, args, volume=6 * y.numel() + 4 * rows, shape=shape)
    measure("weighted.backward", backward, args, volume=10 * y.numel() + 8 * rows, shape=shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="16384,131072,393216")
    parser.add_argument("--width", type=int, default=2304)
    parser.add_argument("--blocks", type=int, default=24)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--limit", type=float, default=7.0)
    parser.add_argument("--target-ms", type=float, default=2.0)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    with experiment(args):
        kernel = (
            activation
            if args.eager
            else torch.compile(activation, fullgraph=True, options={"max_autotune": True})
        )
        for value in args.rows.split(","):
            sample(args, kernel, int(value))
        if args.profile and not args.eager and os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
            for path in Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).rglob("*.py"):
                text = path.read_text()
                if "triton_" in text and "silu" in text and "clamp" in text:
                    emit(inductor=path.name, code=text)
