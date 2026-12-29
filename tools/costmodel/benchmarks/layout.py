"""Strided copies and grouped projections with explicit output layouts."""

import argparse
import json
import tempfile
from pathlib import Path

import torch

from measure import emit, experiment, measure


def grouped(args, rows):
    g, inner, width = args.groups, args.inner, args.width
    shape = (rows, g, inner)
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    w = torch.randn(g, width, inner, dtype=x.dtype, device=x.device, requires_grad=True)
    dy = torch.randn(rows, g * width, dtype=x.dtype, device=x.device)

    def execute():
        result = torch.bmm(x.transpose(0, 1), w.transpose(1, 2)).transpose(0, 1)
        merged = result.flatten(1)
        dx, dw = torch.autograd.grad(merged, (x, w), dy)
        return result, merged, dx, dw, dx.contiguous(), dw.contiguous()

    for _ in range(4):
        out = execute()
    torch.cuda.synchronize()
    emit(
        shape=shape,
        strides=[v.stride() for v in out],
        sizes=[v.shape for v in out],
        allocated=[
            a.data_ptr() != b.data_ptr() for a, b in ((out[0], out[1]), (out[2], out[4]), (out[3], out[5]))
        ],
    )
    if args.profile:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
        ) as prof:
            execute()
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "layout.json"
            prof.export_chrome_trace(str(path))
            for row in json.loads(path.read_text())["traceEvents"]:
                if row.get("cat") in ("kernel", "gpu_memcpy"):
                    emit(shape=shape, kernel=row["name"], args=row["args"], us=row["dur"])
        return
    measure("grouped", execute, args, shape=shape, flops=6 * rows * w.numel(), graph=False)


def transpose(args, rows, width):
    shape = (args.groups, rows, width)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    target = torch.empty(rows, args.groups, width, dtype=x.dtype, device=x.device)
    volume = x.numel() * 2 * x.element_size()
    measure("contiguous", lambda: target.copy_(x.view_as(target)), args, shape=shape, volume=volume)
    measure(
        "transpose",
        lambda: target.copy_(x.transpose(0, 1)),
        args,
        shape=shape,
        volume=volume,
        strides=x.transpose(0, 1).stride(),
    )
    assert torch.equal(target.transpose(0, 1), x)


def copies(args, rows):
    for width in (args.width, args.inner):
        transpose(args, rows, width)
    x = torch.randn(rows, args.hidden, device="cuda", dtype=torch.bfloat16)
    mask = torch.arange(rows, device="cuda")[:, None] >= rows - 2
    volume = x.numel() * 2 * x.element_size()
    measure("mask", lambda: x.masked_fill_(mask, 0), args, shape=x.shape, volume=volume + rows)
    measure("clone_mask", lambda: x.masked_fill(mask, 0), args, shape=x.shape, volume=2 * volume + rows)
    measure("cast", lambda: x.float(), args, shape=x.shape, volume=x.numel() * 6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="4096,16384,65534")
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--inner", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--blocks", type=int, default=24)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--target-ms", type=float, default=2.0)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--grouped", action="store_true")
    args = parser.parse_args()
    with experiment(args):
        for value in args.rows.split(","):
            if args.profile or args.grouped:
                grouped(args, int(value))
            else:
                copies(args, int(value))
