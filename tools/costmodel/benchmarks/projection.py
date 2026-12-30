"""Independent tiled FP32 projection and adjoints. Use --profile separately from timing."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
import triton
import triton.language as tl
from measure import emit, experiment, measure


@triton.jit
def _normalize(x, buf, inv, width: tl.constexpr, pad: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, pad)
    pos = row * width + lane
    values = tl.load(x + pos, lane < width, 0.0).to(tl.float32)
    tl.store(buf + pos, values, lane < width)
    tl.store(inv + row, tl.rsqrt(tl.sum(values * values, 0) / width + 1.0e-6))


@triton.jit(do_not_specialize=["rows"])
def _correct(x, buf, corr, dx, rows, width: tl.constexpr, block: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    valid = pos < rows * width
    values = tl.load(x + pos, valid, 0.0).to(tl.float32)
    raw = tl.load(buf + pos, valid, 0.0)
    factor = tl.load(corr + pos // width, valid, 0.0)
    tl.store(dx + pos, raw - values * factor, valid)
    tl.store(buf + pos, values, valid)


def projection(args, rows):
    """The input to each adjoint is its own precomputed FP32 upstream signal."""
    width, columns = args.width, args.columns
    chunk = min(rows, args.chunk)
    shape = [rows, columns, width, chunk]
    x = torch.randn(rows, width, dtype=torch.bfloat16, device="cuda")
    buf = torch.empty(chunk, width, device="cuda")
    w = torch.randn(columns, width, device="cuda")
    inv = torch.empty(rows, device="cuda")
    y = torch.empty(rows, columns, device="cuda")
    dy = torch.randn_like(y)
    corr = torch.randn_like(inv)
    dx = torch.empty_like(x)
    dw = torch.empty_like(w)

    def cast(s):
        _normalize[(len(x[s]),)](x[s], buf, inv[s], width, triton.next_power_of_2(width), num_warps=8)

    def forward(s):
        torch.mm(buf[: len(x[s])], w.T, out=y[s])

    def direct(s):
        torch.mm(dy[s], w, out=buf[: len(x[s])])

    def finish(s):
        grid = (triton.cdiv(x[s].numel(), 512),)
        _correct[grid](x[s], buf, corr[s], dx[s], len(x[s]), width, 512, enable_fp_fusion=False)

    def weight(s):
        dw.addmm_(dy[s].T, buf[: len(x[s])])

    slices = [slice(i, min(rows, i + chunk)) for i in range(0, rows, chunk)]

    def chain(*steps):
        def launch():
            for s in slices:
                for step in steps:
                    step(s)

        return launch

    fwd = chain(cast, forward)
    bwd = chain(direct, finish, weight)
    dw.zero_()
    fwd()
    bwd()
    check = sorted({0, rows - 1, *(s.start for s in slices)})
    ref = x[check].float()
    torch.testing.assert_close(inv[check], torch.rsqrt(ref.square().mean(1) + 1.0e-6))
    torch.testing.assert_close(y[check], ref @ w.T, atol=0.003, rtol=0.001)
    expected = dy[check] @ w - ref * corr[check, None]
    torch.testing.assert_close(dx[check], expected.bfloat16(), atol=0.001, rtol=0.01)
    torch.testing.assert_close(dw[:, :8], dy.T @ x[:, :8].float(), atol=0.01, rtol=0.001)
    emit(verified=shape, tiles=[s.stop - s.start for s in slices], workspace=buf.nbytes)
    if args.profile:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            fwd()
            bwd()
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "launches.json"
            prof.export_chrome_trace(str(path))
            for e in json.loads(path.read_text())["traceEvents"]:
                if e.get("cat") == "kernel":
                    emit(shape=shape, kernel=e["name"], grid=e["args"], ts=e["ts"], us=e["dur"])
        return
    elements = rows * width
    matrix = 2 * elements * columns
    reads = 4 * (elements + rows * columns + len(slices) * w.numel())
    cases = {
        "cast": (chain(cast), 2 * elements + rows, 6 * elements + 4 * rows),
        "forward": (chain(forward), matrix, reads),
        "dx": (chain(direct), matrix, reads),
        "correct": (chain(finish), 2 * elements, 12 * elements + 4 * rows),
        "dw": (chain(weight), matrix, reads + len(slices) * w.nbytes),
    }
    for name, (fn, flops, volume) in cases.items():
        measure(name, fn, args, shape=shape, flops=flops, volume=volume, fmt="fp32")
    for name, fn, keys in (("F", fwd, ["cast", "forward"]), ("B", bwd, ["dx", "correct", "dw"])):
        flops = sum(cases[k][1] for k in keys)
        volume = sum(cases[k][2] for k in keys)
        measure(name, fn, args, shape=shape, flops=flops, volume=volume, fmt="fp32")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="2048,4096,8192,8193")
    parser.add_argument("--columns", type=int, default=24)
    parser.add_argument("--width", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--blocks", type=int, default=24)
    parser.add_argument("--target-ms", type=float, default=2.0)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    sizes = [int(s) for s in args.rows.split(",")]
    if min(args.width, args.columns, args.chunk, *sizes) <= 0:
        parser.error("positive dimensions required")
    with experiment(args):
        for count in sizes:
            projection(args, count)
