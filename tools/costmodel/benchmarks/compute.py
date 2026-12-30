"""Isolated shape controls and separate launch geometry capture (Hopper or newer)."""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

import shapes
from measure import emit, experiment, measure


def matrices(holdout):
    # Logical work, including deliberately incomplete waves and N tile tails.
    for n in (
        [7, 23, 31, 63, 95, 257, 1025] if holdout else [8, 16, 24, 32, 33, 48, 64, 65, 128, 256, 512, 1024]
    ):
        for fmt in ("fp32", "bf16"):
            for m in (4096, 16384):
                name = f"narrow.{fmt}.{m}.{n}"
                yield name, dict(fmt=fmt, m=m, n=n, k=4096, batch=1, ta=False, tb=True, method="mm")
    for grid in (
        [130, 135, 267, 395] if holdout else [32, 64, 128, 131, 132, 133, 160, 256, 264, 265, 396, 528]
    ):
        yield (
            f"grid.{grid}",
            dict(fmt="bf16", m=grid * 128, n=128, k=4096, batch=1, ta=False, tb=True, method="mm"),
        )


def controls(holdout):
    n = 2**25 if holdout else 2**24

    def random(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, dtype=dtype, device="cuda")

    # Fixed size, varying available independent output rows.
    x = random(n, dtype=torch.float32)
    for rows in (1, 4, 16, 32, 64, 128, 256, 1024, 4096, 16384, 65536):
        a = x.view(rows, -1)
        yield f"sum.{rows}", lambda: a.sum(-1), n - rows, 4 * (n + rows), a
    for stride in (1, 2, 4, 8, 16, 32):
        a = random(n * stride)[::stride]
        b = torch.empty(n, device="cuda", dtype=a.dtype)
        yield f"stride.{stride}", lambda: b.copy_(a), 0, 4 * n, a
        del a
    a = random(n // 4096, 4096)
    b = random(*a.shape)
    t = random(4096)
    yield "rmsnorm", lambda: F.rms_norm(a, [4096], t), 4 * n, 4 * n + 8192, a
    yield "layernorm", lambda: F.layer_norm(a, [4096], t), 5 * n, 4 * n + 8192, a
    yield "softmax", lambda: F.softmax(a, dim=-1), 5 * n, 4 * n, a
    yield "swiglu", lambda: F.silu(a) * b, 5 * n, 10 * n, a

    def rope():
        head, tail = a.chunk(2, dim=-1)
        return a * t + torch.cat((-tail, head), dim=-1) * t

    yield "rope", rope, 3 * n, 4 * n + 4 * n // 2 + 4 * n + 4 * n + 6 * n, a
    yield "cast", lambda: a.float(), 0, 6 * n, a
    low = a.to(torch.float8_e4m3fn)
    yield "quantize", lambda: a.to(low.dtype), 0, 3 * n, a
    yield "dequantize", lambda: low.bfloat16(), 0, 3 * n, low
    for size in (16, 256, 4096, 65536, n):
        target = torch.zeros(n, device="cuda")
        ids = torch.randint(size, (n,), device="cuda")
        yield f"gather.{size}", lambda: torch.index_select(x, 0, ids), 0, 16 * n, ids
        yield f"atomic.{size}", lambda: target.scatter_add_(0, ids, x), n, 20 * n, ids
    logits = random(512, 129280, dtype=torch.float32)
    labels = torch.randint(129280, (512,), device="cuda")
    for chunk in (128, 512):

        def cross_entropy():
            return sum(
                F.cross_entropy(z, y, reduction="sum")
                for z, y in zip(logits.split(chunk), labels.split(chunk))
            )

        yield f"ce.{chunk}", cross_entropy, 5 * logits.numel(), 12 * logits.numel(), logits
    q, k, v = [random(1, 32, 2048, 128) for _ in range(3)]
    for causal in (False, True):
        pairs = 32 * 2048 * (2049 if causal else 4096) // 2
        yield (
            f"sdpa.{causal}",
            lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal),
            4 * pairs * 128,
            8 * q.numel(),
            q,
        )
    for direction in ("gate", "down"):
        m, k, n = (4096, 5120, 4608) if direction == "gate" else (4096, 2304, 5120)
        groups = 16
        weight = random(groups, n, k)
        inputs = random(groups * m, k)
        grad = random(groups * m, n)
        offsets = torch.arange(m, (groups + 1) * m, m, device="cuda", dtype=torch.int32)
        volume = 2 * groups * (m * k + n * k + m * n)
        math_ops = 2 * groups * m * n * k
        for stage, left, right in (
            ("fwd", inputs, weight.mT),
            ("dx", grad, weight),
            ("dw", inputs.T, grad),
        ):
            yield (
                f"group.{direction}.{stage}",
                lambda: torch._grouped_mm(left, right, offs=offsets),
                math_ops,
                volume,
                left,
            )


def kernel_trace(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        fn()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "trace.json"
        prof.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    return [
        dict(name=e["name"], ts=e["ts"], us=e["dur"], details=e.get("args", {}))
        for e in events
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    ]


def run(args):
    def probe(name, fn, work, volume, shape):
        try:
            out = fn()
            sample = out.flatten()[:128].float()
            if not torch.isfinite(sample).all():
                raise ValueError("non-finite output")
            if args.profile:
                emit(case=name, kernels=kernel_trace(fn), shape=shape, profile=True)
            else:
                measure(
                    name,
                    fn,
                    args,
                    flops=work,
                    volume=volume,
                    shape=shape,
                    checksum=float(sample.sum()),
                    dtype=str(out.dtype),
                )
        except (RuntimeError, TypeError, ValueError) as exc:
            emit(case=name, error=str(exc)[:400])
        gc.collect()

    if args.profile:
        for name, params in shapes.test_cases():
            fn, work, volume, _ = shapes.setup(name, params)
            probe(name, fn, work, volume, params)
    for name, params in matrices(args.seed == 101):
        fn, work, volume, _ = shapes.setup(name, params)
        probe(name, fn, work, volume, params)
    for name, fn, work, volume, sample in controls(args.seed == 101):
        probe(name, fn, work, volume, list(sample.shape))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--target-ms", type=float, default=1.5)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    with experiment(args), torch.no_grad():
        run(args)
