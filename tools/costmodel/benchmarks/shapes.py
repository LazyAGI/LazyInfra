"""Independent single-GPU shape probes. No training tensors or timings are consumed.
Run on an idle GPU with CUDA_VISIBLE_DEVICES=... python shapes.py --seed 17 > measurements.jsonl
Use --probe NAME for a single kernel under ncu. All time measurements are CUDA events.
"""

import argparse
import gc
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _score(q, key, w, out, H: tl.constexpr, D: tl.constexpr, S: tl.constexpr):
    # A Hopper-compatible work sample for one query and a 128-key block.
    row = tl.program_id(0)
    h = tl.arange(0, H)
    d = tl.arange(0, D)
    k = tl.program_id(1) * 128 + tl.arange(0, 128)
    a = tl.load(q + (row * H + h[:, None]) * D + d[None, :])
    b = tl.load(key + k[:, None] * D + d[None, :])
    u = tl.load(w + row * H + h)
    x = tl.dot(a, tl.trans(b)).to(tl.bfloat16)
    weighted = (tl.maximum(x, 0.0) * u[:, None]).to(tl.bfloat16)
    tl.store(out + row * S + k, tl.sum(weighted.to(tl.float32), 0))


@triton.jit
def _attention(q, key, idx, out, S: tl.constexpr, H: tl.constexpr, D: tl.constexpr, block: tl.constexpr):
    # Sparse MQA, shared K and V. One CTA per query, all slots are valid.
    row = tl.program_id(0)
    h = tl.arange(0, H)
    d = tl.arange(0, D)
    p = (row * H + h[:, None]) * D + d[None, :]
    query = tl.load(q + p)
    num = tl.full((H, D), 0.0, tl.float32)
    mx = tl.full((H,), -float("inf"), tl.float32)
    den = tl.full((H,), 0.0, tl.float32)
    for b in tl.range(0, S // block, num_stages=1):
        ids = tl.load(idx + row * S + b * block + tl.arange(0, block))
        kv = tl.load(key + ids[:, None] * D + d[None, :])
        logits = tl.dot(query, tl.trans(kv)) * (D**-0.5)
        nxt = tl.maximum(tl.max(logits, 1), mx)
        z = tl.exp(mx - nxt)
        a = tl.exp(logits - nxt[:, None])
        den = den * z + tl.sum(a, 1)
        num = tl.dot(a.to(tl.bfloat16), kv, num * z[:, None])
        mx = nxt
    tl.store(out + p, num / den[:, None])


def emit(**obj):
    print(json.dumps(obj, ensure_ascii=False), flush=True)


def telemetry():
    fields = "index,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit,utilization.gpu,memory.used"
    idx = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    return subprocess.check_output(
        ["nvidia-smi", "-i", idx, "--query-gpu=" + fields, "--format=csv,noheader,nounits"], text=True
    ).strip()


def test_cases():
    # label, type, M, N, K, batch, left transpose, right transpose
    for name, kind, m, n, k, g, ta, tb in [
        ("square.bf16", "bf16", 8192, 8192, 8192, 1, False, True),
        ("square.ieee", "fp32", 4096, 4096, 4096, 1, False, True),
        ("mhc.fwd", "fp32", 16384, 24, 20480, 1, False, True),
        ("mhc.dx", "fp32", 16384, 20480, 24, 1, False, False),
        ("mhc.dw", "fp32", 24, 20480, 16384, 1, True, False),
        ("vocab.fwd", "fp32", 2048, 129280, 5120, 1, False, True),
        ("vocab.tail", "fp32", 225, 129280, 5120, 1, False, True),
        ("expert.up.dw", "bf16", 5120, 4608, 8192, 48, True, False),
        ("expert.down.dw", "bf16", 2304, 5120, 8192, 48, True, False),
        ("expert.uniform.dw", "bf16", 5120, 4608, 8192, 48, True, False),
    ]:
        method = "grouped" if g > 1 and name != "expert.uniform.dw" else "bmm"
        yield name, dict(fmt=kind, m=m, n=n, k=k, batch=g, ta=ta, tb=tb, method=method)
    yield "hbm.copy", dict(shape=[65536, 4096])
    yield "hbm.cast", dict(shape=[65536, 4096])
    for h in [1, 32, 128, 1024, 16384]:
        yield "reduce." + str(h), dict(shape=[h, 20480])
    yield "index.score", dict(shape=[2048, 8192, 32, 128])
    yield "index.topk", dict(shape=[2048, 16384, 512])
    yield "index.sort", dict(shape=[2048, 512])
    for pattern in ("sliding", "random"):
        yield "sparse." + pattern, dict(shape=[2048, 640, 64, 512], bank=131072)
        yield "scatter." + pattern, dict(shape=[2048, 640, 512], bank=131072)


def setup(name, params):
    def arr(*s, dtype=torch.bfloat16):
        return torch.randn(s, device="cuda", dtype=dtype)

    def buf(*s, dtype=torch.bfloat16):
        return torch.empty(s, device="cuda", dtype=dtype)

    if "fmt" in params:
        m, n, k, g = (params[f] for f in ("m", "n", "k", "batch"))
        dtype = torch.float32 if params["fmt"] == "fp32" else torch.bfloat16
        size = (m * k + n * k + m * n) * g * dtype.itemsize
        flops = 2 * m * n * k * g
        if params["method"] == "grouped":
            a, b = arr(g * k, m), arr(g * k, n)
            offsets = torch.arange(k, (g + 1) * k, k, device="cuda", dtype=torch.int32)
            return lambda: torch._grouped_mm(a.T, b, offs=offsets), flops, size, (a, b)
        dims = () if g == 1 else (g,)
        a = arr(*dims, k, m, dtype=dtype).mT if params["ta"] else arr(*dims, m, k, dtype=dtype)
        b = arr(*dims, n, k, dtype=dtype).mT if params["tb"] else arr(*dims, k, n, dtype=dtype)
        c = buf(*dims, m, n, dtype=dtype)
        mm = torch.mm if g == 1 else torch.bmm
        if name == "mhc.dw":
            old = arr(m, n, dtype=dtype)
            return lambda: torch.addmm(old, a, b, out=c), flops, size + 4 * m * n, (a, b, old)
        return lambda: mm(a, b, out=c), flops, size, (a, b)
    m, n, *extra = params["shape"]
    if name.startswith("hbm"):
        a = arr(m, n)
        b = buf(m, n, dtype=torch.float32 if name.endswith("cast") else torch.bfloat16)
        return lambda: b.copy_(a), 0, m * n * (2 + b.element_size()), (a,)
    if name.startswith("reduce"):
        a = arr(m, n, dtype=torch.float32)
        b = buf(m, dtype=torch.float32)
        return lambda: torch.sum(a, dim=1, out=b), m * (n - 1), 4 * m * (n + 1), (a,)
    if name == "index.topk":
        a = arr(m, n)
        k = extra[0]
        return lambda: torch.topk(a, k, sorted=False).indices, 0, 6 * m * n + 10 * m * k, (a,)
    if name == "index.sort":
        a = torch.randint(0, 65536, (m, n), device="cuda")
        return lambda: torch.sort(a).values, 0, 24 * m * n, (a,)
    if name == "index.score":
        h, d = extra
        q, key, w, out = arr(m, h, d), arr(n, d), arr(m, h), buf(m, n)

        def score():
            _score[(m, n // 128)](q, key, w, out, h, d, n, num_warps=4)
            return out

        return score, 2 * m * n * h * d, 2 * (m * h * (d + 1) + n * d + m * n), (q, key, w)
    bank = params["bank"]
    if name.endswith("sliding"):
        idx = torch.arange(m, device="cuda")[:, None] + torch.arange(n, device="cuda")[None, :]
    else:
        idx = torch.randint(bank, (m, n), device="cuda")
    if name.startswith("scatter"):
        d = extra[0]
        src = arr(m * n, d, dtype=torch.float32)
        flat = idx.flatten()
        target = buf(bank, d, dtype=torch.float32).zero_()
        return lambda: target.index_add_(0, flat, src), 0, m * n * (8 + 12 * d), (src, flat)
    h, d = extra
    q, key, out = arr(m, h, d), arr(bank, d), buf(m, h, d)
    ids = idx.int()

    def attn():
        _attention[(m,)](q, key, ids, out, n, h, d, 32, num_warps=8, num_stages=1)
        return out

    return attn, 4 * m * n * h * d, 4 * m * h * d + m * n * (2 * d + 4), (q, key, ids)


def run_case(name, params, args):
    # Two distinct allocation pools. Each is visited once by each A/A role
    # per balanced crossover pair. No host transfers in the timing region.
    torch.cuda.reset_peak_memory_stats()
    graphs, signatures = [], []
    stats = []
    for pool in range(2):
        torch.manual_seed(args.seed)
        fn, flops, nbytes, inputs = setup(name, params)
        for _ in range(6):
            out = fn()
        torch.cuda.synchronize()
        if args.probe:
            torch.cuda.cudart().cudaProfilerStart()
            fn()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(3):
            out = fn()
        end.record()
        end.synchronize()
        repeats = max(1, min(128, round(3 / max(0.01, begin.elapsed_time(end)))))
        if pool == 0:
            rep = repeats
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for _ in range(rep):
                result = fn()
        graph.replay()
        torch.cuda.synchronize()
        sample = result.flatten()[:256].float()
        if not torch.isfinite(sample).all():
            raise ValueError("non-finite probe")
        signatures.append(
            [
                hashlib.sha256(x.flatten()[:256].cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
                for x in inputs
            ]
        )
        stats.append(float(sample.sum().item()))
        graphs.append((graph, fn, inputs, result))
    assert signatures[0] == signatures[1]
    seed = random.Random(args.seed)
    schedule = [0, 1] * (args.blocks // 2)
    seed.shuffle(schedule)
    samples = []
    for which in schedule:
        seq = (which, 1 - which, 1 - which, which)
        trials = []
        for identity in (0, 1):
            order = [a ^ identity for a in seq]
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            for j, index in enumerate(order):
                starts[j].record()
                graphs[index][0].replay()
                ends[j].record()
            ends[-1].synchronize()
            slots = [a.elapsed_time(b) / rep for a, b in zip(starts, ends)]
            trials.append(dict(allocation=identity, roles=seq, ms=slots))
        samples.append(trials)
    emit(
        case=name,
        params=params,
        flops=flops,
        traffic=nbytes,
        warm=6,
        repeats=rep,
        identity=samples,
        stats=stats,
        input_samples=signatures,
        peak=torch.cuda.max_memory_allocated(),
        after=telemetry(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--probe")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--include", nargs="+")
    args = p.parse_args()
    assert args.blocks > 0 and args.blocks % 2 == 0
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu = torch.cuda.get_device_properties(0)
    emit(
        device=gpu.name,
        sms=gpu.multi_processor_count,
        cuda=torch.version.cuda,
        torch=torch.__version__,
        triton=triton.__version__,
        capability=torch.cuda.get_device_capability(),
        start=telemetry(),
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        options=vars(args),
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        for name, params in test_cases():
            if (args.probe and name != args.probe) or (args.include and name not in args.include):
                continue
            try:
                run_case(name, params, args)
            except Exception as e:
                emit(case=name, error=str(e)[:600])
            gc.collect()
            torch.cuda.empty_cache()
    emit(done=True, stamp=time.time(), end=telemetry())
