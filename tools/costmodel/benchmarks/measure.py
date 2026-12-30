"""CUDA event measurements, one process per physical GPU. No CostModel imports.

Use torchrun --standalone --nproc-per-node=N device.py ... with N idle GPUs.
Each response line is an independent JSON record. Use a separate run for CUPTI.
"""

import contextlib
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist


def emit(**row):
    print(json.dumps(dict(rank=rank(), **row), separators=(",", ":")), flush=True)


def rank():
    return int(os.getenv("LOCAL_RANK", "0"))


def world():
    return int(os.getenv("WORLD_SIZE", "1"))


def sync():
    torch.cuda.synchronize()
    if world() > 1:
        dist.barrier(device_ids=[rank()])
        torch.cuda.synchronize()


def event():
    return torch.cuda.Event(enable_timing=True)


def resources(launch, offline=False):
    """Describe the compiled Triton kernel, keeping static and runtime metrics separate."""
    binary = launch.asm["cubin"]
    info = {"sha256": hashlib.sha256(binary).hexdigest(), "shared": launch.metadata.shared}
    if not offline:
        info.update(registers=launch.n_regs, spills=launch.n_spills)
    tool = shutil.which("cuobjdump") or shutil.which("cuobjdump", path="/usr/local/cuda/bin")
    if tool:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "kernel.cubin"
            f.write_bytes(binary)
            try:
                raw = subprocess.check_output(
                    [tool, "--dump-sass", "--dump-resource-usage", str(f)], text=True, timeout=15
                )
            except (subprocess.SubprocessError, OSError) as e:
                info["disassembly_error"] = str(e)[:300]
            else:
                ops = re.findall(r"/\*[a-f\d]+\*/\s+(?:@!?[UP0-9]+\s+)?([A-Z0-9]+)", raw)
                info["static_instructions"] = dict(Counter(ops))
                if offline:
                    from instructions import inspect

                    info["analysis"] = inspect(raw.splitlines())
                    info["usage"] = dict(re.findall(r"\b([A-Z]+):(\d+)", raw))
    return info


def telemetry():
    device = os.getenv("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(world())))).split(",")[rank()]
    fields = (
        "uuid",
        "driver_version",
        "power.draw",
        "power.limit",
        "temperature.gpu",
        "clocks.sm",
        "clocks.mem",
        "utilization.gpu",
        "memory.used",
        "pcie.link.gen.current",
        "pcie.link.width.current",
    )
    cmd = ["nvidia-smi", "-i", device, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]
    return dict(zip(fields, subprocess.check_output(cmd, text=True).strip().split(", ")))


@contextlib.contextmanager
def experiment(args):
    start = time.monotonic()
    torch.cuda.set_device(rank())
    if world() > 1:
        dist.init_process_group(
            "nccl", timeout=timedelta(seconds=90), device_id=torch.device("cuda", rank())
        )
    torch.manual_seed(args.seed)
    gpu = torch.cuda.get_device_properties(rank())
    torch.backends.cuda.matmul.allow_tf32 = False
    emit(
        device=gpu.name,
        sms=gpu.multi_processor_count,
        capability=torch.cuda.get_device_capability(),
        memory=gpu.total_memory,
        l2=getattr(gpu, "L2_cache_size", None),
        cuda=torch.version.cuda,
        torch=torch.__version__,
        nccl=torch.cuda.nccl.version(),
        world=world(),
        options=vars(args),
        telemetry=telemetry(),
        source={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")
        },
    )
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            sync()
            yield
            sync()
        emit(done=True, seconds=time.monotonic() - start, telemetry=telemetry())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def orders(blocks, seed):
    if blocks <= 0 or blocks % 2:
        raise ValueError("even positive block count required")
    roles = [0, 1] * (blocks // 2)
    random.Random(seed).shuffle(roles)
    return [[a, 1 - a, 1 - a, a] for a in roles]


def measure(name, fn, args, *, flops=0, volume=0, graph=True, repeats=None, **meta):
    """Time identical calls in a balanced crossover. Warm the event pool before timing."""
    for _ in range(8):
        fn()
    events = [event() for _ in range(5)]
    for mark in events:
        mark.record()
    events[-1].synchronize()
    if repeats is None:
        events[0].record()
        for _ in range(4):
            fn()
        events[-1].record()
        events[-1].synchronize()
        repeats = max(
            1, min(128, round(4 * args.target_ms / max(0.001, events[0].elapsed_time(events[-1]))))
        )
    if graph:
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured, stream=torch.cuda.current_stream()):
            for _ in range(repeats):
                fn()
        captured.replay()

    def launch():
        if graph:
            captured.replay()
        else:
            for _ in range(repeats):
                fn()

    torch.cuda.synchronize()
    rows = []
    for role in orders(args.blocks, args.seed):
        t0 = time.perf_counter_ns()
        events[0].record()
        for mark in events[1:]:
            launch()
            mark.record()
        submit = time.perf_counter_ns() - t0
        events[-1].synchronize()
        wall = time.perf_counter_ns() - t0
        rows.append(
            dict(
                roles=role,
                ms=[a.elapsed_time(b) / repeats for a, b in zip(events, events[1:])],
                host_us=submit / (4000 * repeats),
                wall_us=wall / (4000 * repeats),
            )
        )
    emit(
        case=name,
        flops=flops,
        traffic=volume,
        graph=graph,
        repeats=repeats,
        warm=8,
        median_ms=statistics.median(t for row in rows for t in row["ms"]),
        samples=rows,
        **meta,
    )
