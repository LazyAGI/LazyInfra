"""Bound one SM by explicit warp issue delays and aggregate scheduler capacity."""

import argparse
import ctypes
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import torch

from instructions import inspect
from measure import emit, experiment, measure


def build(directory):
    arch = "".join(map(str, torch.cuda.get_device_capability()))
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    dump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    source = Path(__file__).with_suffix(".cu")
    binary = Path(directory) / "clock.so"
    command = [
        nvcc,
        str(source),
        "-arch=sm_" + arch,
        "--shared",
        "-Xcompiler=-fPIC",
        "-O3",
        "-std=c++17",
        "-Xptxas=-v",
        "-o",
        str(binary),
    ]
    compiler = subprocess.run(command, text=True, capture_output=True, timeout=90)
    emit(
        arch=arch,
        source=hashlib.sha256(source.read_bytes()).hexdigest(),
        command=command,
        ptxas=compiler.stderr,
    )
    compiler.check_returncode()
    listing = subprocess.check_output([dump, "-sass", str(binary)], text=True, timeout=25)
    functions = re.split(r"\s+Function\s*:\s+(\S+)", listing)
    for name, body in zip(functions[1::2], functions[2::2]):
        if "chains" in name:
            emit(symbol=name, **inspect(body.splitlines()))
    lib = ctypes.CDLL(str(binary))
    pointer = ctypes.c_void_p
    lib.run.argtypes = [pointer, pointer, *([ctypes.c_int] * 4), pointer]
    lib.run.restype = ctypes.c_int
    return lib


def sample(lib, args, chains, per_sm):
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    blocks = sms * per_sm
    out = torch.empty(blocks * args.threads, device="cuda")
    cycles = torch.empty(out.numel() // 32, device="cuda", dtype=torch.int64)

    def launch():
        err = lib.run(
            out.data_ptr(),
            cycles.data_ptr(),
            blocks,
            args.threads,
            args.steps,
            chains,
            torch.cuda.current_stream().cuda_stream,
        )
        if err:
            raise RuntimeError(err)

    shape = (blocks, args.threads, args.steps, chains)
    for _ in range(12):
        launch()
    if not torch.all(out == args.steps * 64 + chains * (chains - 1) // 2):
        raise ArithmeticError("FFMA count mismatch")
    samples = []
    for _ in range(24):
        launch()
        values = cycles.cpu()
        samples.append([int(values.min()), int(values.median()), int(values.max())])
    emit(shape=shape, cycle_samples=samples)
    measure(
        f"clock.{per_sm}.{args.threads}.{chains}",
        launch,
        args,
        shape=shape,
        flops=2 * out.numel() * args.steps * 64,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--threads", type=int, choices=(64, 128, 256), default=128)
    parser.add_argument("--blocks", type=int, default=40)
    parser.add_argument("--target-ms", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=17)
    opts = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder, experiment(opts):
        library = build(folder)
        for chains in (1, 2, 4, 8):
            for n in (1, 2, 4, 8):
                sample(library, opts, chains, n)
