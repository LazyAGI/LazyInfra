"""Isolate shared-bin concentration from dependent global loads.

The CUDA experiment keeps grid, stride and total requested bytes fixed
for each alphabet sweep. A second experiment times stock BF16 TopK and
int64 sorting independently, with and without a causal sentinel.
"""

import argparse
import ctypes
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

from measure import emit, experiment, measure


def build(directory, arch):
    compiler = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    source = Path(__file__).with_suffix(".cu")
    path = Path(directory) / "histogram.so"
    command = [
        compiler,
        str(source),
        "-arch=sm_" + arch,
        "--shared",
        "-Xcompiler=-fPIC",
        "-O3",
        "-std=c++17",
        "-Xptxas=-v",
        "-o",
        str(path),
    ]
    p = subprocess.run(command, capture_output=True, text=True, timeout=90)
    emit(
        compiler=command,
        source=hashlib.sha256(source.read_bytes()).hexdigest(),
        arch=arch,
        ptxas=p.stderr,
        result=p.returncode,
    )
    p.check_returncode()
    lib = ctypes.CDLL(str(path))
    fn = lib.launch
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    lib.read_grid.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.read_grid.restype = ctypes.c_int
    return lib


def load_width(fn, args, occupancy, steps=2048):
    grid = torch.cuda.get_device_properties(0).multi_processor_count * occupancy
    y = torch.empty((grid, 128), dtype=torch.int32, device="cuda")
    lanes = torch.arange(32, device="cuda", dtype=torch.int32)
    for words in (1, 2, 4):
        patterns = {}
        for addresses in (1, 2, 4, 8, 16, 32):
            shift = 6 - addresses.bit_length() if args.grouped else 0
            patterns[str(addresses)] = (lanes >> shift) % addresses * words
        if args.fragments:
            # Orthogonal 4 x 8 warp fragments, 16-byte pitch. Test both
            # widths on the same lane offsets and include a private control.
            patterns = {
                "row": (lanes >> 1 & 3) * 4,
                "column": (lanes & 1) * 4 | (lanes & 24),
                "private": lanes * words,
            }
        for pattern, offsets in patterns.items():
            if not torch.all((offsets >= 0) & (offsets <= 128 - words) & (offsets % words == 0)):
                raise ValueError("misaligned or out-of-range warp offsets")

            def run():
                code = fn(
                    y.data_ptr(),
                    grid,
                    steps,
                    offsets.data_ptr(),
                    words,
                    torch.cuda.current_stream().cuda_stream,
                )
                if code:
                    raise RuntimeError(f"cudaError {code}")

            run()
            total = offsets.repeat(4) * words + words * (words + 1) // 2
            if not torch.all(y == total):
                raise ArithmeticError("unexpected broadcast values")
            measure(
                f"shared.read.{occupancy}.{words}.{pattern}",
                run,
                args,
                volume=y.numel() * 4,
                shape=[grid, 128, steps],
                words=words,
                addresses=len(set(offsets.tolist())),
                offsets=offsets.tolist(),
                shared_bytes=y.numel() * 4 * words * steps,
            )


def dependent(fn, args, grid, steps=64):
    counts = torch.empty((grid, 256), device="cuda", dtype=torch.int32)
    shape = (grid, steps, 256)
    for bins in (1, 2, 16, 256):
        x = torch.randint(0, bins, shape, dtype=torch.int16, device="cuda")
        expected = torch.stack([torch.bincount(row.long().flatten(), minlength=256) for row in x[:4]])
        for ilp in (1, 4, 8):

            def run():
                code = fn(
                    x.data_ptr(),
                    counts.data_ptr(),
                    grid,
                    steps,
                    ilp,
                    torch.cuda.current_stream().cuda_stream,
                )
                if code:
                    raise RuntimeError(f"cudaError {code}")

            run()
            if not torch.equal(counts[:4], expected) or not torch.all(counts.sum(1) == steps * 256):
                raise ArithmeticError("histogram lost updates")
            measure(
                f"shared.{grid}.{bins}.{ilp}",
                run,
                args,
                volume=2 * x.numel() + 4 * counts.numel(),
                shape=shape,
                bins=bins,
                ilp=ilp,
                increments=x.numel(),
            )


def topk(args, rows, width, k=512):
    col = torch.arange(width, device="cuda")
    limits = (torch.arange(rows, device="cuda") + 1) * width // rows
    x = torch.randn((rows, width), dtype=torch.bfloat16, device="cuda")
    for causal in (False, True):
        if causal:
            x.masked_fill_(col[None, :] >= limits[:, None], -torch.inf)
        shape = [rows, width, k]
        name = f"{rows}.{width}.{k}.{int(causal)}"

        def select():
            return x.topk(k, dim=1, sorted=False).indices

        chosen = select()

        def sort():
            return chosen.sort(-1).values

        def complete():
            ix = select().sort(-1).values
            return torch.where(torch.isfinite(x.gather(-1, ix)), ix, -1)

        if causal and not torch.equal((complete() >= 0).sum(1), limits.clamp_max(k)):
            raise ArithmeticError("unexpected number of causal winners")
        for stage, fn in (("select", select), ("order", sort), ("complete", complete)):
            measure(stage + "." + name, fn, args, shape=shape, causal=causal, stage=stage)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--blocks", type=int, default=40)
    parser.add_argument("--target-ms", type=float, default=0.75)
    parser.add_argument("--compile-arch", help="compile only, e.g. 90")
    parser.add_argument("--suite", choices=("histogram", "reads"), default="histogram")
    parser.add_argument("--grouped", action="store_true", help="broadcast to contiguous lanes in a warp")
    parser.add_argument("--fragments", action="store_true", help="test orthogonal warp fragments")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        if args.compile_arch:
            build(directory, args.compile_arch)
            return
        with experiment(args):
            lib = build(directory, "%d%d" % torch.cuda.get_device_capability())
            if args.suite == "reads":
                for count in (1, 4, 16):
                    load_width(lib.read_grid, args, count)
                return
            for count in (256, 1024, 8192):
                dependent(lib.launch, args, count)
            for width in (2048, 16384, 32768, 65536, 131072):
                topk(args, 2048, width)


if __name__ == "__main__":
    main()
