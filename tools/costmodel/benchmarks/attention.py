"""Sparse shared-KV attention controls. Report static compiler resource usage.

Every variant computes the same masked softmax attention. The disassembler
is optional. Static instruction counts are not dynamic transaction counts.
"""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import torch

from measure import experiment, emit, measure
from shapes import _attention


def resources(launch, offline=False):
    binary = launch.asm["cubin"]
    info = dict(sha256=hashlib.sha256(binary).hexdigest(), shared=launch.metadata.shared)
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


def offline(args):
    """Cross-compile the independent Triton probe with explicit pointer alignment."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", args.offline_arch, 32)
    signature = dict(
        q="*bf16",
        key="*bf16",
        idx="*i32",
        out="*bf16",
        S="constexpr",
        H="constexpr",
        D="constexpr",
        block="constexpr",
    )
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(4)}
    for dim in args.widths:
        for heads in args.heads:
            for tile in args.tiles:
                params = dict(S=args.slots, H=heads, D=dim, block=tile)
                src = ASTSource(_attention, signature, constexprs=params, attrs=attrs)
                options = dict(num_stages=1, num_warps=args.warps)
                obj = triton.compile(src, target=target, options=options)
                emit(
                    case="sparse.offline",
                    shape=params,
                    target=str(target),
                    options=options,
                    triton=triton.__version__,
                    compiler=resources(obj, offline=True),
                )


def run(args):
    rows = args.rows
    for dim in args.widths:
        bank = torch.randn((args.bank, dim), device="cuda", dtype=torch.bfloat16)
        for heads in args.heads:
            query = torch.randn((rows, heads, dim), device="cuda", dtype=torch.bfloat16)
            result = torch.empty_like(query)
            for pattern in args.patterns:
                slots = args.slots
                if pattern == "adjacent":
                    ids = (
                        torch.arange(rows, device="cuda")[:, None]
                        + torch.arange(slots, device="cuda")[None, :]
                    )
                else:
                    ids = torch.randint(args.bank, (rows, slots), device="cuda")
                ids = ids.int()
                subset = bank[ids[:4].long()].float()
                ref = torch.softmax(query[:4].float() @ subset.mT * dim**-0.5, dim=-1) @ subset
                for tile in args.tiles:
                    if slots % tile:
                        raise ValueError("slots must be a multiple of tile")
                    name = f"sparse.{pattern}.{heads}.{dim}.{tile}"

                    def launch():
                        return _attention[(rows,)](
                            query,
                            bank,
                            ids,
                            result,
                            slots,
                            heads,
                            dim,
                            tile,
                            num_warps=args.warps,
                            num_stages=1,
                        )

                    try:
                        compiled = launch()
                        metrics = resources(compiled)
                    except Exception as e:
                        emit(case=name, error=str(e)[:400])
                        continue
                    deviation = (result[:4].float() - ref).abs().max().item()
                    torch.testing.assert_close(result[:4].float(), ref, rtol=0.01, atol=0.005)
                    volume = rows * (4 * heads * dim + slots * (2 * dim + 4))
                    shape = dict(
                        rows=rows,
                        heads=heads,
                        slots=slots,
                        width=dim,
                        bank=args.bank,
                        tile=tile,
                        warps=args.warps,
                        pattern=pattern,
                    )
                    if args.compile_only:
                        emit(case=name, shape=shape, compiler=metrics, max_error=deviation)
                    else:
                        measure(
                            name,
                            launch,
                            args,
                            flops=4 * rows * heads * dim * slots,
                            volume=volume,
                            shape=shape,
                            compiler=metrics,
                            max_error=deviation,
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--offline-arch", type=int, help="compile cubins without CUDA execution, e.g. 90")
    p.add_argument("--target-ms", type=float, default=1)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--warps", type=int, default=8)
    p.add_argument("--rows", type=int, default=2048)
    p.add_argument("--bank", type=int, default=131072)
    p.add_argument("--slots", type=int, default=640)
    p.add_argument("--tiles", type=int, nargs="+", default=[32, 64])
    p.add_argument("--heads", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--widths", type=int, nargs="+", default=[128, 256, 512])
    p.add_argument("--patterns", choices=["adjacent", "random"], nargs="+", default=["adjacent", "random"])
    args = p.parse_args()
    if args.bank < args.rows + args.slots - 1:
        p.error("bank is too small for adjacent windows")
    if args.offline_arch:
        offline(args)
    else:
        with experiment(args), torch.no_grad():
            run(args)
