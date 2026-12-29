"""Benchmark a local MCore Bridge block-sparse attention implementation.

The source directory (--modules) must contain the three standalone Triton
files used by the training build. The probe uses synthetic documents. Its
small case compares the result and all three gradients with dense FP32.
"""

import argparse
import hashlib
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import torch

from measure import emit, experiment, measure


def implementation(path, layout):
    # Load just the supplied standalone modules. No trainer, checkpoints
    # or process groups are needed for this operator.
    root = Path(path).resolve()
    common_package = "mcore_bridge.model.modules"
    package = "mcore_bridge.model.pt4.modules" if layout == "packed" else common_package
    kernel_root = root.parent / "pt4" / "modules" if layout == "packed" else root
    for name in ("mcore_bridge", "mcore_bridge.model", common_package, "mcore_bridge.model.pt4", package):
        module = ModuleType(name)
        module.__path__ = [str(kernel_root if name == package else root)]
        sys.modules[name] = module
    sources = {}
    for stem in ("mot_recompute_contracts", "mot_sparse_common", "mot_block_sparse_attention"):
        src = (root if stem == "mot_sparse_common" else kernel_root) / (stem + ".py")
        sources[stem] = hashlib.sha256(src.read_bytes()).hexdigest()
    module = importlib.import_module(package + ".mot_block_sparse_attention")
    common = importlib.import_module(common_package + ".mot_sparse_common")
    emit(implementation=sources, triton=module.triton.__version__)
    return module, common


def topology(common, shape, gen, tile):
    length, documents, _, _, _ = shape
    span = length // documents
    if length % documents or length % tile or gen >= span - 3:
        raise ValueError("need whole equally sized documents in a tiled sequence")
    # Build a dense predicate inside one document, then independently
    # reduce it to tile coverage after the generated-first permutation.
    idx = np.arange(span)
    image = (idx >= span - gen - 3) & (idx < span - 3)
    causal = idx[:, None] >= idx[None, :]
    valid = (causal & ~image[None, :]) | (image[:, None] & image[None, :])
    doc = np.repeat(np.arange(documents), span)
    pos = np.tile(idx, documents)
    flags = np.tile(image, documents)
    order = np.argsort(~flags, kind="stable")
    inverse = np.argsort(order).reshape(documents, span)
    q, k = np.where(valid)
    count = length // tile
    occupied = np.zeros((count, count), dtype=np.int64)
    for sequence in inverse:
        cells = (sequence[q] // tile) * count + (sequence[k] // tile)
        occupied += np.bincount(cells, minlength=count * count).reshape(count, count)
    mask = SimpleNamespace(BLOCK_SIZE=(tile, tile))

    def tensor(values, dtype=torch.int32):
        return torch.as_tensor(np.ascontiguousarray(values), device="cuda", dtype=dtype)

    for prefix, grid in (("kv", occupied), ("q", occupied.T)):
        for extra, used in (("", (grid > 0) & (grid < tile * tile)), ("full_", grid == tile * tile)):
            stem = extra + prefix
            setattr(mask, stem + "_num_blocks", tensor(used.sum(axis=-1))[None, None])
            setattr(mask, stem + "_indices", tensor(np.argsort(~used, kind="stable"))[None, None])
    gen_flag = tensor(flags[order], torch.bool)
    ids = tensor(doc[order])
    common.attach_mot_block_mask_metadata(
        mask,
        ids,
        2 * ids + gen_flag.int(),
        gen_flag,
        gen_flag,
        tensor(pos[order]),
        torch.zeros_like(gen_flag),
    )
    control = None
    if length <= 1024:
        control = torch.zeros((length, length), device="cuda", dtype=torch.bool)
        for sequence in inverse:
            control[tensor(sequence[q]), tensor(sequence[k])] = True
    return (
        mask,
        control,
        dict(
            visible=int(occupied.sum()),
            issued=int(np.count_nonzero(occupied)) * tile**2,
            full=int((occupied == tile * tile).sum()),
            max_row=int((occupied > 0).sum(1).max()),
            max_column=int((occupied > 0).sum(0).max()),
        ),
    )


def isolated(args, module, forward, backward, geometry):
    """Repeat a single Triton call with all operands held live, outside autograd."""
    kernels = {
        "forward": "fwd",
        "delta": "bwd_preprocess",
        "dq": "bwd_dq",
        "dkdv": "bwd_dkdv",
        "reduce": "bwd_dkdv_reduce",
    }
    products = dict(forward=2, dq=3, dkdv=4)
    shape = geometry["shape"]
    length, docs, heads, groups, width = shape
    for phase, suffix in kernels.items():
        kernel = getattr(module, "_mot_sparse_attn_" + suffix + "_kernel")
        original = kernel.run
        calls = []

        def record(*values, **options):
            compiled = original(*values, **options)
            calls.append((compiled, values, options))
            return compiled

        kernel.run = record
        try:
            if phase == "forward":
                forward()
            else:
                backward()
        finally:
            kernel.run = original
        ((compiled, values, options),) = calls
        metadata = compiled.metadata
        details = dict(
            grid=options["grid"],
            shared=metadata.shared,
            warps=metadata.num_warps,
            registers=compiled.n_regs,
            spills=compiled.n_spills,
            sha256=hashlib.sha256(compiled.asm["cubin"]).hexdigest(),
        )
        if args.inspect:
            from instructions import inspect
            import tempfile
            import subprocess

            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "kernel.cubin"
                path.write_bytes(compiled.asm["cubin"])
                raw = subprocess.check_output([args.cuobjdump, "-sass", str(path)], text=True, timeout=15)
                emit(
                    case="instructions",
                    phase=phase,
                    compiler=details,
                    **geometry,
                    **inspect(raw.splitlines()),
                )
            continue

        def invoke():
            original(*values, **options)

        if phase in products:
            flops = 2 * products[phase] * width * geometry["issued"] * heads
        elif phase == "delta":
            flops = length * heads * (2 * width - 1)
        else:
            flops = 2 * length * (heads - groups) * width
        measure(
            f"single.{phase}.{length}.{docs}.{heads}",
            invoke,
            args,
            flops=flops,
            phase=phase,
            compiler=details,
            **geometry,
        )


def run(args, module, common, shape, generated, check_only=False):
    length, docs, heads, groups, width = shape
    tile = common.mot_attention_block_size()
    mask, control, info = topology(common, shape, generated, tile)

    def matrix(count):
        return torch.randn(
            (1, count, length, width), device="cuda", dtype=torch.bfloat16, requires_grad=True
        )

    q, k, v = matrix(heads), matrix(groups), matrix(groups)
    dout = torch.randn_like(q)

    def forward():
        return module.mot_block_sparse_attention(q, k, v, mask, enable_gqa=heads != groups)

    out = forward()

    def backward():
        return torch.autograd.grad(out, (q, k, v), dout, retain_graph=True)

    actual = backward()
    if control is not None:
        qref, kref, vref = (x.detach().float().requires_grad_() for x in (q, k, v))
        key, value = (x.repeat_interleave(heads // groups, dim=1) for x in (kref, vref))
        score = qref @ key.transpose(-2, -1) / (width**0.5)
        expected = torch.softmax(score.masked_fill(~control, -torch.inf), dim=-1) @ value
        grads = torch.autograd.grad(expected, (qref, kref, vref), dout.float())
        errors = []
        for ref, got in zip((expected, *grads), (out, *actual)):
            err = (ref - got.float()).norm() / ref.norm()
            errors.append(float(err.detach().cpu()))
        emit(relative=errors, shape=shape)
        if not max(errors) < 0.025:
            raise ArithmeticError("unexpected sparse attention result")
    if check_only:
        return
    if args.single or args.inspect:
        isolated(args, module, forward, backward, dict(shape=shape, generated=generated, tile=tile, **info))
        return
    for tag, fn, products in (("forward", forward, 2), ("backward", backward, 7)):
        work = 2 * products * info["issued"] * heads * width
        measure(
            f"blocks.{tag}.{length}.{docs}.{heads}",
            fn,
            args,
            flops=work,
            shape=shape,
            generated=generated,
            phase=tag,
            tile=tile,
            **info,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules", required=True)
    parser.add_argument("--layout", choices=("packed", "paired"), default="packed")
    parser.add_argument("--length", type=int, default=16384)
    parser.add_argument("--docs", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--heads", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--ratio", type=int, default=4)
    parser.add_argument("--generated", type=int, default=144)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--single", action="store_true", help="time independent stages")
    parser.add_argument("--inspect", action="store_true", help="collect compiler metadata without timing")
    parser.add_argument("--cuobjdump", default="/usr/local/cuda/bin/cuobjdump")
    parser.add_argument("--blocks", type=int, default=40)
    parser.add_argument("--target-ms", type=float, default=2)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    with experiment(args):
        module, common = implementation(args.modules, args.layout)
        run(args, module, common, [512, 2, args.ratio, 1, args.width], 96, True)
        for heads in args.heads:
            for docs in args.docs:
                if heads % args.ratio:
                    parser.error("invalid head ratio")
                run(
                    args,
                    module,
                    common,
                    [args.length, docs, heads, heads // args.ratio, args.width],
                    args.generated,
                )
