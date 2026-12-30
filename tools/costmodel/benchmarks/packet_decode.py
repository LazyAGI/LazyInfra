"""Isolate a released FP4 expert packet decoder on synthetic owner shards.

Add the directory containing packed_fp4_mma_operands.py and
packed_release_expert_wire.py to PYTHONPATH. The shape specifies the owner
count, experts per rank, hidden width and intermediate width. Each run
checks a sample of the native BF16 and canonical FP4 representations.
"""

import argparse
from math import prod

import torch
import triton
from measure import emit, experiment, measure, resources


def banks(options):
    owners, experts, hidden, intermediate = options.shape
    if min(options.shape) < 1 or hidden % (32 * owners) or intermediate % 32:
        raise ValueError("equal shards and complete groups of 32 required")
    shapes = [
        (1, hidden // owners, 2 * intermediate),
        (2, intermediate, hidden // owners),
    ]
    total = experts * sum(k * n for _, k, n in shapes)
    start = 0
    for axis, k, n in shapes:
        count = experts * k * n
        full_k = k * owners if axis == 1 else k
        full_n = n * owners if axis == 2 else n
        yield {
            "OWNER_BYTES": total * 17 // 32,
            "OWNER_ELEMENTS": total,
            "E": experts,
            "K": k,
            "N": n,
            "FULL_K": full_k,
            "FULL_N": full_n,
            "AXIS": axis,
            "CODES": start * 17 // 32,
            "SCALES": start * 17 // 32 + count // 2,
            "START": start,
            "BN": 64,
            "BK": 64,
        }
        start += count


def offline(args):
    from packed_fp4_mma_operands import _matrix
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    for spec in banks(args):
        for native in (False, True):
            params = dict(spec, WRITE_NATIVE=native)
            sig = {"P": "*u8", "Q": "*u8", "S": "*u8", "Y": "*bf16"}
            sig.update(dict.fromkeys(params, "constexpr"))
            source = ASTSource(
                _matrix,
                signature=sig,
                constexprs=params,
                attrs={(i,): [["tt.divisibility", 16]] for i in range(4)},
            )
            target = GPUTarget("cuda", args.offline_arch, 32)
            binary = triton.compile(
                source,
                target=target,
                options={"num_warps": 4, "enable_fp_fusion": False},
            )
            emit(
                spec=params,
                target=str(target),
                triton=triton.__version__,
                compiler=resources(binary, offline=True),
            )


def check(packet, native, pairs, scales, spec):
    owners = packet.size(0)
    e, k, n = spec["E"], spec["K"], spec["N"]
    code_offset = spec["CODES"]
    data = packet[:, code_offset : spec["SCALES"]].view(owners, e, n, k // 2)
    start = spec["START"]
    if native is not None:
        values = native[:, start : start + e * k * n].view(owners, e, k, n)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    for owner in (0, owners - 1):
        for expert, row, col in ((0, 0, 0), (e - 1, n - 1, k - 32)):
            packed = data[owner, expert, row, col // 2 : col // 2 + 16].cpu()
            level = torch.stack([packed & 15, packed >> 4], dim=1).flatten()
            expected = lut[(level & 7).long()] * torch.where(level < 8, 1, -1)
            if native is not None:
                torch.testing.assert_close(
                    values[owner, expert, col : col + 32, row].cpu().float(), expected
                )
            if pairs is None:
                continue
            r = row + int(spec["AXIS"] == 2) * owner * n
            offset = col + int(spec["AXIS"] == 1) * owner * k
            converted = pairs[expert, r, offset // 2 : offset // 2 + 16].cpu()
            block = offset // 32
            scale = int(
                scales[expert, r // 128, block // 4, r % 32, r % 128 // 32, block % 4]
            )
            adjusted = torch.stack([converted & 15, converted >> 4], dim=1).flatten()
            recovered = (
                lut[(adjusted & 7).long()]
                * torch.where(adjusted < 8, 1, -1)
                * (2.0 ** (scale - 127))
            )
            torch.testing.assert_close(recovered, expected)


def run(args):
    owners = args.shape[0]
    first, second = banks(args)
    packet = torch.randint(
        0, 256, (owners, first["OWNER_BYTES"]), dtype=torch.uint8, device="cuda"
    )
    output = torch.empty(
        (owners, first["OWNER_ELEMENTS"]), dtype=torch.bfloat16, device="cuda"
    )
    for spec in (first, second):
        measure_bank(args, spec, packet, output)


def measure_bank(args, spec, packet, output):
    from packed_fp4_mma_operands import _matrix
    from packed_release_expert_wire import _unpack_native_tiles

    owners = args.shape[0]
    e, k, n = spec["E"], spec["K"], spec["N"]
    full_k, full_n = spec["FULL_K"], spec["FULL_N"]
    pairs = torch.empty((e, full_n, full_k // 2), dtype=torch.uint8, device="cuda")
    scales = torch.zeros(
        (e, triton.cdiv(full_n, 128), triton.cdiv(full_k, 128), 32, 4, 4),
        dtype=torch.uint8,
        device="cuda",
    )
    bn, bk = spec["BN"], spec["BK"]
    grid = (triton.cdiv(n, bn), triton.cdiv(k, bk), e * owners)
    elements = owners * e * k * n
    at = spec["SCALES"]
    packet[:, at : at + e * k * n // 32].fill_(127)

    def decode(native):
        return _matrix[grid](
            packet,
            pairs,
            scales,
            output,
            **spec,
            WRITE_NATIVE=native,
            num_warps=4,
            enable_fp_fusion=False,
        )

    def expand():
        return _unpack_native_tiles[grid](
            packet,
            output,
            spec["OWNER_BYTES"],
            spec["OWNER_ELEMENTS"],
            e,
            k,
            n,
            spec["CODES"],
            at,
            spec["START"],
            bn,
            bk,
            num_warps=4,
            enable_fp_fusion=False,
        )

    tag = "decode.axis" + str(spec["AXIS"])
    # Throughput cases exclude scale initialization, measured separately.
    compressed = elements * 17 // 32
    cases = [
        ("canonical", lambda: decode(False), 2 * compressed),
        ("native", expand, compressed + 2 * elements),
        ("joint", lambda: decode(True), 2 * compressed + 2 * elements),
    ]
    for kind, fn, volume in cases:
        # Clear stale results outside the timed region. Validate only the
        # representations produced by this particular kernel.
        if kind != "canonical":
            output.fill_(float("nan"))
        if kind != "native":
            pairs.zero_()
            scales.zero_()
        kernel = fn()
        check(
            packet,
            None if kind == "canonical" else output,
            None if kind == "native" else pairs,
            scales,
            spec,
        )
        measure(
            tag + "." + kind,
            fn,
            args,
            volume=volume,
            shape=args.shape,
            compiler=resources(kernel),
        )
    emit(
        verified=tag,
        grid=grid,
        spec=spec,
        logical=elements,
        issued=prod(grid) * bn * bk,
        triton=triton.__version__,
    )
    measure(tag + ".clear", scales.zero_, args, volume=scales.numel(), shape=args.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape",
        type=int,
        nargs=4,
        required=True,
        metavar=("OWNERS", "EXPERTS", "HIDDEN", "INTERMEDIATE"),
    )
    parser.add_argument("--seed", type=int, default=48)
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--target-ms", type=float, default=4)
    parser.add_argument("--offline-arch", type=int)
    args = parser.parse_args()
    if args.offline_arch:
        offline(args)
    else:
        with experiment(args):
            run(args)
