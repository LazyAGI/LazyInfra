"""Measure sustained CUDA, tensor, copy and launch limits on idle GPUs."""

import argparse

import torch
import triton
import triton.language as tl

from measure import emit, event, experiment, measure, sync, telemetry


@triton.jit
def _touch(x, y, z, mode: tl.constexpr, block: tl.constexpr):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    if mode == "write":
        tl.store(y + idx, 1.0)
    elif mode == "read":
        # One checksum per CTA keeps the reads from being optimized out.
        tl.store(z + tl.program_id(0), tl.sum(tl.load(x + idx), 0))
    elif mode == "mixed":
        tl.store(y + idx, tl.load(x + idx) + tl.load(z + idx))
    elif mode == "cache":
        tl.store(y + idx, tl.load(x + idx, cache_modifier=".cg"), cache_modifier=".cg")
    else:
        tl.store(y + idx, tl.load(x + idx))


@triton.jit
def _null():
    return


def arithmetic(args):
    for fmt in ("bf16", "fp16", "fp32", "tf32", "fp8"):
        torch.backends.cuda.matmul.allow_tf32 = fmt == "tf32"
        n = 4096 if fmt == "fp32" else 8192
        dtype = dict(
            fp16=torch.float16,
            bf16=torch.bfloat16,
            tf32=torch.float32,
            fp32=torch.float32,
            fp8=torch.float8_e4m3fn,
        )[fmt]
        a = torch.randn(n, n, device="cuda").to(dtype)
        b = torch.randn(n, n, device="cuda").to(dtype).T
        c = torch.empty_like(a, dtype=torch.bfloat16 if fmt == "fp8" else dtype)
        scale = torch.ones((), device="cuda")

        def mm():
            if fmt == "fp8":
                return torch._scaled_mm(a, b, scale, scale, out_dtype=c.dtype, use_fast_accum=False)
            return torch.mm(a, b, out=c)

        try:
            value = mm()
            sample = value[:8, :8].float()
            ref = a[:8].float().double() @ b[:, :8].float().double()
            error = float((sample - ref).norm() / ref.norm())
            if error > 0.02 or not torch.isfinite(sample).all():
                raise ArithmeticError(f"matrix check failed {error}")
            # Thermal conditioning. All ranks use the same number of launches.
            sync()
            for _ in range(500 if fmt != "fp32" else 250):
                mm()
            sync()
            measure(
                "square." + fmt,
                mm,
                args,
                flops=2 * n**3,
                volume=n * n * (2 * a.element_size() + c.element_size()),
                fmt=fmt,
                shape=[n, n, n],
                relative_error=error,
                repeats=8,
                telemetry=telemetry(),
            )
        except (RuntimeError, TypeError) as exc:
            emit(case="square." + fmt, error=str(exc))
        sync()
    torch.backends.cuda.matmul.allow_tf32 = False


def memory(args):
    for mode in ("read", "write", "copy", "mixed", "cache"):
        for mib in (
            [1, 2, 4, 8, 12, 16, 20, 22, 24, 25, 26, 28, 32, 48, 64, 128, 256] if mode == "cache" else [512]
        ):
            n = mib * 2**18
            x = torch.randn(n, device="cuda")
            y = torch.empty_like(x)
            z = torch.randn_like(x)
            block = 1024

            def touch():
                _touch[(n // block,)](x, y, z, mode, block, num_warps=4)

            touch()
            if mode == "read":
                torch.testing.assert_close(
                    z[:8], x[: 8 * block].reshape(8, block).sum(-1), atol=0.001, rtol=0.001
                )
            else:
                expected = {"mixed": x[:32] + z[:32], "write": torch.ones_like(y[:32])}.get(mode, x[:32])
                torch.testing.assert_close(y[:32], expected)
            v = dict(read=n + n // block, write=n, copy=2 * n, mixed=3 * n, cache=2 * n)[mode]
            sync()
            measure(
                f"{mode}.{mib}",
                touch,
                args,
                volume=v * 4,
                working_set=v * 4,
                mode=mode,
                ctas=n // block,
                repeats=max(2, min(128, 2048 // mib)),
            )


def transfer(args):
    for pinned in (True, False):
        for mib in (0.00390625, 0.25, 4, 64, 256):
            n = int(mib * 2**18)
            h = torch.randn(n, pin_memory=pinned)
            d = torch.zeros_like(h, device="cuda")
            for kind, dst, src in (("h2d", d, h), ("d2h", h, d)):
                sync()
                measure(
                    f"{kind}.{'pinned' if pinned else 'pageable'}.{mib}",
                    lambda: dst.copy_(src, non_blocking=True),
                    args,
                    volume=4 * n,
                    graph=False,
                    pinned=pinned,
                    direction=kind,
                    repeats=max(1, min(64, int(8 / mib))),
                )
                torch.cuda.synchronize()
                torch.testing.assert_close(h[:128], d[:128].cpu())


def launch(args):
    for use_graph in (False, True):
        measure(
            "empty.graph" if use_graph else "empty.eager",
            lambda: _null[(1,)](num_warps=1),
            args,
            graph=use_graph,
            repeats=256,
        )
    marker = event()
    measure("event.record", marker.record, args, graph=False, repeats=256)
    other = torch.cuda.Stream()

    def handoff():
        marker.record()
        other.wait_event(marker)
        marker.record(other)
        torch.cuda.current_stream().wait_event(marker)

    measure("event.roundtrip", handoff, args, graph=False, repeats=128)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--target-ms", type=float, default=3.0)
    p.add_argument("--suite", nargs="+", default=["arithmetic", "memory", "transfer", "launch"])
    args = p.parse_args()
    with experiment(args):
        for suite in args.suite:
            dict(arithmetic=arithmetic, memory=memory, transfer=transfer, launch=launch)[suite](args)
