"""Compare cold and thermally steady CUDA math under continuous load.

Use independent GPUs on a single host. Pure compute and compute/copy alternation
are separate runs. Each sample includes the observed clock, power and temperature.
"""

import argparse
import time

import torch

from measure import emit, event, experiment, orders, sync, telemetry


def load(args, fmt, alternate):
    n = 8192 if fmt == "bf16" else 4096
    dtype = getattr(torch, "bfloat16" if fmt == "bf16" else "float32")
    a, b, c = [torch.randn(n, n, device="cuda", dtype=dtype) for _ in range(3)]
    source = torch.randn(2**27, device="cuda")
    result = torch.empty_like(source)
    torch.backends.cuda.matmul.allow_tf32 = False

    def launch():
        torch.mm(a, b.T, out=c)
        if alternate:
            result.copy_(source, non_blocking=True)

    for _ in range(4):
        launch()
    sync()
    repeats = 16 if fmt == "bf16" else 8
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
        for _ in range(repeats):
            launch()
    capture.replay()
    sync()
    torch.testing.assert_close(c[:2, :2].double(), a[:2].double() @ b[:2].T.double(), rtol=0.01, atol=0.01)
    if alternate:
        torch.testing.assert_close(result[:32], source[:32])
    groups = orders(args.blocks, args.seed)
    times = [event() for _ in range(5)]
    for marker in times:
        marker.record()
    sync()
    samples = []
    for block, flags in enumerate(groups):
        # Telemetry is read between blocks. No management call enters the CUDA interval.
        times[0].record()
        for stamp in times[1:]:
            capture.replay()
            stamp.record()
        times[-1].synchronize()
        samples.append(
            dict(
                roles=flags,
                ms=[x.elapsed_time(y) / repeats for x, y in zip(times, times[1:])],
                status=telemetry() if block % 4 == 0 else None,
                host=time.monotonic_ns(),
            )
        )
    sync()
    emit(
        case=f"{fmt}.{'mixed' if alternate else 'pure'}",
        warm=4,
        repeats=repeats,
        flops=2 * n**3,
        traffic=3 * n * n * c.element_size() + int(alternate) * 2**30,
        shape=[n, n, n],
        fmt=fmt,
        samples=samples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    with experiment(args), torch.no_grad():
        for fmt in ("bf16", "fp32"):
            for alternate in (False, True):
                load(args, fmt, alternate)
