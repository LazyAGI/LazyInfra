"""Measure within-burst throughput under two controlled launch histories.

Run separately with --telemetry to collect clock samples. Their timestamps
are host receipt times, not a synchronized GPU counter trace.
"""

import argparse
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from itertools import pairwise

import torch
from measure import emit, event, experiment, orders, rank, sync


@contextmanager
def observe(enabled):
    if not enabled:
        yield
        return
    device = os.environ.get("CUDA_VISIBLE_DEVICES")
    target = device.split(",")[rank()] if device else str(rank())
    fields = [
        "clocks.sm",
        "clocks.mem",
        "power.draw",
        "temperature.gpu",
        "utilization.gpu",
    ]
    samples = []
    with subprocess.Popen(
        [
            "nvidia-smi",
            "-i",
            target,
            "--query-gpu=" + ",".join(fields),
            "--format=csv,noheader,nounits",
            "-lms",
            "25",
        ],
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    ) as proc:

        def collect():
            for line in proc.stdout:
                received = time.monotonic_ns()
                values = line.strip().split(", ")
                if len(values) == len(fields):
                    samples.append([received, *values])

        worker = threading.Thread(target=collect)
        worker.start()
        try:
            yield
        finally:
            proc.terminate()
            worker.join(timeout=3)
            if worker.is_alive():
                proc.kill()
                worker.join()
            emit(fields=["received_ns", *fields], readings=samples)


def run(args):
    x = torch.randn(args.rows, args.width, device="cuda", dtype=torch.float32)
    weight = torch.randn(args.columns, args.width, device="cuda", dtype=x.dtype)
    out = torch.empty(args.rows, args.columns, device="cuda", dtype=x.dtype)

    def multiply():
        torch.mm(x, weight.T, out=out)

    marks = [event() for _ in range(args.length + 1)]
    for _ in range(args.warmup):
        multiply()
    for mark in marks:
        mark.record()
    marks[-1].synchronize()
    reference = x[:4].cpu().double() @ weight[:4].cpu().double().T
    error = (out[:4, :4].cpu().double() - reference).abs().max().item()
    torch.testing.assert_close(
        out[:4, :4].cpu().double(), reference, rtol=1e-4, atol=1e-3
    )
    emit(
        verified=True,
        max_abs_error=error,
        flops=2 * args.rows * args.columns * args.width,
    )
    with observe(args.telemetry):
        for block, order in enumerate(orders(args.blocks, args.seed)):
            for index, prime in enumerate(order):
                sync()
                if prime:
                    for _ in range(args.warmup):
                        multiply()
                    torch.cuda.synchronize()
                else:
                    time.sleep(args.idle_ms / 1000)
                start = time.monotonic_ns()
                marks[0].record()
                for mark in marks[1:]:
                    multiply()
                    mark.record()
                sent = time.monotonic_ns()
                marks[-1].synchronize()
                end = time.monotonic_ns()
                emit(
                    block=block,
                    index=index,
                    prime=prime,
                    start_ns=start,
                    sent_ns=sent,
                    end_ns=end,
                    ms=[a.elapsed_time(b) for a, b in pairwise(marks)],
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--columns", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--idle-ms", type=int, default=300)
    parser.add_argument("--seed", type=int, default=8533)
    parser.add_argument("--telemetry", action="store_true")
    options = parser.parse_args()
    if (
        min(
            options.rows,
            options.width,
            options.columns,
            options.length,
            options.warmup,
            options.idle_ms,
        )
        < 1
    ):
        parser.error("positive sizes and history lengths required")
    with experiment(options):
        run(options)
