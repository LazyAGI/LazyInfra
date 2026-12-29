"""Measure host launch back-pressure with and without an outstanding GPU delay.

One process per idle device. The barrier event prevents the queued kernels
from draining early. The returned-call count is a lower bound on queue size.
A lower bound ending at --launches is right-censored.
"""

import argparse
import os
from time import perf_counter_ns

import torch

from measure import emit, event, experiment, orders


def batch(streams, start, gate, end, cycles, count):
    start.record()
    if cycles:
        torch.cuda._sleep(cycles)
    gate.record()
    for stream in streams:
        stream.wait_event(gate)
    issued = []
    # Measure each launch into a single stream first. Switching streams in
    # Python has a measurable cost which is included in the matched control.
    if len(streams) == 1:
        with torch.cuda.stream(streams[0]):
            origin = perf_counter_ns()
            for _ in range(count):
                torch.cuda._sleep(1)
                issued.append(perf_counter_ns() - origin)
    else:
        origin = perf_counter_ns()
        for i in range(count):
            with torch.cuda.stream(streams[i % len(streams)]):
                torch.cuda._sleep(1)
                issued.append(perf_counter_ns() - origin)
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    end.record()
    end.synchronize()
    delay = start.elapsed_time(gate)
    return dict(cycles=cycles, delay_ms=delay, device_ms=gate.elapsed_time(end), cpu_ns=issued)


def concurrent(streams, cycles, order, delimit):
    """Compare independent one-CTA launches with a serial stream control.

    Test both an uninterrupted sequence and one where timing events mark
    every kernel. Events can introduce waits on a shared hardware queue.
    """
    start, finish = event(), event()
    separate = [
        (
            torch.cuda.Event(enable_timing=delimit == "timed"),
            torch.cuda.Event(enable_timing=delimit == "timed"),
        )
        for _ in streams
    ]
    results = []
    for same_stream in order:
        start.record()
        for stream in streams:
            stream.wait_event(start)
        for candidate, (begin, end) in zip(streams, separate):
            with torch.cuda.stream(streams[0] if same_stream else candidate):
                if delimit in ("timed", "plain", "before"):
                    begin.record()
                torch.cuda._sleep(cycles)
                if delimit in ("timed", "plain", "after"):
                    end.record()
            if delimit == "join":
                torch.cuda.current_stream().wait_stream(candidate)
        for stream in streams:
            torch.cuda.current_stream().wait_stream(stream)
        finish.record()
        finish.synchronize()
        sample = dict(serial=bool(same_stream), ms=start.elapsed_time(finish))
        if delimit == "timed":
            sample["intervals"] = [(start.elapsed_time(a), start.elapsed_time(b)) for a, b in separate]
        results.append(sample)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--streams", nargs="+", type=int, default=[1, 2, 4])
    p.add_argument("--connections", type=int, choices=range(1, 33), default=8)
    p.add_argument("--blocks", type=int, default=10)
    p.add_argument("--cycles", type=int, default=80000000)
    p.add_argument("--launches", type=int, default=4096)
    p.add_argument("--concurrent", action="store_true")
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    if min(args.streams + [args.cycles, args.launches]) < 1:
        p.error("expected positive streams, cycles and launches")
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = str(args.connections)
    with experiment(args):
        for size in args.streams:
            streams = [torch.cuda.Stream() for _ in range(size)]
            if args.concurrent:
                for delimit in ("none", "timed", "plain", "before", "after", "join"):
                    for _ in range(5):
                        concurrent(streams, args.cycles, (0, 1), delimit)
                    for order in orders(args.blocks, args.seed):
                        samples = concurrent(streams, args.cycles, order, delimit)
                        emit(
                            case="queue_concurrency",
                            streams=size,
                            events=delimit == "timed",
                            fence=delimit,
                            roles=order,
                            samples=samples,
                        )
                continue
            begin, gate, finish = event(), event(), event()
            for _ in range(5):
                batch(streams, begin, gate, finish, 0, args.launches)
            for order in orders(args.blocks, args.seed):
                samples = [
                    batch(streams, begin, gate, finish, a * args.cycles, args.launches) for a in order
                ]
                emit(case="host_launch_queue", streams=size, roles=order, samples=samples)
