"""Isolated, ordered, concurrent and offset launches with explicit CUDA dependencies."""

import argparse
import os

import torch
import torch.distributed as dist

from fabric import collective, profile_once
from measure import emit, event, experiment, orders, sync, world


def primitive(name, group):
    if name == "pause":
        # One-block control to distinguish queue serialization from
        # contention for the memory controllers.
        return lambda: torch.cuda._sleep(990000), dict(name=name, cycles=990000)
    if name == "neg":
        src = torch.randn(2**28, device="cuda")
        dst = torch.empty_like(src)
        return lambda: torch.neg(src, out=dst), dict(name=name, hbm=2**31)
    if name.startswith("mm"):
        n = 8192 if name == "mm" else 6144
        a, b, c = [torch.randn(n, n, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        return lambda: torch.mm(a, b.T, out=c), dict(name=name, flops=2 * n**3, hbm=6 * n * n)
    if name in ("copy", "h2d", "d2h"):
        size = 2**30 if name == "copy" else 2**26
        host = torch.randn(size // 4, pin_memory=True) if name != "copy" else None

        def buffer():
            return torch.randn(size // 4, device="cuda")

        src = host if name == "h2d" else buffer()
        dst = host if name == "d2h" else buffer()
        return lambda: dst.copy_(src, non_blocking=True), dict(
            name=name, hbm=size * (2 if name == "copy" else 1), size=size
        )
    run, volume, shape = collective(name, 2**27, group)
    return run, dict(name=name, volume=volume, **shape)


def run_case(names, groups, args, factory=primitive):
    launchers, specs = zip(*(factory(name, group) for name, group in zip(names, groups)))
    lanes = [torch.cuda.Stream() for _ in names]
    start, done = event(), event()
    enter = [event() for _ in names]
    leave = [event() for _ in names]
    for mark in [start, done, *enter, *leave]:
        mark.record()
    for fn in launchers:
        for _ in range(8):
            fn()
    sync()

    def once(sequence, how):
        sync()
        # Queue a common gate so Python submission is usually complete
        # before the start marker. Only the post-gate interval is timed.
        torch.cuda._sleep(990000)
        start.record()
        for i, j in enumerate(sequence):
            with torch.cuda.stream(lanes[j]):
                if how == "serial" and i:
                    lanes[j].wait_event(leave[sequence[i - 1]])
                else:
                    lanes[j].wait_event(start)
                if how == "stagger" and i:
                    torch.cuda._sleep(args.offset_cycles * i)
                enter[j].record()
                launchers[j]()
                leave[j].record()
        for j in sequence:
            torch.cuda.current_stream().wait_event(leave[j])
        done.record()
        done.synchronize()
        return start.elapsed_time(done), [
            [j, start.elapsed_time(enter[j]), start.elapsed_time(leave[j])] for j in sequence
        ]

    options = [(str(i), [i]) for i in range(len(names))]
    jobs = list(range(len(names)))
    options.extend([("serial", jobs), ("parallel", jobs), ("reverse", jobs[::-1]), ("stagger", jobs)])
    for how, sequence in options:
        for _ in range(4):
            once(sequence, how)
        key = "+".join(names) + "." + how
        if args.profile:
            emit(case=key, profile=True, trace=profile_once(lambda: once(sequence, how)), specs=specs)
            continue
        samples = []
        for roles in orders(args.blocks, args.seed):
            results = [once(sequence, how) for _ in roles]
            samples.append(
                dict(
                    roles=roles,
                    ms=[t for t, _ in results],
                    intervals=[intervals for _, intervals in results],
                )
            )
        emit(case=key, mode=how, specs=specs, samples=samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--offset-cycles", type=int, default=495000)
    p.add_argument("--connections", type=int, choices=range(1, 33))
    p.add_argument("--profile", action="store_true")
    p.add_argument("--cases", nargs="+", default=["mm+mm2", "mm+copy", "mm+h2d", "d2h+h2d"])
    args = p.parse_args()
    if args.connections is not None:
        os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = str(args.connections)
    emit(connections=os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "driver default"))
    with experiment(args):
        groups = [None, None, None]
        if world() > 1 and "gather+reduce_scatter" in args.cases:
            groups[1] = dist.new_group()
        for case in args.cases:
            run_case(case.split("+"), groups, args)
            torch.cuda.empty_cache()
        if groups[1] is not None:
            dist.destroy_process_group(groups[1])
