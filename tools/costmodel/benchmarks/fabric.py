"""NCCL microbenchmarks. One event clock per GPU, shared-host profiler alignment.

torchrun --standalone --nproc-per-node=8 fabric.py --suite bandwidth delay
The byte argument is local tensor size (gather output, reduce-scatter input).
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist

from measure import emit, event, experiment, measure, orders, rank, sync, world


def collective(kind, size, group=None):
    count = dist.get_world_size(group)
    me = dist.get_rank(group)
    first = 0 if group is None else dist.get_global_rank(group, 0)
    length = size // 2
    unit, tail = divmod(length, count)
    if tail or unit % 2:
        raise ValueError("need an even number of BF16 per peer")
    source = torch.full((length,), float(me + 1), dtype=torch.bfloat16, device="cuda")
    dest = torch.empty_like(source)
    payload = size * (count - 1) // count
    shape = {"participants": count, "size": size, "kind": kind}

    if kind == "gather":

        def launch():
            return dist.all_gather_into_tensor(dest, source[:unit], group=group, async_op=True)
    elif kind == "reduce_scatter":

        def launch():
            return dist.reduce_scatter_tensor(dest[:unit], source, group=group, async_op=True)
    elif kind == "reduce":
        payload *= 2

        def launch():
            return dist.all_reduce(source, op=dist.ReduceOp.MAX, group=group, async_op=True)
    elif kind == "broadcast":

        def launch():
            return dist.broadcast(source, first, group=group, async_op=True)
    elif kind in ("alltoall", "alltoallv"):
        splits = [unit] * count
        if kind == "alltoallv":
            splits[0] += unit // 2
            splits[-1] -= unit // 2
        sizes = [splits[me]] * count
        shape.update(input_split=splits, output_split=sizes, recv=2 * sum(sizes) - 2 * splits[me])
        payload = size - 2 * splits[me]
        dest = torch.empty(sum(sizes), device="cuda", dtype=source.dtype)

        def launch():
            if kind == "alltoall":
                return dist.all_to_all_single(dest, source, group=group, async_op=True)
            return dist.all_to_all_single(dest, source, sizes, splits, group=group, async_op=True)
    elif kind in ("pair", "duplex"):
        other = me ^ 1
        peer = other if group is None else dist.get_global_rank(group, other)
        payload = size

        def launch():
            if kind == "pair":
                if me % 2:
                    return dist.irecv(dest, peer, group=group)
                return dist.isend(source, peer, group=group)
            return dist.batch_isend_irecv(
                [dist.P2POp(dist.isend, source, peer, group), dist.P2POp(dist.irecv, dest, peer, group)]
            )
    else:
        raise ValueError(kind)

    def run():
        req = launch()
        for handle in req if isinstance(req, list) else [req]:
            handle.wait()

    sync()
    run()
    sync()
    if kind in ("gather", "alltoall", "alltoallv"):
        expected = torch.arange(1, count + 1, device="cuda", dtype=dest.dtype)
        torch.testing.assert_close(dest.reshape(count, -1)[:, 0], expected)
    elif kind in ("pair", "duplex"):
        if me % 2 or kind == "duplex":
            assert dest[0].item() == other + 1
    elif kind == "reduce_scatter":
        assert dest[0].item() == count * (count + 1) // 2
    else:
        assert source[0].item() == (count if kind == "reduce" else 1)
    return run, payload, shape


def profile_once(fn):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    sync()
    with torch.profiler.profile(activities=activities) as p:
        sync()
        fn()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "trace.json"
        p.export_chrome_trace(str(path))
        doc = json.loads(path.read_text())
    keep = []
    for e in doc["traceEvents"]:
        cat = e.get("cat")
        if cat in ("kernel", "gpu_memcpy", "gpu_memset", "user_annotation", "gpu_user_annotation") or (
            cat in ("cuda_runtime", "cuda_driver", "cpu_op")
            and ("Launch" in e["name"] or "c10d::" in e["name"])
        ):
            keep.append([cat, e["name"], e["ts"], e.get("dur", 0), e.get("args", {})])
    return dict(base_ns=doc.get("baseTimeNanoseconds", 0), events=keep)


def bandwidth(args):
    for kind in args.kinds:
        for size in args.sizes:
            run, payload, shape = collective(kind, size)
            tag = f"{kind}.{size}"
            sync()
            if args.profile:
                emit(case=tag, profile=True, trace=profile_once(run), **shape)
            else:
                measure(
                    tag,
                    run,
                    args,
                    volume=payload,
                    graph=args.graph,
                    repeats=args.small_repeats if size < 2**24 else 2,
                    **shape,
                )
            sync()


def arrival(args):
    # The NCCL stream waits for a local stream event on submission. Delays
    # are GPU-side. Record actual elapsed time as clocks may differ.
    run, volume, shape = collective("gather", args.arrival_bytes)
    marks = [event() for _ in range(3)]
    for marker in marks:
        marker.record()
    for _ in range(12):
        run()
    sync()

    def once(delay):
        marks[0].record()
        if rank() == args.late and delay:
            torch.cuda._sleep(int(delay * args.cycles_us))
        marks[1].record()
        begin = time.monotonic_ns()
        run()
        end = time.monotonic_ns()
        marks[2].record()
        marks[2].synchronize()
        return [
            marks[0].elapsed_time(marks[1]),
            marks[1].elapsed_time(marks[2]),
            marks[0].elapsed_time(marks[2]),
            begin,
            end,
            time.monotonic_ns(),
        ]

    for delay in args.delays:
        tag = f"arrival.{delay}"
        meta = dict(case=tag, requested_us=delay, late=args.late, traffic=volume, **shape)
        if args.profile:

            def record():
                once(delay)

            emit(profile=True, trace=profile_once(record), **meta)
            continue
        samples = []
        for roles in orders(args.blocks, args.seed):
            window = []
            for role in roles:
                sync()
                window.append(once(delay))
            samples.append(dict(roles=roles, ms=[w[1] for w in window], entries=window))
        emit(
            samples=samples,
            columns=["ready_ms", "active_ms", "total_ms", "submit_ns", "returned_ns", "done_ns"],
            **meta,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--target-ms", type=float, default=2.0)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--suite", nargs="+", default=["bandwidth", "delay"])
    p.add_argument("--small-repeats", type=int, default=8)
    p.add_argument("--sizes", type=int, nargs="+", default=[4096, 262144, 4194304, 67108864, 268435456])
    p.add_argument(
        "--kinds",
        nargs="+",
        default=[
            "pair",
            "duplex",
            "gather",
            "reduce",
            "reduce_scatter",
            "alltoall",
            "alltoallv",
            "broadcast",
        ],
    )
    p.add_argument("--delays", nargs="+", type=int, default=[0, 10, 100, 1000, 5000, 20000])
    p.add_argument("--arrival-bytes", type=int, default=67108864)
    p.add_argument("--late", type=int, default=1)
    p.add_argument("--cycles-us", type=int, default=1980)
    args = p.parse_args()
    if world() % 2 or not 0 <= args.late < world():
        p.error("even number of devices required; check late rank")
    with experiment(args):
        if "bandwidth" in args.suite:
            bandwidth(args)
        if "delay" in args.suite:
            arrival(args)
