"""Controlled indirect access, reduction contention and selection microbenchmarks.

One process on an idle GPU. Addresses change while element count, data type
and index traffic stay fixed. No kernel durations are imported.
"""

import argparse

import torch

from measure import experiment, measure


def indexed(args):
    n = args.elements
    values = torch.ones(n, device="cuda")
    # Validated for a single call. Timing doesn't include zeroing the
    # destination. Like a real scatter reduction it reuses the target buffer.
    for count in (1, 8, 16, 64, 256, 1024, 4096, 16384, 65536, n):
        ids = torch.randint(count, (n,), device="cuda")
        for stride in (1, 8, 32):
            targets = count * stride
            src = torch.randn(targets, device="cuda")
            dst = torch.zeros_like(src)
            index = ids * stride

            def gather():
                return torch.index_select(src, 0, index)

            def scatter():
                return dst.scatter_add_(0, index, values)

            torch.testing.assert_close(gather()[:256], src[index[:256]])
            scatter()
            if dst.sum().item() != n:
                raise ArithmeticError("scatter lost updates")
            parameters = dict(n=n, hot_words=count, stride=stride, region_bytes=4 * targets)
            measure(f"select.{count}.{stride}", gather, args, volume=16 * n, **parameters)
            measure(f"add.{count}.{stride}", scatter, args, flops=n, volume=20 * n, **parameters)


def selection(args):
    for dtype in (torch.bfloat16, torch.float32):
        for rows in (64, 512, 2048):
            for width in (512, 2048, 8192, 16384, 32768):
                data = torch.randn((rows, width), device="cuda", dtype=dtype)
                for k in (64, 512):

                    def pick():
                        return data.topk(k, dim=-1, sorted=False)

                    val, ids = pick()
                    torch.testing.assert_close(val[0], data[0][ids[0]])
                    torch.testing.assert_close(val[0].sort().values, data[0].sort().values[-k:])
                    item = data.element_size()
                    meta = dict(rows=rows, width=width, k=k, item=item)
                    label = f"{rows}.{width}.{k}.{item}"
                    measure(
                        "topk." + label, pick, args, volume=rows * (width * item + k * (8 + item)), **meta
                    )
                    if width == 2048:
                        measure("order." + label, lambda: ids.sort(-1), args, volume=24 * rows * k, **meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--target-ms", type=float, default=1.0)
    p.add_argument("--elements", type=int, default=2**22)
    p.add_argument("--mode", choices=("indexed", "selection", "both"), default="both")
    args = p.parse_args()
    with experiment(args), torch.no_grad():
        if args.mode != "selection":
            indexed(args)
        if args.mode != "indexed":
            selection(args)
