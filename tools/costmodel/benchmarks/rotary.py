"""Eager multi-axis RoPE with BF16 storage and FP32 rotation.

Compare the paired autograd path with a conjugate FP32 reference before
timing. The inputs are views of one temporal and one spatial activation per
projection. Constants are shared across heads and reused across rotations.
"""

import argparse
import torch
from measure import emit, experiment, measure


def rotate(value, cosine, sine):
    x = value.float()
    lhs, rhs = x.chunk(2, -1)
    rotated = torch.cat((-rhs, lhs), dim=-1)
    return (x * cosine.float() + rotated * sine.float()).to(value.dtype)


def run(args, length, query_heads):
    width = args.width
    heads = (query_heads, query_heads // args.ratio)

    def make(count):
        return torch.randn(
            (length, count, width // 2), device="cuda", dtype=torch.bfloat16, requires_grad=True
        )

    qt, qs, kt, ks = (make(h) for h in (heads[0], heads[0], heads[1], heads[1]))
    scales = []
    for scale in (2, 4, 4):
        theta = torch.randn((length, 1, width // (scale * 2)), device="cuda").repeat(1, 1, 2)
        scales.append((theta.cos().bfloat16(), theta.sin().bfloat16()))

    def forward():
        outputs = [[], []]
        for q, k, (c, s) in zip((qt, *qs.chunk(2, -1)), (kt, *ks.chunk(2, -1)), scales):
            rotated = rotate(torch.cat((q, k), 1), c, s)
            for parts, piece in zip(outputs, rotated.split(heads, 1)):
                parts.append(piece)
        return tuple(torch.cat(parts, -1) for parts in outputs)

    results = forward()
    gradients = tuple(torch.randn_like(x) for x in results)

    def backward():
        return torch.autograd.grad(results, (qt, qs, kt, ks), grad_outputs=gradients, retain_graph=True)

    actual = backward()

    def reference(parts, conjugate):
        out = []
        for value, (c, s) in zip(parts, scales):
            left, right = value.float().chunk(2, -1)
            cosine = c.float().chunk(2, -1)[0]
            sine = s.float().chunk(2, -1)[0]
            if conjugate:
                sine = -sine
            out.extend((left * cosine - right * sine, right * cosine + left * sine))
        return torch.cat(out, -1).bfloat16()

    for i, (temporal, spatial) in enumerate(((qt, qs), (kt, ks))):
        expected = reference((temporal, *spatial.chunk(2, -1)), False)
        torch.testing.assert_close(results[i], expected, atol=0, rtol=0)
        parts = gradients[i].split((width // 2, width // 4, width // 4), -1)
        dx = torch.cat(actual[i * 2 : i * 2 + 2], -1)
        torch.testing.assert_close(dx, reference(parts, True), atol=0, rtol=0)
    emit(verified=True, shape=[length, *heads, width])
    for phase, fn in (("forward", forward), ("backward", backward)):
        measure(f"rotation.{phase}.{length}.{query_heads}", fn, args, shape=[length, *heads, width])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="+", default=[4096, 8192, 16384])
    parser.add_argument("--heads", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--ratio", type=int, default=4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--blocks", type=int, default=40)
    parser.add_argument("--target-ms", type=float, default=2)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.width % 8 or any(x % args.ratio for x in args.heads):
        parser.error("require octets of channels and whole query groups")
    with experiment(args):
        for length in args.rows:
            for q in args.heads:
                run(args, length, q)
