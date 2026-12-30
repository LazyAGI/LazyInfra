"""Decoder training controls. Measure complete forward/backward pairs and AdamW.

Start single-device before torchrun --nproc-per-node=... layers.py --layout tp.
No training samples or weights go to the cost model.
"""

import argparse

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from measure import emit, experiment, measure, rank, sync, world


class Replicate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        dist.all_reduce(grad)
        return grad


class Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad


class Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        out = torch.empty_like(x)
        dist.all_to_all_single(out, x.contiguous())
        return out

    @staticmethod
    def backward(ctx, grad):
        return Exchange.apply(grad)


class MLP(nn.Module):
    def __init__(self, width, inner, tp):
        super().__init__()
        self.tp = tp
        self.up = nn.Linear(width, 2 * inner // tp, bias=False)
        self.down = nn.Linear(inner // tp, width, bias=False)

    def forward(self, x):
        if self.tp > 1:
            x = Replicate.apply(x)
        a, b = self.up(x).chunk(2, -1)
        h = self.down(F.silu(a) * b)
        return Sum.apply(h) if self.tp > 1 else h


class Attention(nn.Module):
    def __init__(self, width, tp):
        super().__init__()
        self.tp = tp
        self.width = width
        self.qkv = nn.Linear(width, 3 * width // tp, bias=False)
        self.out = nn.Linear(width // tp, width, bias=False)

    def forward(self, x):
        if self.tp > 1:
            x = Replicate.apply(x)
        m, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(m, n, 3, -1, 128).permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = self.out(out.transpose(1, 2).reshape(m, n, -1))
        return Sum.apply(y) if self.tp > 1 else y


class Layer(nn.Module):
    def __init__(self, width, inner, tp, moe):
        super().__init__()
        self.moe = moe
        self.attn = Attention(width, tp)
        self.n1 = nn.RMSNorm(width)
        self.n2 = nn.RMSNorm(width)
        self.ffn = MLP(width, inner, tp)
        if moe:
            self.router = nn.Linear(width, world(), bias=False)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        h = self.n2(x)
        if not self.moe:
            return x + self.ffn(h)
        # Capacity-balanced top-1 with a fixed routing permutation. Each
        # expert receives an equal interval from every sending rank.
        tokens = h.reshape(-1, h.shape[-1])
        logits = self.router(tokens)
        selected = torch.arange(len(tokens), device=x.device) // (len(tokens) // world())
        prob = logits.softmax(-1).gather(-1, selected[:, None])
        if world() > 1:
            received = Exchange.apply(tokens)
            result = Exchange.apply(self.ffn(received))
        else:
            result = self.ffn(tokens)
        return x + (result * prob).reshape_as(x)


def run_case(args, kind, depth, recompute, update):
    h, i = args.hidden, args.inner
    tp = world() if args.layout == "tp" else 1
    torch.manual_seed(args.seed + rank() if args.layout != "fsdp" else args.seed)

    def make():
        if kind == "linear":
            return nn.Linear(h, h, bias=False)
        if kind == "mlp":
            return MLP(h, i, tp)
        if kind == "attention":
            return Attention(h, tp)
        return Layer(h, i, tp, kind == "experts")

    modules = [make().to(device="cuda", dtype=torch.bfloat16) for _ in range(depth)]
    if args.layout == "fsdp":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        modules = [FSDP(m, device_id=rank()) for m in modules]
    model = nn.ModuleList(modules)
    if update:
        optim = torch.optim.AdamW(model.parameters(), lr=1.0e-5, fused=True)
    torch.manual_seed(args.seed if tp > 1 else args.seed + rank())
    x = torch.randn(args.mbs, args.seq, h, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def step():
        model.zero_grad(set_to_none=True)
        x.grad = None
        for _ in range(args.ga):
            value = x
            for layer in model:
                if recompute:
                    value = checkpoint(layer, value, use_reentrant=False)
                else:
                    value = layer(value)
            loss = value.float().square().mean() / args.ga
            loss.backward()
        if update:
            optim.step()
        return loss.detach()

    sync()
    check = step()
    sync()
    if not torch.isfinite(check) or not torch.isfinite(x.grad).all():
        raise ArithmeticError(kind)
    if tp > 1:
        ref = x.grad.clone()
        dist.broadcast(ref, 0)
        torch.testing.assert_close(ref, x.grad)
    tag = f"{kind}.{depth}.rc{int(recompute)}.adam{int(update)}"
    if args.profile:
        from fabric import profile_once

        for _ in range(5):
            step()
        emit(case=tag, profile=True, trace=profile_once(step))
        return
    torch.cuda.reset_peak_memory_stats()
    measure(
        tag,
        step,
        args,
        graph=False,
        repeats=1,
        loss=check.item(),
        layout=args.layout,
        nparams=sum(p.numel() for p in model.parameters()),
        depth=depth,
        ga=args.ga,
        mbs=args.mbs,
        sequence=args.seq,
        hidden=h,
        inner=i,
        recompute=recompute,
        optimizer=update,
    )
    emit(
        memory=tag,
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        last_loss=step().item(),
    )
    sync()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--mbs", type=int, default=1)
    p.add_argument("--ga", type=int, default=1)
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--inner", type=int, default=5632)
    p.add_argument("--layout", choices=["single", "tp", "fsdp", "ep"], default="single")
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    if args.layout == "tp" and (args.hidden % (128 * world()) or args.inner % world()):
        p.error("invalid tensor split")
    if args.layout == "ep" and args.mbs * args.seq % world():
        p.error("invalid equal expert splits")
    with experiment(args):
        if args.layout == "single":
            for kind in ("linear", "mlp", "attention", "block", "experts"):
                run_case(args, kind, 1, False, False)
                torch.cuda.empty_cache()
        kind = "experts" if args.layout == "ep" else "block"
        for depth, rc, update in [
            (1, True, False),
            (args.depth, False, False),
            (args.depth, True, False),
            (args.depth, True, True),
        ]:
            run_case(args, kind, depth, rc, update)
            torch.cuda.empty_cache()
