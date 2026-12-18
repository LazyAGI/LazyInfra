"""第 23 章。用随机初始化的两层 Qwen4 重放第二层 PLE，不下载模型。

从仓库根目录运行 python labs/adaptation_ple.py
本例使用 PyTorch 和 transformers==5.27.0，分支检查使用 BF16，单步更新用 FP32。
"""

import torch
import torch.nn.functional as F
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel


def small_model():
    # 缩小向量、专家和查找表。保留词元编号、两类组合、每类八组和四路隐藏向量。
    config = Qwen4MoeTextConfig(
        vocab_size=248320, eos_token_id=248044, use_cache=False,
        num_hidden_layers=2, layer_types=["linear_attention"] * 2,
        hidden_size=32, hc_count=4, hc_lowrank=8, num_mtp_layers=0,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8,
        num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=16, shared_expert_intermediate_size=16,
        ple_layer_ids=[2], ple_embed_dim=32, ngram_size=3, heads_per_ngram=8,
        ngram_vocab_size_base=97, split_ngram_parts=1,
        make_ngram_vocab_size_divisible_by=512, seed=1234,
    )
    return Qwen4MoeTextModel(config).bfloat16().eval()


def check_one_step(model, ids):
    # 随机输出层只供本地核对计分与更新。单条样本，不填充。
    model = model.float().train()
    model.requires_grad_(False)
    weight = model.layers[1].ple.key_proj.weight.requires_grad_()
    head = torch.nn.Linear(32, model.config.vocab_size, bias=False).requires_grad_(False)
    labels = torch.full_like(ids, -100)
    labels[:, 27:29] = ids[:, 27:29]
    targets = labels.roll(-1, dims=1)
    rows = (targets[0] != -100).nonzero().flatten()
    pairs = [(i, targets[0, i].item()) for i in rows.tolist()]
    assert pairs == [(26, 17), (27, 248046)]
    print("scored rows:", pairs)

    optimizer = torch.optim.SGD([weight], lr=0.1)
    optimizer.zero_grad(set_to_none=True)
    scores = head(model(input_ids=ids).last_hidden_state[0])
    # 第一种取下一格，第二种用预先对齐到本行的标签。
    next_loss = F.cross_entropy(scores[:-1], labels[0, 1:], reduction="none")
    row_loss = F.cross_entropy(scores, targets[0], reduction="none")
    torch.testing.assert_close(next_loss, row_loss[:-1])
    assert row_loss[-1].item() == 0
    loss = row_loss.sum() / rows.numel()
    before = weight.detach().clone()
    loss.backward()
    assert weight.grad is not None and torch.isfinite(weight.grad).all()
    assert weight.grad.abs().max() > 0
    optimizer.step()
    assert torch.isfinite(weight).all() and not torch.equal(weight, before)
    print("key_proj: nonzero gradient and update, max change =", (weight.detach() - before).abs().max().item())


def main():
    torch.set_num_threads(1)
    torch.manual_seed(23)
    # Qwen/Qwen4-35B-A3B c93e56b，1+1? → 2，reasoning_effort="off"。
    ids = torch.tensor([[
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
        248045, 846, 198, 16, 10, 16, 30, 248046, 198,
        248045, 74455, 198, 248068, 248069, 17, 248046, 198,
    ]])
    model = small_model()
    first, second = model.layers
    assert first.ple is None and second.ple is not None
    ple = second.ple
    saved = {}

    def capture(name, index=None):
        def hook(module, args, output=None):
            value = output if index is None else args[index]
            saved[name] = value.detach().clone()
        return hook

    handles = [
        first.register_forward_hook(capture("h")),
        ple.register_forward_pre_hook(capture("ids", 1)),
        ple.register_forward_hook(capture("delta")),
        second.attn_hyper_connection.register_forward_pre_hook(capture("sum", 0)),
    ]
    with torch.no_grad():
        model(input_ids=ids)
        reference = saved.copy()
        # 仅模拟漏掉分支的计算效果，不涉及加载器。
        second.ple = None
        try:
            saved.clear()
            model(input_ids=ids)
            broken = saved.copy()
        finally:
            second.ple = ple
        saved.clear()
        model(input_ids=ids)
    for handle in handles:
        handle.remove()

    h = reference["h"]
    assert torch.equal(reference["ids"], ids)
    assert torch.equal(reference["sum"], h + reference["delta"])
    assert torch.equal(broken["h"], h)
    assert torch.equal(broken["sum"], h)
    assert not torch.equal(reference["sum"][:, 26], broken["sum"][:, 26])
    assert saved.keys() == reference.keys()
    for name in reference:
        assert torch.equal(reference[name], saved[name]), name
    print("layer 1: same output; layer 2, row 26: different without PLE, same after restore")

    # 同一个前向值，切断增量的求导路径后，输入梯度也应发生变化。
    def backward(cut):
        x = h.clone().requires_grad_(True)
        delta = ple(x, ids, None)
        out = x + (delta.detach() if cut else delta)
        loss = out[0, 25, 0] + 2 * out[0, 26, 0]
        dx, dw = torch.autograd.grad(loss, (x, ple.key_proj.weight), allow_unused=True)
        return out.detach(), dx, dw

    out, dx, dw = backward(False)
    cut_out, cut_dx, cut_dw = backward(True)
    assert torch.equal(out, cut_out)
    assert dw is not None and dw.abs().max() > 0 and cut_dw is None
    assert torch.isfinite(dx).all() and torch.isfinite(dw).all()
    assert not torch.equal(dx, cut_dx)
    print("detach: same output, different input gradient, missing key_proj gradient")
    check_one_step(model, ids)


if __name__ == "__main__":
    main()
