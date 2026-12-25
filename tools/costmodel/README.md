# 训练 Cost Model

用 Python 3.9+ 标准库在 CPU 上估算训练步时、吞吐和显存。示例使用合成输入，可直接离线运行。

## 快速开始

从仓库根目录进入工具目录。以下三条预测命令各执行一个配置，结果以 JSON 写到标准输出。

```bash
cd tools/costmodel
python3 -B -m costmodel predict --input examples/f5.json --allow-static
python3 -B -m costmodel predict --input examples/absolute.json --allow-static
python3 -B -m costmodel predict --input examples/precision.json --allow-static
```

- **单卡投影**　两个 token 经过一次线性投影，前向工作量为 `2 × 2 × 3 × 5 = 60` FLOP。示例服务表给出的模拟步时为 7 ns。查看 `evaluations` 中的 `step_ns`、`capacity` 和 `reasons`。[原生输入](USAGE.md#从训练配置估算步时与显存)
- **Flash 配置**　H200 样例使用 90% 的计算、显存和通信效率。查看 `step_ms`、`peak_memory_bytes`、`stages` 中的 `budget_bytes` 及 `limiting_resource`。[单配置预测](USAGE.md#单配置预测)
- **混合精度**　通过 `precision_audit` 核对分片形状、转换和缓存，按 `services` 查询原语和设备资源。[精度策略](USAGE.md#混合精度与逐算子审计)

## 接入与迁移

先读模型源码，调用 `CostModel.extract` 封存结构、前反向与梯度接口。再绑定负载、设备和并行候选，编译逐卡执行计划，交给同一个仿真器。静态模型包需显式允许条件估算。正式资格见 `qualification` 和 `Q`。[接入和复用模型包](USAGE.md#接入和复用模型包)

原 `absolute` 与 `offline` 的训练输入统一交给 `costmodel predict`。搜索使用 Python 接口 `CostModel.optimize`。原 `projection` 阶段计时数据仅用于历史核对，改动收益由两个独立预测结果计算。[搜索与比较](USAGE.md#搜索与比较) · [架构与源码导航](DESIGN.md)
