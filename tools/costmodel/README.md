# 训练 Cost Model

用 Python 3.9+ 标准库在 CPU 上估算训练步时、吞吐和显存。示例使用合成输入，可直接离线运行。

| 已有输入 | 入口 | 主要结果 |
| --- | --- | --- |
| Flash 的训练配置与设备规格 | [absolute](USAGE.md#单配置预测) | 按给定效率和调度估计排空一步的耗时、吞吐和峰值显存 |
| 各卡阶段耗时或流水线时间窗 | [projection](USAGE.md#用已有耗时回放跨卡改动) | 回放基线与改动后的关键路径，比较相同工作量下的吞吐 |
| 模型、负载、硬件、实现目录和服务表 | [offline](USAGE.md#从训练配置估算步时与显存) | 编译符号图，搜索并回放候选，核对稳态步时和逐资源容量 |

## 快速开始

从仓库根目录进入工具目录，按输入选择一条命令。结果以 JSON 写到标准输出。

```bash
cd tools/costmodel
python3 -B -m costmodel.absolute examples/absolute.json
python3 -B -m costmodel.projection examples/projection.json
python3 -B -m costmodel.offline --input examples/f5.json
```

- **单配置估计**　[H200 样例](examples/absolute.json) 默认以 90% 的计算、显存和通信效率估算 `step_ms`。先比较 `peak_memory_bytes` 和 `budget_bytes`，再看 `lower_bound_ms` 和 `limiting_resource`。查看逐算子转换和缓存开销时，运行 `python3 -B -m costmodel.absolute examples/precision.json --audit`。[精度策略](USAGE.md#混合精度与逐算子审计)
- **跨卡改动**　[四卡样例](examples/projection.json) 的交换从 10 ms 降至 8 ms，更新从 10 ms 降至 9 ms。整步从 20 ms 降至 17 ms，吞吐增幅为 `20 / 17 − 1 ≈ 17.65%`。可在 `steps` 中比较前后的 `critical_path`。
- **符号图搜索**　[单卡样例](examples/f5.json) 用两个 token 做一次线性投影，前向工作量为 `2 × 2 × 3 × 5 = 60` FLOP。示例服务表给出的模拟步时为 7 ns，设备峰值为 356 B。默认只评估一个候选，仍有待搜索分支时顶层状态为 `INCOMPLETE`。

合成数据用于核算与复现，正式资格待定。查看[架构与源码导航](DESIGN.md)、[算子定义](DESIGN.md#按功能查找算子)和[输入与排错说明](USAGE.md)。
