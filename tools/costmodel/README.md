# 训练 Cost Model

把一段跨卡通信提速一倍，整步训练能快多少？这个工具在 CPU 上回放计算、通信与等待，估算训练步时、吞吐和显存峰值。可以从各卡已有的耗时记录出发，也可以从训练配置构建符号图、搜索调度方案。

[架构与源码导航](DESIGN.md) · [按功能查找算子](DESIGN.md#按功能查找算子) · [使用说明](USAGE.md)

![训练 Cost Model 总体架构。搜索器提出候选配置，编译器生成执行计划，仿真器回放事件，评估器把容量和步时结果交回搜索器。](figures/system.png)

*训练配置分析走完整的搜索流程。已有各卡耗时记录时，也可以直接构建两份执行计划，比较改动前后的完成时间。*

## 跑一次跨卡优化

在仓库根目录执行以下命令。只需 Python 3.9 或更高版本的标准库，示例使用合成数据，无需 GPU、模型权重或联网。

```bash
cd tools/costmodel
python3 -B -m costmodel.projection examples/projection.json
```

[四卡示例](examples/projection.json) 同时调整通信、同步分组和更新任务的分工。输出 JSON 中，平均步时从 `baseline_ms = 20` 降到 `predicted_ms = 17`，吞吐增幅 `gain_pct` 约为 **17.65%**。

| 阶段 | 基线 | 改动后 | 原因 |
| --- | ---: | ---: | --- |
| 交换 | 10 ms | 8 ms | 最慢卡的通信从 4 ms 缩短到 2 ms。 |
| 更新 | 10 ms | 9 ms | 两条并行分支从 4、3 ms 变为 2、3 ms，后一个分支决定完成时间。 |

两阶段合计省下 3 ms，步时降低 15%。相同工作量下的吞吐增幅按 `20 / 17 − 1` 计算。可在 `steps` 中比较改动前后的 `critical_path`。

## 从训练配置开始

继续在 `tools/costmodel` 下运行单卡示例。

```bash
python3 -B -m costmodel.offline
```

[单卡输入](examples/f5.json) 用两个 token 做一次小型线性投影。可以对照 [ProjectionModel 的结构](costmodel/model/architectures/projection.py) 与 [Linear 的计算量规则](costmodel/model/operators/linear.py)，手算这次前向投影的计算量为 `2 × 2 × 3 × 5 = 60` FLOP。

展开 `evaluations` 中唯一的候选，可看到 `step_ns = 7`，设备峰值为 356 B，回放记录状态为 `COMPLETE`。默认只评估一个候选，剩余分支尚未搜索，所以顶层状态是 `INCOMPLETE`。

两份样例的数值用于手算和复现。合成数据缺少实机校准与独立验证，离线分析的 `qualification` 为 `PENDING`，正式排名为空。要替换输入、回放流水线或检查缺失的服务，见[使用说明](USAGE.md)。
