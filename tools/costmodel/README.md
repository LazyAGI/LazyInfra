# 训练 CostModel

Flow IR 2 支持逻辑建图和静态分布式推导。并行初筛、逐卡编译、调度、仿真和排名目前提供接口。[UML 类图与时序图](docs/uml.md) · [预测接口](costmodel/api.py)

## 目录和接口

| 职责 | 代码入口 | 输入与输出 |
| --- | --- | --- |
| A 模型接入 | [ModelExtractor](costmodel/extraction.py) · [Flow 文法](costmodel/ir/flow.lark) | 源码与结构配置生成 Flow 文本，也可直接手写 |
| A 逻辑建图 | [trace](costmodel/ir/autograd.py) · [Op](costmodel/ir/contracts.py) · [算子库](costmodel/ir/ops.py) | 模型、输入规格与求导目标生成 ModelIR |
| 硬件校准 | [Calibrator](costmodel/hardware.py) | 设备拓扑与独立基准生成可用资源参数 |
| B 并行初筛 | [Searcher](costmodel/search.py) | 先按拓扑放置单副本，再补数据并行副本，按逐卡显存筛选并按预估性能排序 |
| C 静态推导 | [distribute](costmodel/compiler/__init__.py) · [Lowering](costmodel/compiler/lowering.py) | 绑定 Mesh，推导局部规格、通信、重算与梯度归位 |
| C 逐卡编译 | [Compiler](costmodel/compiler/api.py) · [DistributedIR](native/planning/distributed.hpp) | 每个候选编译一次，绑定所有 rank 的实例、依赖、通信端点和资源 |
| C 调度 | [Scheduler](costmodel/scheduling.py) · [ScheduleStrategy](native/planning/schedule.hpp) | 为同一逐卡图选择策略，每种策略生成一份 ExecutablePlan |
| D 仿真与评估 | [Simulator](native/simulation/simulator.hpp) · [Evaluator](costmodel/evaluation.py) | 每份计划独立推进时间线，按完整步时排列可行结果 |
| 公共能力 | [Python common](costmodel/common) · [C++ common](native/common) | 共享负载定义、原子写入、索引与精确有理数 |
| 跨语言接口 | [pybind11](native/bindings/module.cpp) · [Python 类型](costmodel/native.pyi) | 共享只读图、计划和结果，按需查询事件 |

[models](models) 提供 DeepSeek、Qwen 和 SenseNova 的模型定义与同名输入配置。`costmodel-ir build <模型.flow> <输入.json> -o <目录>` 生成 `model.json.gz` 和 `distributed.json.gz`。`lower` 可复用已保存的模型切换并行配置，`show` 可按字段查看结果。

## 构建和测试

在 `tools/costmodel` 下执行。需要 Python 3.9 及以上版本、Python 开发头文件、C++20 编译器和 GNU `timeout`。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
timeout -s KILL 150s .venv/bin/python -m unittest
```
