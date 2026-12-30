# 训练 CostModel

当前可从 Flow DSL 构建只读的前反向联合图，并按并行配置推导局部规格、工作量、通信和存储。并行搜索、完整逐卡编译、具体调度策略、离散事件仿真和排名已定义接口。训练步时与吞吐预测等待这些模块实现。

[UML 类图与时序图](docs/uml.md) · [预测接口](costmodel/api.py) · [静态验收](tests/verify.py)

## 从一个 Linear 开始

在 `tools/costmodel` 目录执行。构建需要 Python 3.9 及以上版本、Python 开发头文件和 C++20 编译器。pip 会安装 pybind11 和 Boost 头文件。以下命令用 GNU `timeout` 监督独立进程组。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
timeout -s KILL 150s .venv/bin/costmodel-ir build examples/linear.flow examples/linear.json --tp 2 --dp 8 --gtp 8 -o build/gtp
timeout -s KILL 150s .venv/bin/costmodel-ir show build/gtp/model.json.gz autograd nodes n1 phases
timeout -s KILL 150s .venv/bin/costmodel-ir lower build/gtp/model.json.gz examples/linear.json --tp 2 --dp 8 --fsdp 4 -o build/fsdp
```

第二条 `costmodel-ir` 命令会显示同一次 Linear 调用的 Dgrad 和 Wgrad。前者读取权重，后者读取前向激活。最后一条命令复用已绑定的模型，把参数分片从 GTP8 换为 FSDP4。两次编译保持相同的 TP 和总 DP。

| 文件 | 用途 |
| --- | --- |
| `syntax.json` | 检查 Lark 解析出的源位置、子图和分支 |
| `model.json.gz` | `flow.model.2` 保留前向表，新增 `autograd` 记录目标、梯度种子和逐调用反向读写。旧文件可从前向表重新推导 |
| `distributed.json.gz` | `flow.distributed.2` 记录局部形状、读写、参数恢复、显式通信和各阶段的工作量。发送量以单个参与 rank 的字节计 |

## 目录和接口

Python 管理模型语义与策略选择。C++20 保存逐卡图和计划，提供批量仿真接口。Python 通过 pybind11 持有原生对象，调度与批量执行期间释放 GIL。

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

## 扩展与复用

- **模型和算子**。组合关系写在 [Flow 模型](models) 中。新增原子算子继承 `Op`。通信位置显式声明，关闭的通信零开销且不参与同步。TP 保留 Linear 的身份。
- **编译和计价**。相同结构与物理成本可跨层、跨 rank 共享。缓存键要覆盖规格、精度、布局、实现、访问范围、通信、设备和规则版本。实例身份、物理资源编号、依赖和存储绑定留在各自的阶段上。
- **调度和仿真**。扩展 `ScheduleStrategy` 并在 `Scheduler.strategies()` 中选择。单流与计算通信双流都通过 `plans()` 引用原图。每次运行分别维护流游标、集合通信就绪条件、资源竞争与显存生命周期。
- **数值与容器**。Python 用 frozendict 冻结联合图。C++ 用 Boost.Container 的 `small_vector` 保存短资源列表，用 Boost.Multiprecision 的有理数表示时间和进度。Python 读取时得到 `Fraction`。

## 静态验收

```bash
timeout -s KILL 150s .venv/bin/python -m tests.verify -o results
timeout -s KILL 150s .venv/bin/costmodel-ir show results/checks.json coverage
```

验收覆盖 [DeepSeek](models/deepseek.flow)、[Qwen](models/qwen.flow)、[SenseNova](models/sensenova.flow) 的 49 组配置以及 [6 个专项小图](examples) 的 12 组配置。检查器回读产物，按值来源核对逻辑求导与局部依赖，独立复算工作量、读写、通信和存储。验收成功时打印 `PASS`。

静态分片按已声明的布局推导。专家路由采用均匀分布估算，FSDP 按参数所有者近似分桶。完整预测需要把模板展开到所有参与 rank，再由仿真器计算竞争、显存峰值与步时。
