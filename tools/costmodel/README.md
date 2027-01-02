# 训练 CostModel

C++20 核心库负责预测流程、逻辑建图、Autograd 和静态分布式编译。Python 提供 Lark DSL、模型展开、算子和策略扩展、命令行。两种入口共享 C++ 对象。[架构、UML、时序和验收数据](docs/uml.md)

| 环节 | 入口 |
| --- | --- |
| 模型与解析 | [三个正式模型及配置](models) · [提取接口](costmodel/extraction.py) · [Lark](costmodel/dsl) |
| A 逻辑建图 | [trace](costmodel/ir/__init__.py) · [ModelIRBuilder](native/ir/model.hpp) · [Autograd](native/ir/autograd.cpp) |
| 算子扩展 | [Schema](native/ops/schema.hpp) · [Op](native/ops/op.hpp) · [注册表](native/ops/registry.hpp) · [Python 扩展](costmodel/ops) |
| C 静态编译 | [partition 和 partition_batch](costmodel/compiler) · [Mesh](native/parallel/mesh.hpp) · [各 Pass](native/compiler/compiler.cpp) · [PartitionedIR](native/compiler/compiler.hpp) |
| [CostModel::predict](native/predict.cpp) | [硬件](native/hardware) · [搜索、逐卡计划与调度](native/planning) · [仿真与评估](native/simulation) · [Python API](costmodel/api.py) |
| 公共能力 | [Python](costmodel/common) · [C++](native/common) · [pybind11](native/bindings) |

## 纯 C++ 构建

在 `tools/costmodel` 下使用 CMake 3.20+、C++20 编译器、Boost 和 nlohmann/json 头文件。头文件位于自定义路径时可配置 `boost_headers_INCLUDE_DIR` 和 `nlohmann_json_INCLUDE_DIR`。默认目标 `costmodel` 为静态库。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

[原生测试](tests/core.cpp) 直接从有序调用建图。也可用 `ModelIRBuilder::load` 读取解压后的 Flow IR 2 JSON，再调用 `flow::partition`。使用自定义规则的图需要预先注册同名、同版本实现。

## Python 安装与运行

需要 Python 3.9+、开发头文件与 C++20 编译器。构建环境自动安装 pybind11 和头文件依赖。以下命令使用 GNU timeout。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
timeout -s KILL 150s .venv/bin/python -m unittest
```

### 跑通预测流程

在 `tools/costmodel` 下运行。另两组正式输入为 `deepseek`、`sensenova` 同名文件对。

```bash
timeout -s KILL 150s .venv/bin/python -m costmodel predict --mock models/qwen.flow models/qwen.json
```

显式选择 Mock。默认一次建图、两个候选（TP2、TP2 + SP）、每候选两种策略，按四份计划一批调用。Qwen 的 3,511 个逻辑节点分别生成 8,355 和 9,090 个静态阶段。提取和硬件校准可用样本，搜索、设备放置、逐卡展开、计价、调度、仿真与评估均为 Mock。四条 `INCOMPLETE` 带原因，步时和峰值缺省，可行排名为空。CLI 的 `native_elapsed_ns` 是核心运行耗时，冷启动至输出的总耗时由外部进程计量。

```python
from pathlib import Path
from costmodel import CostModel, load_request

request = load_request(Path("models/qwen.flow"), Path("models/qwen.json"), mock=True)
p = CostModel.mock().predict(request)
g = p.outcomes[2].result.plan.graph
assert g.static_ir is g.partitions[0] and g.static_ir.model is p.models[0]
```

`CostModel.mock().predict(Path("models/qwen.json"))` 会读取同名 Flow。也可传入展开定义、ModelIR 或已保存的模型文件。配置可选 `microbatches`（inputs、symbols、format、sequence_lengths、effective_tokens）、`candidates`（candidate_id、mesh、policy）、`strategies` 与 `batch_size`。候选、策略传列表，空列表按空集合处理。微批可覆盖全局输入和符号。同一请求的预建图必须来自同一模型定义。多规格图用 `g.partitions[g.by_microbatch[i]]`。用 `--batch-size 3` 查看跨候选的 3+1 分批，`--no-cache` 关闭复用。注入接口和拒绝处理见[测试](tests/test_predict.py)。

输入规格可显式给出 `batch_axis`、`sequence_axis`（从 0 开始，`null` 表示没有该轴），其次识别 `B`、`S`。常规三维激活按 [B,S,H] 处理。二维输入有歧义时请指定轴，单独指定 `sequence_lengths` 只提供负载信息。`Padded` 默认按批数和序列容量校验，`Packed` 仅保留声明，映射留待后续实现。有效 token 数可单独指定，默认取序列长度之和。

输入默认不请求梯度，可用 `requires_grad` 或 `training.inputs` 开启。参数默认参与求导，`freeze` 和算子路由控制实际反向。`replay_rng` 兼容读入，重算按算子实际工作量计。Python 扩展在类上声明 `components` 或重写阶段方法，初始化由框架负责。

### 单独构建与读取静态 IR

`costmodel-ir build <模型.flow> <同名输入.json> -o <目录>` 写出 `model.json.gz` 和 `distributed.json.gz`。`lower <model.json.gz> <输入.json> -o <目录>` 复用已保存的图，可通过 `--tp 2 --sp` 等选项切换并行配置。`show <文件> [字段路径…]` 查询结果。运行 CLI 时同样在命令前加 `timeout -s KILL 150s`。

- `trace` 和 `partition` 分别返回 ModelIR 与 PartitionedIR。两阶段可独立设置 `cache=False`。多组 Mesh 用 `partition_batch`，返回顺序与输入一致。`StaticIR`、`distribute` 和 `distribute_batch` 保留为兼容名称。文件格式仍为 `flow.model.2` 和 `flow.distributed.2`。
- 用 `model.nodes[i]`、`model.parameters["p0"]`、`ir.phases["n1/Forward"]`、`ir.values["v1"]` 等视图读取 C++ 数据。视图保活父图，表支持迭代、负索引和切片。局部端口和依赖里的整数索引指向 `ir.values`，缺失引用为 `None`。
- `ir["phases"]` 按表创建独立快照，`portable()` 导出整图。写文件时直接将图交给 `costmodel.common.io.write`。
- Python 算子结果和运行状态的容器属性支持整体赋值，读取返回递归只读的容器。局部更新用 `phase.add_compute(name, amount)`、`rank.set_remaining_work(i, amount)`、`state.set_active_phases(i, ids)` 等方法。扩展与策略接口见[测试](tests/test_native.py)。
