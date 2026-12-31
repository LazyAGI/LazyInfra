# 训练 CostModel

C++20 核心库负责逻辑建图、Autograd 和静态分布式编译。Python 提供 Lark DSL、模型展开、算子和策略扩展、命令行。两种入口共享 C++ 对象。搜索、逐卡计划、硬件校准、调度、仿真和预测目前提供类型与接口。[架构、UML、时序和验收数据](docs/uml.md)

| 环节 | 入口 |
| --- | --- |
| 模型与解析 | [三个正式模型及配置](models) · [提取接口](costmodel/extraction.py) · [Lark](costmodel/dsl) |
| A 逻辑建图 | [trace](costmodel/ir/__init__.py) · [ModelIRBuilder](native/ir/model.hpp) · [Autograd](native/ir/autograd.cpp) |
| 算子扩展 | [Schema](native/ops/schema.hpp) · [Op](native/ops/op.hpp) · [注册表](native/ops/registry.hpp) · [Python 扩展](costmodel/ops) |
| C 静态编译 | [distribute 和 distribute_batch](costmodel/compiler) · [Mesh](native/parallel/mesh.hpp) · [各 Pass](native/compiler/compiler.cpp) · [StaticIR](native/compiler/compiler.hpp) |
| 预测接口 | [硬件](native/hardware) · [搜索、逐卡计划与调度](native/planning) · [仿真与评估](native/simulation) · [Python API](costmodel/api.py) |
| 公共能力 | [Python](costmodel/common) · [C++](native/common) · [pybind11](native/bindings) |

## 纯 C++ 构建

在 `tools/costmodel` 下使用 CMake 3.20+、C++20 编译器、Boost 和 nlohmann/json 头文件。头文件位于自定义路径时可配置 `boost_headers_INCLUDE_DIR` 和 `nlohmann_json_INCLUDE_DIR`。默认目标 `costmodel` 为静态库。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

[原生测试](tests/core.cpp) 直接从有序调用建图。也可用 `ModelIRBuilder::load` 读取解压后的 Flow IR 2 JSON，再调用 `flow::distribute`。使用自定义规则的图需要预先注册同名、同版本实现。

## Python 安装与运行

需要 Python 3.9+、开发头文件与 C++20 编译器。构建环境自动安装 pybind11 和头文件依赖。以下命令使用 GNU timeout。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
timeout -s KILL 150s .venv/bin/python -m unittest
```

`costmodel-ir build <模型.flow> <同名输入.json> -o <目录>` 写出 `model.json.gz` 和 `distributed.json.gz`。`lower <model.json.gz> <输入.json> -o <目录>` 复用已保存的图，可通过 `--tp 2 --sp` 等选项切换并行配置。`show <文件> [字段路径…]` 查询结果。运行 CLI 时同样在命令前加 `timeout -s KILL 150s`。

- `trace` 和 `distribute` 分别返回 ModelIR 与 StaticIR。两阶段可独立设置 `cache=False`。多组 Mesh 用 `distribute_batch`，返回顺序与输入一致。
- 用 `model.nodes[i]`、`model.parameters["p0"]`、`ir.phases["n1/Forward"]`、`ir.values["v1"]` 等视图读取 C++ 数据。视图保活父图，表支持迭代、负索引和切片。局部端口和依赖里的整数索引指向 `ir.values`，缺失引用为 `None`。
- `ir["phases"]` 按表创建独立快照，`portable()` 导出整图。写文件时直接将图交给 `costmodel.common.io.write`。
- Python 算子结果和运行状态的容器属性支持整体赋值，读取返回递归只读的容器。局部更新用 `phase.add_compute(name, amount)`、`rank.set_remaining_work(i, amount)`、`state.set_active_phases(i, ids)` 等方法。扩展与策略接口见[测试](tests/test_native.py)。
