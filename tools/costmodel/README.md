# 训练 Cost Model

Cost Model 在 CPU 上估算训练步时、吞吐和显存占用。日常预测从模型库加载 YAML 或已发布的模型包，按训练配置、负载与硬件生成逐卡计划。Python 负责模型展开、切分、调度与评价，C++ 负责存储计划列、推进仿真时钟和记录事件。接入上游框架时用 PyTorch 提取结构。

[使用说明](USAGE.md) · [架构与源码导读](DESIGN.md#从-f5-输入到预测报告) · [Python 与 C++ 的数据边界](DESIGN.md#跨语言数据结构) · [查看只读列](USAGE.md#检查计划列和回放) · [查询和保存仿真记录](USAGE.md#查询和保存仿真记录) · [源码测试](USAGE.md#源码测试)

1. **接入模型**。从本地框架配置提取 `model.yaml`。公共算子展开前反向图，生成可复用的 `ModelBundle.v2`。正式库包含 [DeepSeek V4.1 Flash](models/DeepSeek-V4.1-Flash/v1/model.yaml)，可用全名 `DeepSeek-V4.1-Flash` 或兼容名 `flash` 读取。
2. **编译和调度**。编译器按配置生成各卡的计算、通信和存储依赖。规划器先给出可执行的调度，再用 OR-Tools 在预算内搜索其他候选。
3. **仿真和比较**。普通算子图和行块图都编译成列式执行计划。C++ 事件内核计算每个候选的完成时间和显存峰值。比较时核对有效工作量、统计窗口和证据等级。

## 实验结果与已知问题

[DeepSeek V4.1 Flash 的计算旅程](reports/r008-v49.md) 收录 B300 R008 的逐步计分表、关键路径、单项修复和跨硬件对照。V49 预测 4286.37 TGS，128 卡训练实测 2997.92 TGS，平均步时仍少计 6.447 秒。诊断窗口中最大的两项偏差是计算和通信独占时间。

## 运行第一个预测

从仓库根目录执行。项目要求 Python 3.12 及以上版本。默认安装包含 PyYAML 6.0.3 和 OR-Tools 9.15.6755，无需安装 Torch、训练框架或 GPU 驱动。

从源码安装时需要支持 C++20 的编译器和 Python 开发头文件。macOS 使用 Xcode 命令行工具，Linux 还需要 OpenSSL 开发包。pip 在构建环境中安装 pybind11 和 Boost 头文件。使用预编译 wheel 时，选择与操作系统、CPU 架构和 Python 版本匹配的文件。

```bash
cd tools/costmodel
python3.12 -m venv .venv
source .venv/bin/activate
python3 -m pip install .
COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B -m costmodel predict --input tests/fixtures/inputs/f5.json --allow-static > f5-result.json
```

这里用测试库的单层投影 F5 做快速检查。`COSTMODEL_MODEL_PATH` 只为这条命令指定额外模型库。命令将标准输出保存为 `f5-result.json`。进入工具目录后，`python3 -m costmodel` 优先使用当前源码和同级的 `models/`。安装的 `costmodel predict` 使用安装包内的模型库。下面的命令都在 `tools/costmodel` 目录执行。

如需在同平台的其他环境复用构建结果，运行 `python3 -m pip wheel --no-deps --wheel-dir dist .`，将生成的 wheel 复制到目标机器，用目标解释器执行 `python3 -m pip install 路径/文件名.whl`。仓库中的[测试输入](tests/fixtures/inputs/)和[测试模型](tests/fixtures/models/)仅供源码回归使用。修改 C++ 源码或头文件后，重新构建并安装扩展，再启动新的 Python 进程。

`evaluations` 用计划指纹作键。单次预测只返回所选计划的评价。读取步时和显存峰值时直接取这个值，无需手填指纹。

```bash
python3 - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("f5-result.json").read_text())
plan, = report["evaluations"].values()
device = next(c for c in plan["capacity"] if c["resource"] == [0, "device"])
print(report["status"], plan["step_ns"], device["peak_B"], report["qualification"])
PY
```

预期输出为 `ESTIMATED 7 352 PENDING`。[F5 单卡示例](tests/fixtures/inputs/f5.json) 把 2 个 token 从 3 维投影到 5 维。前向计算量为 2 × 2 × 3 × 5 = 60 FLOP。加上输入梯度和权重梯度，`work.effective_flops` 为 180。用示例的合成服务数据可核对以下结果。

| 位置 | 预期值 | 含义 |
| --- | --- | --- |
| 顶层 `status` | `ESTIMATED` | `--allow-static` 允许基于静态模型包给出条件估算 |
| `planning.evaluated` | 8 | 此次实际仿真的候选数 |
| `evaluations` 中所选计划的 `step_ns` | 7 ns | 仿真步时 |
| 同一计划的 `capacity` 中设备 0 的 `peak_B` | 352 B | 设备显存峰值 |
| 顶层 `formal`、`qualification` | `false`、`PENDING` | 合成服务与校正证据不足，结果仅供演示 |

要复现服务数据缺失的情况，运行 `COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" costmodel predict --input tests/fixtures/inputs/f5.json --allow-static --without-services`。此时 `step_ns` 为 `null`，查看计划的 `reasons` 可找到 `uncovered`。排查缺口时还可检查报告的 `Q`、`missing` 和 `gaps`。[原生输入](USAGE.md#从训练配置估算步时与显存) · [复核与排错](USAGE.md#复核与排错)

## 估算多卡训练

以下两份回归输入使用正式库中的 DeepSeek V4.1 Flash，均可直接运行。输入规模更大，执行时间比 F5 长。报告包含逐项服务明细，建议分别保存到文件。

```bash
python3 -B -m costmodel predict --input tests/fixtures/inputs/absolute.json --allow-static > absolute-result.json
python3 -B -m costmodel predict --input tests/fixtures/inputs/precision.json --allow-static > precision-result.json
```

- [多卡示例](tests/fixtures/inputs/absolute.json) 配置 256 张 H200，计算、显存和网络效率默认均为 90%。先看 `step_ms`、`effective_tokens_per_second_per_gpu` 和 `peak_memory_bytes`，再查 `stages` 中各卡的 `budget_bytes`。报告的 `limiting_resource` 给出决定步时下界的资源或依赖。若该字段为 `dependency`，表示依赖路径决定下界。显存预算按卡计算，设备容量用十进制 GB，预留量用 GiB，报告中的峰值和预算单位为 B。[单配置预测](USAGE.md#单配置预测)
- [混合精度示例](tests/fixtures/inputs/precision.json) 在 `precision_audit` 中列出分片形状、转换和缓存。按 `services` 核对各原语的资源需求和计时依据。[混合精度与逐算子审计](USAGE.md#混合精度与逐算子审计)

复核同一调度时，保存输入、模型版本和完整调度锁。需要核对单次仿真的事件与峰值时，保存运行记录或评价。计划跨进程继续搜索时，使用事务数据库保存候选和预算进度。[调度锁回放](USAGE.md#导出与复现) · [结果归档](USAGE.md#查询和保存仿真记录) · [搜索恢复](USAGE.md#缓存与中断恢复)

## 复用、接入和迁移

源码和 wheel 共用 [模型库](models/) 和 [公共算子映射](models/operators/)。首次加载在本地编译并缓存训练图。F5、Llama、Mistral 和 Mixtral 等样例放在[测试库](tests/fixtures/models/)，通过 `COSTMODEL_MODEL_PATH` 加载。[生成 Model IR](USAGE.md#生成-model-ir)

`CostModel.load` 按模型名、版本和结构从库中选择模型包。支持范围内的批量、序列长度、并行方式、精度和硬件变化在编译时绑定。遇到缺包、版本歧义或形状越界，先核对清单及错误位置。接入新结构时，按来源安装 `.[transformers]`、`.[ms-swift]` 或 `.[torchtitan]`。[模型包用法](USAGE.md#接入和复用模型包) · [接入 Skill](.agents/skills/costmodel-intake/SKILL.md)

跨行求和的通信取决于结果的用途。例如 `s = y.sum()` 作为可加损失时，各分片可保留局部和。计算 `s*s` 时，乘法要读完整的 `s`。多波执行时需为本地累加显式配置 `Accumulate`，跨卡执行时还需提供 `AllReduce` 服务。检查 `plan.base.exchanges.calls` 中带 `row_sum` 标记的请求，可逐项核对前向和反向的归约。

选择模型时保留结构字段的类型。例如 `transpose` 取布尔值，整数 1 和小数 1.0 各有独立签名。含参数的联合图要封存实际底层存储范围，裁切参数的完整副本可能比可见张量大。遇到 `parameters.<名称>.storage_bytes` 提示时，按原工厂和输入签名重新接入，更新发布物后再准备任务。

含注册缓冲区或随机源的模型可在无 Torch 环境复用。参数和缓冲区的空视图保留底层存储容量，读写该视图的字节数为零。旧包缺少缓冲区的底层字节数或完整写入记录时，按提示重新接入。用 `graph.metadata["state_slots"]` 核对持久存储和每波写入，按 `state_commit` 事件检查跨更新的版本。依赖缓冲区更新或随机抽样的梯度按调用累计。计数型行块将输入的符号行数绑定到每条序列的长度，支持只读缓冲区。涉及状态写入时用普通图。拼接和逐元素运算会沿实际分片坐标读取输入，静态输入也要核对视图偏移。[状态与分片检查](USAGE.md#状态与分片检查)

要核对专家容量和反向路由，可在运行环境执行 `python -B -m unittest tests.test_operator_reuse.OperatorReuseTests.test_routed_rows`。该用例从测试库加载双专家模型，覆盖均衡、热点和超容量丢弃，逐项核对逆索引、通信字节与回放结果。[双专家模型](tests/fixtures/models/routed-rows/v1/model.yaml) · [接入与回放测试](tests/test_operator_reuse.py)

原 `absolute` 与 `offline` 输入统一使用 `costmodel predict`。跨配置搜索调用 `CostModel.optimize`，原 `projection` 收益比较改用 `gain` 比较两个独立预测。旧任务快照提示 `required=prepare` 时，先用原任务、硬件和目录重新执行 `prepare`。复现实验可保存完整调度锁，旧锁与当前物理图不匹配时需重新编译。[搜索与比较](USAGE.md#搜索与比较) · [调度预算与回放](USAGE.md#调度预算与回放)
