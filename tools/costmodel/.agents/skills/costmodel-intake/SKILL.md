---
name: costmodel-intake
description: 在 tools/costmodel 离线接入或升级逻辑训练模型，从 Transformers、MS-Swift 或 TorchTitan 提取 Model IR，核对公共算子与性能语义，复核 PyTorch 联合图。
---

# 离线接入模型

先查模型库。已发布的结构可以直接绑定负载、设备、并行方式、精度和调度配置。新增结构优先复用公共映射，在独立环境内完成提取和审核。日常预测、搜索和锁回放无需 Torch。

## 核对结构和版本

用 `costmodel.prediction.CostModel().load({"name": "DeepSeek-V4.1-Flash", "version": "v1"})` 读取已有包。`v1` 表示模型版本，`ModelBundle.v2` 表示文件格式。先检查返回值是否为 `Failure`，再读取 `bundle.structure` 中的 `model`、`loss` 和 `symbols`。其中 `symbols` 记录绑定时检查的形状约束。新捕获的联合图还会记录输入声明 `inputs`。[模型库用法](../../../USAGE.md#接入和复用模型包)

模型声明中的 `defaults` 与请求中的结构字段合并后，应与一个结构签名匹配。若只给名称和版本仍有多个候选，补充 `kind`、层定义等结构字段，必要时为 `load` 指定 `loss` 和 `tensors`。例如，测试库中的 `projection/v1` 可通过 `COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models"` 指定库目录，其共享权重版本使用 `{"kind": "projection", "version": "v1", "layers": [{"width": 3, "weight": "W"}, {"width": 3, "weight": "W"}]}`。[投影结构](../../../tests/fixtures/models/projection/v1/model.yaml)

## 提取与审核 Model IR

1. 从本地配置和训练源码确认完整未切分的模型、损失、精度、路由和动态形状。选用 [框架适配器](../../../USAGE.md#生成-model-ir) 生成新版本 `<库>/<模型>/<版本>/model.yaml`。通过 `capture_ir` 返回的 `source_map` 和 `counts` 核对模块对应关系、重复层及例外。
2. 对 `PENDING` 按首个模块路径查 PyTorch 实现和实际依赖。能复用的变体在 [公共块](../../../models/operators/) 补 `match`、`requires`、`config`，通过 `extends` 和 `replace` 更换核心算子。全新语义在 [公共注册表](../../../costmodel/model/operators/) 定义端口、形状、存储别名、工作量、反向与切分。将共享逻辑留在公共层，模型文件只描述模型事实。补齐后复捕。
3. 用小输入独立核对参数量、前反向 FLOP、保存与重算、梯度归并、实际访存和通信。检查 Attention 的头宽、掩码和位置上限，MoE 的容量、空专家、逆槽和溢出。记录缺失的布局、内核和服务。静态覆盖显式启用 `allow_static=True`。涉及 ATen 状态、别名或特殊梯度时，可用下节联合图逐项查证。
4. 在无 Torch 的独立进程指定 `COSTMODEL_MODEL_PATH`，复核冷编译与缓存命中的指纹，执行小规模预测和锁回放。正式模型放在 `models/`，测试模型放在 `tests/fixtures/models/`，配套请求放在 `tests/fixtures/inputs/`。Git 保存审核后的 YAML，展开图留在本地缓存。迁移存量模型时核对[原包签名和指纹](../../../tests/fixtures/model-fingerprints.tsv)。[验证用例](../../../tests/test_model_ir.py)

## 复现一次接入

从仓库根目录执行。本例用 `uv` 和 Python 3.12 在临时副本中构建两个独立环境。两次安装都需要[原生扩展的构建工具](../../../README.md#运行第一个预测)。接入环境额外安装 Torch 2.10.0。运行环境只安装默认依赖和模型库。副本中的 `tests/` 用于下文的接入回归，完整源码测试的额外依赖见[源码测试](../../../USAGE.md#源码测试)。下列命令在同一个 Bash 会话中依次执行。

```bash
cd tools/costmodel
demo_dir=$(mktemp -d)
cp -R costmodel models tests native setup.py pyproject.toml "$demo_dir"
cd "$demo_dir"
uv venv --python 3.12 .capture
uv pip install --python .capture/bin/python '.[capture]'
```

### 捕获前向和反向

将零参数工厂保存在独立的 Python 源文件中。来源摘要覆盖工厂、各级子模块、用户定义的基类及通过全局变量或闭包直接引用的函数和类。接入器用 CPU 上的 FakeTensor 构造输入，通过 AOTAutograd 提取损失和反向计算。示例把 3 维输入投影到 5 维，返回标量损失组成的单元素元组。

```bash
cat > intake.py <<'PY'
from pathlib import Path

import torch
from costmodel.common.contracts import Failure
from costmodel.model.graph import Extent, TensorSpec
from costmodel.model.model import publish
from costmodel.prediction import CostModel


class DemoProjection(torch.nn.Linear):
    model_version = "v1"
    shape_ranges = {"tokens": (2, 1000)}

    def __init__(self):
        super().__init__(3, 5, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        return (super().forward(x).sum(),)


inputs = (TensorSpec((Extent("tokens"), 3), "BF16", True),)
bundle = CostModel().extract(DemoProjection, loss="sum", tensors=inputs)
if isinstance(bundle, Failure):
    raise RuntimeError(bundle)

ops = [node.op for node in bundle.graph.calls]
assert {"Linear", "LinearDX", "LinearDW"} <= set(ops)
assert bundle.structure["symbols"]["tokens"] == (2, 1000)
assert not any(n.traits.get("missing_work") for n in bundle.graph.calls)
publish([bundle], Path("bundles"))
Path("expected.txt").write_text(bundle.fingerprint)
print(ops)
PY
.capture/bin/python -B intake.py
.capture/bin/python -B -m unittest -v tests.test_operator_reuse.CaptureTests.test_joint_to_daily_prediction
```

输出的节点应包含参数、输入、投影、求和、反向种子及 `LinearDW`、`LinearDX`。示例的 `publish` 在临时副本生成 `bundles/DemoProjection/v1/`。这条单测验证发布、加载和预测。其他用例覆盖共享与冻结参数、别名、缓冲区更新、动态路由散回、形状越界和分片。64 层合成模型的工厂与核对方法见 [scale_bundle 和接入测试](../../../tests/test_operator_reuse.py)。

多次调用同一投影时，逐条核对 `LinearDW` 和 `LinearDX` 的 `forward`、原始输入和共同的 `dy`。接入器保留展平前的 AOT 求导序号，结合矩阵乘的实际操作数确定来源。转置权重的各份梯度应与参数同形，贡献列表中的值须对应累加树的输入端口。共享同一转置视图时，接入器将转置分配到各项并抵消成对的转置。[多分支与共享转置回归](../../../tests/test_operator_reuse.py)

在联合图中，矩阵乘用 PyTorch 的 `FlopCounterMode` 逐调用复核。求和、加、乘、ReLU、阈值反向与索引累加用独立的形状计数规则。动态维度在已审核范围的下界取样。两卡布局测试用 CPU 虚拟进程组和 DTensor 核对副本拆分、部分和归约、字节数与通信次数。[捕获校验](../../../costmodel/model/torch_capture.py) · [布局测试](../../../tests/test_operator_reuse.py)

### 在独立进程读包和回放

发布后再安装运行环境。`-I` 隔离当前目录和 `PYTHONPATH`，用 `COSTMODEL_MODEL_PATH` 显式指定临时发布库。示例复用 F5 的两行输入和硬件，为新增的 ATen 操作补布局和内核规则，给每个内核设置同一份合成服务数据。这里用这些数据核对调用和回放，实际接入时应提供相应硬件和实现的服务依据。

```bash
uv venv --python 3.12 .runtime
uv pip install --python .runtime/bin/python .
COSTMODEL_MODEL_PATH="$PWD/bundles" .runtime/bin/python -IB - <<'PY'
import json
from importlib.util import find_spec
from pathlib import Path

from costmodel.common.contracts import Failure
from costmodel.prediction import CostModel

assert find_spec("torch") is None
cm = CostModel()
bundle = cm.load({"name": "DemoProjection", "version": "v1"})
if isinstance(bundle, Failure):
    raise RuntimeError(bundle)
assert bundle.fingerprint == Path("expected.txt").read_text()

raw = json.loads(Path("tests/fixtures/inputs/f5.json").read_text())
del raw["task"]["model"]
catalog = raw["catalogs"]
for op in sorted({n.op for n in bundle.graph.calls if n.op.startswith("aten.")}):
    catalog["layouts"].append(dict(id="layout-" + op, version=1, op=op))
    catalog["kernels"].append(dict(id=op, version=1, op=op, discrete=dict(slots=1)))
catalog["performance"] = dict(version="v1", mode="theory")
for kernel in catalog["kernels"]:
    kernel["stages"] = [dict(totals={"g0.BF16": 60}, peaks={"g0.BF16": 1000},
                             effective={"g0.BF16": 60})]

result = cm.predict(bundle, {}, raw, dict(window="drain", budget={"candidates": 1}))
if isinstance(result, Failure):
    raise RuntimeError(result)
plan = result.plan
assert cm.replay(result.prepared, plan.base, plan.schedule) == result.evaluation
print(result.status, result.evaluation.step_ns)
PY
```

预期输出为 `ESTIMATED 8`，单位为 ns。进程已核对模型包指纹、单候选预测和完整调度锁回放。若把该模型绑定到只有 1 行的负载，`prepare` 会在 `DemoProjection/v1.tokens` 返回 `shape_guard`，要求范围为 2 到 1000。可在 [test_joint_to_daily_prediction](../../../tests/test_operator_reuse.py) 中复核负载与标签的同步修改。

## 接入实际模型

以训练源码和算子定义为依据。先在隔离副本中验证，再把经审核的模型文件加入源码树。

1. **确定逻辑边界**。从分布式包装中还原完整数学结构，记录参数归属、冻结和共享关系、缓冲区、随机源及显式通信。对路由记录 top-k、容量、裁决顺序、溢出、填充、合并和逆索引。逻辑边界无法确定时，报告首个缺口并停止接入。
2. **声明输入与损失**。按 `forward` 的参数顺序给出 `TensorSpec(shape, dtype, differentiable)`。索引等离散输入关闭求导。固定维度用整数，动态维度用 `Extent`，在模块的 `shape_ranges` 中声明对应范围，输入符号下界至少为 2。首个输入默认以固定首维约束 `tokens`。转置输入可声明 `TensorSpec((6, 4), axes=("feature", "tokens"))`，表示 4 行、6 个特征。其余输入逐项标明 `tokens` 或 `supervised` 所在轴，固定静态输入留空。损失在 `forward` 中计算，`loss` 字段标识其定义。
3. **核对联合图**。只用 CPU 虚拟调用。核对有序端口、保存值、存储区间、各参数的梯度贡献和状态版本。检查重算恢复、共享权重归并及一次更新。用虚拟张量和独立的小规模算例核对工作量。无法证明的分支、原地修改或缺失的梯度需回到首个源算子处理。
4. **补齐算子**。需要时补充分解，或用 `torch.library` 注册 Fake 和 Autograd。黑盒反向按真实输出与逆索引连接。另在运行时注册表声明算子版本、能力和工作量，并补全布局、内核与服务目录。缺少工作量时检查 `missing_work`，保留 `PENDING` 诊断。[算子扩展](../../../USAGE.md#复用或扩展算子)
5. **发布并复查**。`model_name` 默认取模块类名，`model_version` 默认为 `v1`。工厂、结构或注册语义改变时建立新版本。同名同版本的多份签名须在同一次 `publish(bundles, Path("bundles"))` 中传入。需要默认结构时用 `defaults` 指定。该操作会覆盖此版本的清单和图文件。审核完临时目录中的两份文件后，用 `COSTMODEL_MODEL_PATH` 指向联合图发布库并在干净进程复核。

### 核查局部形状和工作量

从普通负载的 `prepared.graph.metadata["row_axes"]` 核对输入、转置视图和反向端口的行轴及来源。参数及其梯度即使与输入等高，也按各自的参数布局处理。逐卡检查 `effectiveWork` 以及服务键的 `strides`，标量扩展成二维梯度时两个步长均为 0。分片计划遇到 `row_layout` 时，按节点和原因检查改变行轴的切分或变形。

检查跨行求和的消费者。终端损失只为 `ones_like` 提供种子形状时可保留局部和。对于 `(y * y.sum()).sum()`，前向乘法和反向广播都需要完整的和。在 `plan.base.exchanges.calls` 中按 `request.attributes.get("row_sum")` 选择请求，核对每个输出都进入对应消费者。多波输入应先在各卡通过 `Accumulate` 累加，再由 `AllReduce` 汇总各卡。混合参数梯度还要核对复制项只贡献一次。缺少累加实现时补充显式声明 `kinds=["Accumulate"]` 的服务。沿特征轴的局部归约应保留行轴，未注册的维度规约请先按 `missing_work` 补齐规则。

对于 `torch.add` 和 `torch.index_add`，非单位 `alpha` 记入节点属性与服务键。前者按输出元素数、后者按参与累加的源元素数核算，每个元素有一次乘法和一次加法。检查旧包时先比对算子版本、能力和逐节点工作量。旧规则仅在参数文本中记录缩放时，加载返回 `version` 和 `required="recapture"`，需按原始源码重新接入。更换包指纹后重新编译并评估计划。[输入和工作量回归](../../../tests/test_operator_reuse.py)

### 专家容量与重算

测试模型 `routed-rows/v1` 将两个专家的 top-1 路由声明在工厂的 `routing` 中。先对照联合图核定 `ports` 各节点的层、角色和有序端口。首输入为 8 列 BF16，另一输入是保留行索引。符号 `tokens` 与 `accepted.0` 分别表示原行数和容量裁决后保留的行数，两者都支持 2 至 8。按逻辑位置和槽号依次裁决，设置 `capacity=2` 和 `overflow="drop"` 时，每个专家保留前两行。前向选取和反向散回共用原槽号。检查用例对照均衡、热点和容量限制下的逆映射、逐卡行数及四向传输量。[工厂与公开入口用例](../../../tests/test_operator_reuse.py) · [模型结构](../../../tests/fixtures/models/routed-rows/v1/model.yaml)

带随机源或可变缓冲区的联合图要检查 `graph.metadata["mutations"]`。逐项比对旧值、新值和版本号。重算指令应保留原随机键与原始状态输入，恢复端口见 `restore`，重算抑制的写入见 `suppress`。检查完成事件中每个状态仅由原计算触发一次 `Commit`。[状态接入](../../../costmodel/model/torch_capture.py) · [重算依赖](../../../costmodel/planning/recovery.py)

用不等长的两个输入槽分别核对写前读取、中间写值、最终写值及随机抽样。对照 `invocation_ports` 与每个 `Aggregate` 的输入，按单个权重元素手算各波梯度。CP 组内只计一次调用项，静态正则项每次更新只计一次。同时检查前向行和的作用域和重算后每次写入的提交次数。一个张量供多个乘法使用时，检查 `adjoint_sources` 里的反向输出、读口和前向来源是否引用同一保存值。对共用求导序号的多个算子，沿实际可微路径核对来源。在多个有效来源之间无法区分时，读口标记为 `None`，按 `row_layout` 诊断检查作用域。对全更新项和本次调用项分别手算前向值，再核对共享参数累积的总梯度。若有广播，逐一核对反向缩并前的行轴和特征轴，并检查每个行和的通信成员与波次。

接入计数型行块时，核对 `row_inputs` 中参与分块的用户输入均以第 0 维为 token 轴。用两维等长的反轴输入做负例。对动态行数，选守卫范围内的两个序列长度，与各自的定长图对照端口、工作量和重放结果，再用越界长度检查 `shape_guard`。将 `tile_axes` 与原 ATen 调用的维度实参逐项核对。旧任务在 `graph.shape` 或 `graph.tile_axes` 提示 `prepare` 时，先在无 Torch 环境用原包重新准备。只读缓冲区检查原存储、偏移与分块读取范围。遇到 `row_state` 诊断时，改用普通图核验状态写入。

对照原始模块的参数和缓冲区逐一核实底层存储，包括未用和冻结参数。给裁切前缀、非零偏移、转置和只读广播各做一次独立容量与访问检查。分别将首维、中间维和末维设为零，检查空视图保留底层字节数、原偏移，读取与写回为零字节。用非空越界视图作负例。可写视图须能证明每个地址只对应一个元素。相同底层存储上存在多名可写参数时，先明确唯一更新者。声明模型、损失和输入时保留 D01 类型，尤其检查布尔开关与计数。

核对 `graph.metadata["tensors"][value]` 的 `storage`、`storage_bytes`、`stride` 和 `offset`。只读共享视图的容量计一次，读写区间按各自坐标计算。旧包缺少 `storage_bytes` 时按原源码重新接入。即使缓冲区从零偏移连续读取，它也可能只是更大存储的前缀。可变缓冲区还需检查 `graph.metadata["mutations"][name]["history"]`。接入时使用 FakeTensor 的版本变化与追踪标记确定每次写入的真实输出，并按参数顺序保留原读口。缺少这条版本链时重新接入。参数与缓冲区共用同一底层存储或 AOT 无法确定可变别名写入顺序时，先明确唯一写入者及其视图，再接入。

拼接、逐元素和广播端口应按真实输入顺序检查 `instruction.stages` 的形状、类型、步长，并对照 `instruction.cost.accesses` 的读取区间。恢复随机流用的依赖独立于数学参数。多次原地写入形成的中间值按真实依赖连接，最后一次写入每波提交一次。至少各跑一组单波、多波和显式重算，检查每个 rank 上的 `state_commit` 事件与 `Publish` 的先后。[核对方法](../../../USAGE.md#状态与分片检查)

## 审查文件和处理缺口

内置模型检查 `model.yaml` 和公共块引用。外部联合图包及本地缓存通过 `manifest.json` 记录版本、签名和图文件的 SHA-256，`graph.jsonl` 保存图数据。审查外部包时逐项核对来源、算子版本和包指纹。[读写实现](../../../costmodel/model/model.py) · [捕获实现](../../../costmodel/model/torch_capture.py)

| 诊断 | 处理方法 |
| --- | --- |
| `missing_bundle`、`ambiguous_version` | 根据 `location` 和 `required` 检查名称、版本、完整签名及文件是否存在 |
| `digest_mismatch`、`version` | 成对恢复清单和图文件，核对包格式、算子定义或接入环境的 Torch 版本 |
| `version` 位于 `prepared.schema` | 用原任务、硬件和服务目录重新调用 `prepare` 生成 `D03.v2`。已通过校验的模型包可直接复用 |
| `shape_guard`、`unproven_guard` | 依据源码和输入范围修正负载或模型声明，扩展范围时重新接入 |
| `ambiguous_gradient` | 按 `capture` 路径定位联合图节点，核对原始求导序号、前向输入和反向端口，确认每个反向矩阵乘有唯一来源后重新接入 |
| `missing_semantics`、`missing_work` | 检查源算子的虚拟实现、反向、工作量及错误位置。绑定后同时查 `prepared.graph.gaps` |
| `static`、`uncovered` | 静态包需要显式允许条件估算。缺少服务覆盖时按实现与设备补充依据，检查 `reasons` 与正式资格 |

迁移旧 `ModelBundle.v1` 时，先在原版本中校验算子注册和模型包，再逐项核对显式前反向图、端口、梯度贡献、共享、别名及状态。证据完整时，将逻辑图、结构与覆盖信息按新格式封装并校验。无法证明等价时，从可审阅的训练源码显式重捕获。日常加载遇到缺口时返回诊断，接入流程由开发者单独发起。
