# 训练 Cost Model 使用说明

[简介与快速开始](README.md) · [架构与源码导航](DESIGN.md)

第一次使用可先跑[原生单卡样例](#从训练配置估算步时与显存)，得到 7 ns 的合成步时。估算 Flash 的步时、显存和吞吐时，从[计数型输入](#单配置预测)开始。两种输入都在 CPU 上编译和仿真。

| 任务 | 章节 |
| --- | --- |
| 选择模型或复用已发布的包 | [接入和复用模型包](#接入和复用模型包) · [复用或扩展算子](#复用或扩展算子) · [组合边界与融合](#组合边界与融合) |
| 配置 Flash | [训练配置](#训练配置) · [变长打包](#变长打包) · [模型选项](#模型选项) · [读取结果](#读取结果) |
| 核算计算量、资源和通信 | [混合精度与逐算子审计](#混合精度与逐算子审计) · [硬件、服务与调度](#硬件服务与调度) · [独立原语测量](#可选的独立原语测量) · [跨块依赖与分段通信](#跨块依赖与分段通信) |
| 搜索、迁移和复现 | [搜索与比较](#搜索与比较) · [调度预算与回放](#调度预算与回放) · [旧配置迁移](#旧配置迁移) · [缓存与中断恢复](#缓存与中断恢复) · [导出与复现](#导出与复现) |
| 检查仿真与安装 | [检查计划列和回放](#检查计划列和回放) · [读懂结果](#读懂结果) · [查询和保存仿真记录](#查询和保存仿真记录) · [复核与排错](#复核与排错) · [源码测试](#源码测试) |

从仓库根目录执行下面的安装命令。后文以 `tools/costmodel` 为工作目录，使用 Python 3.12 及以上版本。安装时会一并安装 PyYAML 6.0.3、OR-Tools 9.15.6755 和正式模型。日常预测、搜索和回放均可在无 PyTorch 的进程内完成。

源码安装会编译 C++20 扩展，构建依赖见[安装说明](README.md#运行第一个预测)。修改 `native/` 后重新安装，使 Python 源码与扩展匹配。已有匹配的 wheel 时，可将下方的 `pip install .` 换成 `pip install 路径/文件名.whl`。

```bash
cd tools/costmodel
python3.12 -m venv .venv
source .venv/bin/activate
python3 -m pip install .
```

## 接入和复用模型包

1. **读取已有模型**。调用 `CostModel().load({"name": "DeepSeek-V4.1-Flash", "version": "v1"})`，也可用兼容名 `flash`。`v1` 是模型版本，`ModelBundle.v2` 是包格式。加载器将默认值和请求参数合并，结合损失与输入签名选择结构。出现 `ambiguous_version` 时补上版本和结构参数。[Flash 结构](models/DeepSeek-V4.1-Flash/v1/model.yaml)
2. **接入新结构**。按[生成 Model IR](#生成-model-ir)提取结构并核对公共算子映射。使用结构配置、meta 参数及声明过的逻辑模块。Trace 禁止加载真实权重、读取并行布局和采集底层执行算子。旧联合图仅作历史输入读取。
3. **验证发布物**。新结构在独立进程重载 YAML，核对包指纹与性能语义。使用已有联合图包时，版本目录中 `manifest.json` 记录结构签名、版本、摘要和图索引，`graph.jsonl` 存放图数据。通过 `COSTMODEL_MODEL_PATH` 指定联合图发布库，在日常环境核对模型摘要。旧 `ModelBundle.v1` 需要经过审核的 v2 发布物，或从原源码重新接入。CLI 只接受当前格式。

正式库位于 [models](models/)。每个模型版本用一份 `model.yaml` 描述结构，加载后按 `bundle.graph.calls` 查看逻辑调用、阶段和算子。

| 要找的文件 | 路径或入口 |
| --- | --- |
| 正式模型与公共块 | [DeepSeek-V4.1-Flash/v1/model.yaml](models/DeepSeek-V4.1-Flash/v1/model.yaml) 和 [models/operators/](models/operators/) |
| 源码回归请求 | [tests/fixtures/inputs/](tests/fixtures/inputs/) 下的 `f5.json`、`absolute.json`、`precision.json`、`row-block.json` |
| 测试模型 | [tests/fixtures/models/](tests/fixtures/models/) 下的 `F5/v1/model.yaml` 等。F5 命令需指定该库，Flash 请求直接使用正式库 |
| 展开后的图 | `$COSTMODEL_CACHE_DIR/<缓存键>/`，默认根目录为 `~/.cache/costmodel`。由加载器管理 `manifest.json` 与 `graph.jsonl` |

```bash
python3 -B - <<'PY'
from costmodel.prediction import CostModel

bundle = CostModel().load("DeepSeek-V4.1-Flash")
for node in bundle.graph.calls[:10]:
    print(node.id.index, node.phase, node.op)
PY
```

`COSTMODEL_MODEL_PATH` 指向库根目录，其下按 `<模型>/<版本>/` 组织。多个路径按系统路径分隔符分开，按顺序查找，最后查正式库。首个匹配名称或别名的库负责该模型的全部版本。一个版本目录放 `model.yaml` 或外部发布的联合图包，两者并存会返回 `conflict`。

编辑 `model.yaml` 时，映射键须为唯一的非空字符串，公共结构用 `use`、`extends` 或 `repeat` 复用。YAML 别名会触发 `yaml_alias`。层号从 0 开始，`when: [1, 14]` 表示第 2、15 层，列表按升序填写，层号须在当前循环内且不能重复。条件值、变体和规则匹配会区分布尔值、整数和浮点数。[结构解析](costmodel/model/ir.py) · [条件示例](tests/test_model_ir.py)

### 生成 Model IR

源码和 wheel 共用 [Flash 结构](models/DeepSeek-V4.1-Flash/v1/model.yaml) 和 [公共块](models/operators/)。在 `tools/costmodel` 目录执行下面的命令，可核对两个名称对应的模型指纹。

```bash
python3 -B - <<'PY'
from costmodel.prediction import CostModel

cm = CostModel()
bundle = cm.load("flash")
assert bundle.fingerprint == cm.load("DeepSeek-V4.1-Flash").fingerprint
print(len(bundle.graph.calls), len(bundle.graph.parameters), len(bundle.graph.values.aliases))
PY
```

默认 Flash 输出 `3899 586 161`，依次为调用、参数和别名数。`bundle.fingerprint` 标识模型包。磁盘缓存键还包括公共块、选中签名、编译实现、算子能力和实现类的继承链。修改 YAML 后重新加载即可。修改 Python 实现（包括继承的反向规则）后启动新进程。磁盘缓存损坏时加载器会重建，目录不可写时仍可在内存中编译。[缓存实现](costmodel/model/cache.py)

按来源选择下面一组安装和捕获命令，将输入路径替换为本地文件。输出路径的模型名和版本写入 YAML，已有版本会被拒绝。

```bash
python3 -m pip install '.[transformers]'
python3 -m costmodel.model.capture transformers /path/to/config.json library/MyLlama/v1/model.yaml

python3 -m pip install '.[ms-swift]'
python3 -m costmodel.model.capture ms-swift /path/to/local-model library/SwiftLlama/v1/model.yaml --model-type llama

python3 -m pip install '.[torchtitan]'
python3 -m costmodel.model.capture torchtitan /path/to/args.json library/TitanLlama/v1/model.yaml
```

- Transformers 4.57.6 读取本地配置。MS-Swift 4.1.0 还需本地分词器，`--model-type` 用来指定注册类型。两者使用空权重。Transformers 已验证 BF16、eager、无滑窗和无 dropout 的三种解码器样例，MS-Swift 已验证 Llama。[Llama](tests/fixtures/models/Llama/v1/model.yaml) · [Mistral](tests/fixtures/models/Mistral/v1/model.yaml) · [Mixtral](tests/fixtures/models/Mixtral/v1/model.yaml)
- TorchTitan 0.1.0 读取 Llama 3 的 `TransformerModelArgs`，例如 `{"dim":16,"n_layers":2,"n_heads":2,"n_kv_heads":1,"vocab_size":32,"multiple_of":8,"max_seq_len":16}`。因果 SDPA 按三角区域核算，保留 FP32 逐行统计量，反向重算得分。样本长度受旋转位置表容量约束。

生成后用 `COSTMODEL_MODEL_PATH="$PWD/library"` 指定输出库，在独立进程复核 `CostModel().load("MyLlama").fingerprint`。静态预测需 `allow_static=True`、满长样本及匹配的布局、内核和硬件服务。MoE 还需提供路由负载。遇到 `PENDING` 时按首个缺口补齐语义并复捕。

### 扩展 Attention 和 MoE

优先在 `models/operators/*.yaml` 或自建库的 `operators/*.yaml` 声明公共映射。`match` 匹配模块类，`requires` 限制适用配置，`config` 读取上游字段。`extends` 复用现有结构，`replace` 可以替换算子、输入和属性。模型侧只需引用块名，例如 `residual: [RMSNorm, TrackedMoE]`。[Attention](models/operators/transformer.yaml) · [MoE](models/operators/ffn.yaml)

```yaml
blocks:
  TrackedMoE:
    extends: MoE
    match: [TrackedMoE]
    config: {track: router_statistics}
    replace:
      SoftmaxRouter: {call: SoftmaxRouter, attrs: {statistics: $track}}
```

新核心计算在[公共算子注册表](costmodel/model/operators/__init__.py)登记版本、端口、`infer`、`work`、`vjp` 和切分能力。以 `CausalAttention` 为例，替换 `DenseAttention` 后沿用四个投影，保存张量和反向规则由 `CausalSDPA` 提供。检查方法见[接入技能](.agents/skills/costmodel-intake/SKILL.md)及[小模型用例](tests/test_model_ir.py)。

### 传递模型快照

示例给 F5 的前向投影命名为 `unit`，用内存中的文本演示跨进程传递的快照格式。

```bash
COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B - <<'PY'
import json
from pathlib import Path
from costmodel.common.contracts import dumps, loads
from costmodel.evaluation.exposure import composition
from costmodel.prediction import CostModel, predict

group = dict(path="unit", nodes=[2], inputs={"x": [0, "value"]}, outputs={"y": [2, "y"]})
saved = dumps(CostModel().load(dict(kind="F5", compositions=[group]), loss="sum"))

raw = json.loads(Path("tests/fixtures/inputs/f5.json").read_text())
del raw["task"]["model"]
package = loads(saved)
result = predict(raw, bundle=package, allow_static=True)
print(package.fingerprint, result.plan.fingerprint, result.evaluation.step_ns)
row = composition(result, "unit")
print(row["work"].flops, row["work_ns"], row["union_ns"], row["elapsed_ns"])
PY
```

将 `saved` 写入文件后，可通过 CLI 的 `--bundle` 读取这个模型快照。`load` 根据模型来源展开 YAML 或读取外部包。传入快照时，原生输入省略 `task.model`。计数型 Flash 仍用顶层 `model` 指定策略，其中的结构字段要与包一致。[完整文件示例](#导出与复现)

用同一个包比较设备、并行方案、微批量或精度时，可核对各次报告的 `structure` 是否相同。模型结构、梯度或算子定义变更后需要发布新版本。

`predict(raw, allow_static=True)` 负责读取配置和模型，随后调用 `CostModel.predict(bundle, candidate, environment, policy)`。原生输入的 `training` 对应 `candidate`，`environment` 包含 `task`、`hardware` 和 `catalogs`。模型包发布后，日常预测从[总体架构](DESIGN.md#总体架构)的第二步开始。可按以下顺序检查编译、调度和仿真结果。

1. 绑定模型、样本和优化器，检查 `result.prepared.graph` 的逻辑工作量和依赖。
2. 编译物理指令与资源约束，检查 `result.plan.base`。调度决定设备流、提交顺序及等待，生成 `result.plan.schedule`，绑定后得到 `result.plan`。已有完整锁时，程序跳过首解生成和求解，直接校验并绑定该锁。
3. 从 `result.evaluation.records` 检查仿真中的实际阻塞和完成时刻。[预测入口](costmodel/prediction.py) · [回放核对](tests/test_offline.py)

普通算子图和行块图共用列式执行计划与 C++ 内核。先从评价中读取步时、峰值和计数，需要解释单个事件时再[查询运行记录](#查询和保存仿真记录)。跨进程续跑使用[事务存储](#缓存与中断恢复)。

### 结构 Trace 与执行计划

`CostModel().trace("DeepSeek-V4.1-Flash")` 返回 `TrainingGraph`。检查 `calls` 中的层 ID、类型、输入输出与 `parameters` 中的全局形状。该入口只做逻辑形状推断和连线。结构缺失时检查模型声明及参数归属。兼容入口 `load()` 返回模型包，`bundle.graph` 是 D02 规则模板，含符号化求导规则，`bundle.graph.logical_graph` 是可复用的结构视图。两种入口产生的结构视图具有相同指纹。

通过 `costmodel.model.capture.capture_ir` 接入时，工厂在 meta 设备创建空模型，适配器的 `configuration()` 返回模型超参数，`model_name` 和 `model_version` 标识发布版本。用 `draft.source_map` 检查模块对应的公共块，核对 `draft.yaml` 和 `draft.reference.graph`。未注册的模块需要补充逻辑声明，遇到 `PENDING` 请按诊断补齐。也可以直接从 YAML 加载结构。

训练的样本、并行策略与硬件在 Plan 入口绑定。TP 按局部形状计算 Linear 的工作量并安排必要的通信。使用 `result.prepared.logical_graph` 检查逻辑模型，使用 `result.prepared.graph` 检查绑定结果。[计数模型](tests/test_counted.py) · [TP 投影](tests/test_model_ir.py)

`expand_replicas=true` 的规则同构计数任务在单流水阶段、静态理论排空、默认调度等条件下可使用 `RepeatedPlan.v1`。计划的 `template` 包含一个结构周期，`operands` 保存组成员、设备相对地址和存储，`evaluation.records[0].columns` 保存全部 rank 的独立事件。其他布局、调度搜索和锁定计划走原有通用路径。预测从输入到输出计时，超过 300 秒按性能 Bug 处理，600 秒强制终止。详见[仓库规则](../../AGENTS.md)。

## 单配置预测

```bash
python3 -B -m costmodel predict --input tests/fixtures/inputs/absolute.json --allow-static > absolute-result.json
```

[Flash 示例](tests/fixtures/inputs/absolute.json)用 `hardware`、`training` 和 `model` 描述一个固定训练配置。可在顶层添加 `window`、`budget`、`evidence` 和 `microbenchmarks`。一次预测可在该配置内仿真多个调度，最终报告只展示选中的计划。Python 入口为 `costmodel.prediction.predict(config, allow_static=True)`，用 `costmodel.report.summary(result)` 获取报告。CLI 拒绝重复 JSON 键。训练实测步时、阶段耗时和验收记录只用于预测结束后的独立核对。

### 读取结果

| 字段 | 含义 |
| --- | --- |
| `lower_bound_ms`、`limiting_resource` | 逐资源累计工作量除以峰值，结合依赖路径的下界取最大值。见 `resource_lower_ns`，单位 ns。 |
| `upper_tokens_per_second_per_gpu` | 每步物理位置数 × 1000 ÷ 卡数 ÷ 资源下界毫秒数。定长输入按全局批量 × 序列长计算，打包输入用 `packing.physical_positions`。`upper_effective_tokens_per_second_per_gpu` 用有效 token 数作分子。 |
| `step_ms`、`tokens_per_second_per_gpu`、`effective_tokens_per_second_per_gpu` | 给定效率、执行顺序、通信争用和重叠方式下的条件估计。吞吐使用该步耗时作分母。 |
| `stages` | 每个报告 rank 给出 `service_ns`、显存峰值、预算和峰值快照。`replica_factor` 表示同构副本数量。服务时间含可重叠部分。 |
| `critical_path` | 回放中的一条关键路径。`instruction` 记录 rank、阶段和调用，`wave` 标识微批，起止时刻单位 ms。 |
| `status`、`peak_memory_bytes` | 峰值超过预算时返回 `OOM`，步时与可用吞吐为空。若有完整排空记录，`hypothetical_step_ms` 保留忽略容量约束的结果。任一设备峰值未知时，汇总峰值为 `null`。各 rank 预算见 `stages` 中的 `budget_bytes`。 |
| `mode`、`services` | `theory` 使用理论估算，`mixed` 优先使用独立测量，`strict` 要求完整服务覆盖。每项服务带来源、独占时间与资源需求。 |

计数型 Flash 输入默认估算排空的一步。顶层 `window` 可指定 `drain` 或 `steady`，报告的 `windows` 给出实际计时区间。假设见 `assumptions`，合成结果标记 `formal=false`。资格与五项核对见 `qualification` 和 `Q`。

### 训练配置

在 `training` 中填写 `framework`（`titan`、`megatron` 或 `generic`）、`world_size`、`global_batch_size` 和 `sequence_length`。同构组可用代表卡编译，设置 `expand_replicas=true` 展开各副本。

显式展开时，分组服务按同段内的组宽、步长和物理映射确定参与卡。全局规约跨所有流水段。联合组可在服务键的 `participants` 中核查。各卡分别提交，输入就绪后整组申请资源，设备等待结束后共同开始传输。每卡各计一次端点服务，最慢端点完成后才记录可用信号。单线程和浅提交队列可能因等待尚未提交的成员而死锁，此时按实际锁返回 `deadlock`。

展开的上下文窗口按当波文档边界把所需行发给实际消费者，重算重新发送，反向按相反方向传回。对应的发送与接收可在消息和事件中配对。代表卡使用组内最大窗口流量，分组通信按同构成员估算，保留各流水段间的全局规约。

- `tp`、`pp`、`vpp`、`cp`、`ep` 和 `micro_batch_size` 默认为 1。当前支持 TP=1。DP = 卡数 ÷ (PP × CP)，定长输入每次更新的微批数 = 全局批量 ÷ (DP × 微批量)，均需整除。CP 整除序列长度，PP × VPP 整除 40 层，EP 同时整除 384 和每段卡数。
- `effective_tokens_per_step` 默认为每步物理位置数。可传不超过该值的正数，用作有效吞吐的分子。
- `overlap_p2p_comm` 默认开启。设为 `false` 时，跨段发送占用发送卡的全部并发计算槽。`overlap_p2p_comm_warmup_flush` 也默认开启。只关闭后者时，仅在流水线填充和排空期间限制相邻段发送。具体判据为前向已过的微批数或反向剩余的微批数小于发送端之后的逻辑段数。允许重叠时，发送和计算仍可能争用带宽。可用发送区间与本卡计算区间的交集验证重叠，再比较整步耗时。[开关验证](tests/test_prediction.py)
- `forward_prefetch`、`backward_prefetch` 允许提前独立调度该方向的参数收集。`overlap_grad_reduce` 允许该层梯度就绪后立即同步，关闭时等待本卡全部梯度。`overlap_param_gather` 允许更新后的参数发布与本地计算重叠。四项默认关闭。

#### 变长打包

已知实际微批数和位置总量时，在 `training` 中添加 `packed`。例如将 [Flash 示例](tests/fixtures/inputs/absolute.json) 的 `training` 改为 160 卡、PP=10、VPP=2、CP=8、EP=16、全局批量 40，保留序列上限 262144 和微批量 1。此时 DP=2，可把以下字段加入 `training` 描述一次更新。

```json
{
  "packed": {
    "microbatches": 30,
    "positions_per_dp": 5154752
  },
  "effective_tokens_per_step": 10307390
}
```

`microbatches` 覆盖从额定批量推导的微批数。每个 DP 副本的 `positions_per_dp` 含填充，默认按 CP × 微批量为粒度均分。上例的 30 个微批中，前 4 个各 171832 个位置，后 26 个各 171824 个位置，合计每步 10309504 个物理位置。有效 token 数是全局值，缺省取实际物理总数。多步吞吐按各步有效 token 总和除以预测总秒数和卡数计算。

若已知逐微批位置数，在 `packed.microbatch_positions` 中按执行顺序给出整数数组。每一项须为 CP × 微批量的正整数倍，且不超过序列上限 × 微批量。数组长度和总和分别匹配 `microbatches` 和 `positions_per_dp`。输出 `packing.mode` 分别以 `balanced`、`explicit` 标明均分和显式输入，`packing.microbatch_positions` 列出每个微批的实际位置数。逐算子审计的 `microbatch_indices` 给出复用该形状的微批序号。

可用 `packed.microbatch_cp` 按波指定 CP 大小。每个正整数须整除该段卡数。同一波各段按相同顺序把连续 rank 划为等大的组。每卡行数始终等于该波位置数除以静态 CP，乘当波 CP 得到每组位置数，不能超过额定序列长 × 微批量。组数按段内卡数除以当波 CP 计算，整步物理位置数仍为 `positions_per_dp` 乘静态 DP。例如静态 CP=8、段内 16 卡、每波 256 个位置，`microbatch_cp=[8,4]` 对应 2 组 × 256 和 4 组 × 128，每卡每波 32 行。此时可用 `packed.microbatch_head_rows=[0,20]` 声明代表卡每波的监督行数，代替固定的 `model.head_rows`。两数组分别可选，长度均须匹配波次数。

每种形状独立推导注意力、计算、传输和工作区，依次进入同一条流水线。初始化与优化器按每步一次处理。梯度同步频率取决于累积范围和微批数。文档边界按额定 `document_lengths` 的比例映射。稀疏表逐波计算本地引用数，按最大引用数乘波次数估计整步触及量上界，再按表分片副本数汇总，并限制在本卡持有的行数内。每波内的组间负载偏斜、异构组宽、指派变化和数据迁移成本仍待建模。

### 模型选项

`model` 可传空对象采用默认值，输出 `config.model` 给出绑定后的策略。`index_projection`、`engram_projection`、`engram_trainable`、`vision_enabled` 和 `vision_frozen` 用于选择模型包的结构，需匹配已发布的变体。打包负载见 `packing`。

| 用途 | 设置 |
| --- | --- |
| 计算与编码 | `precision` 取 `bf16` 或 `fp8`，`gradient_dtype` 取 `fp32` 或 `bf16`。默认权重和激活常驻 BF16，主权重和优化器状态用 FP32。`weight_comm`、`expert_weight_comm`、`ep_dispatch`、`engram_row_comm` 支持 `bf16`、`fp8`、`fp4`。逐算子声明使用 `precision_policy`。 |
| 梯度与输出 | `gradient_comm` 和 `expert_gradient_comm` 取 `bf16` 或 `fp32`，默认跟随梯度存储类型。`expert_grad_accum` 控制专家梯度累积。`router_precision`、`output_precision`、`output_forward_precision` 控制路由及输出头的数值路径。`moe_output_in_fp32` 选择 FP32 的 MoE 输出。 |
| 专家通信 | `ep_protocol` 取 `assignment`、`rank` 或 `node`，分别按每份分派、按目标卡去重或按节点去重后在节点内分发。EP=1 时，`expert.permute` 直接写入对齐后的本地专家输入，省去跨卡交换。 |
| HybridEP 路由元数据 | `hybrid_ep_metadata=true` 启用变长路由图路径，替代 `dynamic_ep` 的计数交换。EP 组先对 1 个 int64 行数做 MAX 归约，再 AllGather 每卡的布尔路由图。每行每专家 1 B，组内最大行数向上对齐到 16。对称代表卡用本地行数代替组最大值。前向与全层重算各执行一次，反向复用已有句柄。默认关闭。显式展开时各成员等到输入齐备后联合启动。代表卡模式采用同构副本假设。 |
| 专家权重缓存 | `expert_packet_cache_bytes` 为每卡的完整编码包预算。启用时需 `expert_fsdp > 1` 且 `expert_weight_comm="fp4"`。按末层优先缓存，前后向通信编码不同则重新收集。 |
| 优化器与存储 | `optimizer` 取 `adamw` 或 `muon`，`muon_steps` 控制迭代数。`fsdp` 和 `expert_fsdp` 默认分别在整段和同专家副本内分片。`optimizer_shard` 开启优化器分片。`keep_dense_layers`、`keep_expert_layers` 从末层起保留展开权重。`dense_across` 允许跨微批保留普通权重，需 `keep_dense_layers > 0`。`dense_grad_accum` 控制普通梯度累积。 |
| 普通梯度累积范围 | `dense_grad_accum=true` 时，`dense_grad_scope` 默认 `all`。选 `transformer` 时，仅 40 个解码层的普通 FSDP 组跨微批累积，分片的嵌入层和分类头每个微批都执行 ReduceScatter。 |
| 重算与负载 | `recompute` 取 `none`、`selective` 或 `full`。`document_lengths` 给出每条打包序列内的文档长度，总和为序列长。`attention_padding` 控制稀疏槽补齐，`index_cache` 控制索引缓存。`dynamic_ep` 计入计数交换，`expert_alignment` 控制专家行数对齐。 |
| Engram 与视觉 | `engram_shards`、`engram_trainable` 控制表分片及训练。`engram_offload` 取 `none`、`optimizer`、`full`。卸载时分别计入 PCIe 搬运和主机优化器的计算、访存。`vision_grids` 为每幅图的 patch 高宽对，均为 3 的倍数。`vision_enabled`、`vision_frozen` 控制视觉模块和冻结策略。 |
| 词表头选行 | `model.head_rows` 为单卡每微批中标签不等于 −100 的行数，缺省时投影全部本地位置。空片设为 0，该分片投影矩阵乘法工作量为零。 |
| 联合投影与交叉熵 | `joint_ce=true` 按原地写入概率、反向再次更新且另存整张梯度的实现计费。用 `loss.grad` 的 `backward.output` 声明梯度精度，用 `head.output` 的 `dx.output` 声明矩阵乘输出，随后转换至隐藏状态精度。缺省采用分离节点。 |
| 分块词表头 | 启用 `joint_ce` 后，`head_chunk_rows` 可指定每块最多处理的监督行数。默认 0 表示整批。正值限制 logits、梯度与按行转换的驻留量，计入重复读权重和分块累加权重梯度的开销。各块按聚合服务计费。 |
| 双 mHC | `dual_mhc=true` 选择带独立注意力和前馈混合的 v2 结构。原有 v1 包继续使用各自的参数和结构声明。 |
| 分块投影 | `stream_projection_tile_bytes` 为 FP32 输入转换和直接梯度共用的分块预算。要求双 mHC、`ordered_sublayers` 与 FP32 参数梯度。沿逻辑 Linear 的行轴分块，保存逆 RMS，按实际行数计费。 |
| 因果索引 | `index_query_tile_rows` 指定分块行数。可用 `index_documents_by_dp` 为各副本提供文档长度列表，要求每个副本有一条打包序列。对各 CP 切片分别计算因果界、选择、索引排序、文档地址回填和临时空间。索引包按 int64 保留至稀疏槽位构造。 |
| 稀疏 MQA | `sparse_query_tile_rows` 指定查询分块行数，要求开启槽位补齐和融合反向。`sparse_kv_access` 可取 `streaming` 或 `resident`，用于比较全局访问逐次穿透 HBM 和理想驻留两个边界。 |
| 调度与缓存 | `ordered_sublayers` 约束层内原始计算与重算顺序。`halo_all_gather` 切换窗口边界交换。`expert_prefetch_slots` 限制专家包在途数量。FP4 包优先使用设备缓存，剩余按 `expert_packet_host_bytes` 放到主机。`combine_host_layers` 与 `combine_host_bytes` 一起启用前缀层输出的异步写出与恢复。 |
| 残差保存 | `stream_checkpoint_layers` 为升序的层输入编号，首个可选值为 1。单流水段、双 mHC 且全重算时可用。`stream_checkpoint_depth` 限制连续恢复深度，`stream_factor_cache_bytes` 为设备驻留预算。`stream_checkpoint_codec` 支持 `bf16` 和 `exponents`，后者按成功编码的容量上限计费。 |
| 稀疏注意力反向 | `fused_sparse_backward=true` 在同一内核中重建一次分数并输出查询、局部 KV 和可选压缩 KV 梯度。采用原生输入与输出精度，各梯度按各自的使用者释放。默认分别调度。 |
| 专家梯度 | `expert_owner_exchange=true` 选择分片组内 AllToAll，再由归属卡对完整接收区求和。启用 `training.overlap_grad_reduce` 后，按桶等待全部本地写入者，依次提交打包、交换和本地归约。理论设备提供独立的梯度流，显式流配置以设备声明为准。累积后才进行交换的梯度仍在同步阶段处理。 |
| 专家重放 | `expert_checkpoint_tail` 指定保留派发激活、FP32 概率和合并结果的尾部层数，需全重算和可复用的派发句柄。设备驻留层与 `combine_host_layers` 主机缓存前缀互斥。 |
| 节点内返回 | `expert_return_tile_columns` 指定每个对称信箱分块的列数。要求使用紧凑路由、节点内 EP、共享专家、FP32 求和，所有合并结果均有重放缓存。每块按实际有效分派数发布，组内同步完成后归并。 |
| 专家投影 | `expert_gate_up=true` 将路由专家 gate 和 up 合为一个双宽投影，矩阵组以 [专家, 输出, 输入] 给出，Muon 按两个半宽矩阵分别更新。物理投影名为 `expert.gate_up`，两个源投影的精度需要兼容。缺省按独立投影执行。 |
| 索引投影 | `index_projection="latent"` 从低秩查询生成各头 Q，另投影头权重。每个 KV 源从压缩潜在向量投影一份各头共享的 K，后层复用。默认 `hidden` 从隐藏状态投影独立的各头 Q 和 K。 |
| Engram 投影 | `engram_projection="concat"` 为短历史补齐哈希槽，把 24 个 256 维表项拼接，投影至各流的键和共享的值。默认 `sum` 先合并有效表项，再投影至隐藏宽度。 |
| CP 分割视觉 | `vision_local` 填每卡每微批的 `patches`、`merged_rows` 和可选的 `attention_pairs`（本卡各图 patch 数的平方和，按单头计）。另填整组每微批的 `vision_total_rows`，留空 `vision_grids`。有图但缺少配对数时，视觉注意力配对 FLOP 按零计，需补齐该项才可比较完整工作量。 |

CP 按连续均分切片估计滑窗。代表卡取各边界所需的文档内最大补行数，展开时分发送端和接收端逐项计算。使用 `vision_local` 时，全组投影工作量按 `vision_total_rows` 计算，其他视觉工作量按本卡外推。CP 大于 1 且组内有图时，所有卡都参与一次 `vision.features` AllReduce，包括本卡无图的情况。`vision_frozen=false` 时反向再做一次同形的 `vision.features.grad` AllReduce。全组无图时仅计视觉常驻状态。

### 混合精度与逐算子审计

运行[完整混合精度示例](tests/fixtures/inputs/precision.json)，或在 Python 中读取 `summary(result)["precision_audit"]`。

```bash
python3 -B -m costmodel predict --input tests/fixtures/inputs/precision.json --allow-static > precision-result.json
```

`model.precision_policy.default` 为各方向提供通用策略，`operators` 用算子名或末尾带星号的前缀选择算子。按框架默认值、模型默认值、由短到长的匹配前缀、精确算子名、实例声明的顺序覆盖。支持 `forward`、`dx`、`dw`、`recompute`、`backward`、`setup`、`sync`、`optimizer`。重算在每层策略内继承前向设置，再应用 `recompute` 的覆盖。线性投影的 DX 和 DW 用前向名选择。

`inputs` 中的端口名需匹配该方向的实际输入。通配策略按命中实例的端口并集校验，重算沿用前向端口。

- `inputs` 以输入端口为键。`storage` 指定读取前需要的存储类型，`format` 指定中间表示，从上游实际表示开始编译。例中 `attention.q1` 将 BF16 输入转成 E4M3，用原生 FP8 GEMM。`expert.gate` 把权重量化为 E2M1，再解码回 BF16 参与计算。
- `compute` 指定实际计算类型，`accumulate` 可独立选 `fp16`、`bf16`、`fp32`，默认 `fp32`。`tf32` 计算按 FP32 输入宽度计费。`bf16x3` 将操作数拆成两个 BF16 分量并发射三次 BF16 矩阵乘法，峰值按实际发射的 BF16 与指定累加类型匹配。`native_inputs` 保留未显式编码的输入类型，适用于内部扩精的向量算子。
- `output` 指定输出表示，`communication` 指定传输表示。二者都可用格式字符串或含 `format` 的对象。例如 `expert.dispatch` 在发送前编码并在接收后解码。跨流水边界用 `pipeline` 区分前向激活与反向梯度。
- 低精度格式支持 `e4m3`、`e5m2`、`e2m1`，`fp8` 和 `fp4` 分别默认 E4M3、E2M1。按切分后的实际末两维分组，`group` 为每组列数，`group_rows` 为行数，默认 1×128。`scale_dtype` 支持 `fp32`（默认）、`fp16`、`bf16`、`ue8m0`、`e4m3` 和 `none`，也可用 `scale_bytes` 给出宽度。`pad=true` 补齐分组，`alignment` 对含尺度的整个缓冲按字节对齐，默认 1。更换编码、尺度或分组会重新转换。
- BF16、FP16、FP32 的 `alignment` 只增加分配空间，低精度打包读写包含填充。保存激活和重算工作区按实际输出编码计费，例如将专家输入改为 FP32 会增加相应的保存或重算字节。
- `fuse=true` 消除中间转换缓冲的读写，保留转换指令和最终边界读写。可逐输入覆盖。`reuse_inputs=true` 在本微批复用同一值的转换，`cache_weights=true` 在一次更新内复用同一版本和分片的权重转换。缓存占用计入显存。Flash 入口在每个块内跟踪这些标识。
- `inputs` 的单个操作数可用 `materialize_qdq=true` 声明独立量化再反量化内核。寄存器内完成 FP4 或 FP8 量化与恢复，只将恢复后的稠密结果写回显存供后续矩阵乘读取。若还需要真实转置复制，另加 `transpose_copy=true`，按一次完整读写和两份同时存活的结果计费。纯视图转换省略该字段。两项均要求稠密计算输入，并与该操作数的 `fuse=true` 互斥。

`precision_audit` 每条记录用 `pp_rank`、`layer`、`precision_id` 定位。查看 `name`、`phase`、`inputs`、`compute`、`accumulate`、`output_encoding` 和 `wire` 可核对实际精度。`conversions` 按执行次序列出 Cast、Quantize、Pack、Unpack 和 Dequantize 等操作。每条转换提供指令计数、读写字节、尺度和填充字节。`workspace_bytes` 按同时存活的临时分配计算峰值，`cache_bytes` 和 `weight_cache_bytes` 为新增缓存。命中时 `reused` 和 `producer` 指向前次转换。

联合 gate 和 up 投影时，核对两条输入转换链及共同的主计算。跨次复用只会命中已成功编译的转换。[联合投影回归](tests/test_counted_precision.py)

`conversion_bytes` 和 `conversion_instructions` 对应单次模板。展开次数见 `microbatch_indices`。按 `services` 的原语键检查转换输入、输出编码和实际单次服务。多微批累积从第二个微批开始读取旧梯度，在本地 DW 或分片 ReduceScatter 后计入额外读取与加法。

### FP32 矩阵乘法的 BF16 分解

在已知矩阵乘法采用三分量分解时，对相应的投影或优化器矩阵独立配置 `compute="bf16x9"` 和 `accumulate="fp32"`。以下片段可放入 `model.precision_policy.operators`，将输出投影的输入梯度和权重梯度设为这条路径。

```json
{
  "head.output": {
    "dx": {"compute": "bf16x9", "accumulate": "fp32", "output": "fp32"},
    "dw": {"compute": "bf16x9", "accumulate": "fp32", "output": "fp32"}
  }
}
```

编译器先将每个矩阵操作数转换为 FP32，再按每元素三次转换和两次残差相减估计 `SplitBF16`。假定每个分量读入一次后在九组乘积间复用，主算子的 BF16 FLOP 为原来的九倍，共用 FP32 累加器。默认物化的三分量占每元素 6 B，融合时设置 `fuse=true` 以按寄存器内拆分计费。实际分块、缓存和拆分融合程度仍取决于实现。向量算子不支持这种分解。可在审计行检查 `components`、`products`、`workspace_bytes`。同一配置的其他矩阵可继续选用 `tf32`、`bf16x3` 或直接按 `bf16` 计算并用 FP32 累加。

### 硬件、服务与调度

简写硬件配置用总带宽建模，`hardware.shared_hbm` 可省略或填 `true`。如需区分读写，在显式设备描述中分别设置 `hbm.read` 和 `hbm.write`，并将 `hbm.shared` 设为 `false`。例如 F5 的读、写带宽各为 32 B/ns。[设备示例](tests/fixtures/inputs/f5.json) · [带宽测试](tests/test_traffic.py)

主机有优化器工作时，在 `hardware.host_service` 提供每节点的 `fp32_Gflops` 和 `memory_GBps`。两项均为正数，由节点上的参与 rank 均分。缺少服务时结果为 `PENDING(missing_service)`。例如合成测试用 `{"fp32_Gflops":1024,"memory_GBps":320}`。[主机服务与梯度统计测试](tests/test_offline.py)

计数型更新在各流水段同步结束后按参数所有权统计梯度范数和溢出，稀疏表按触及行数计算。梯度读取使用配置的 `gradient_dtype`。各段的 FP32 统计量和布尔标志共 5 B，归约结束后才启动优化器。

`hardware.gpu` 选择下表的稠密峰值。其余键可在 `hardware` 中覆盖。GB 和 TB 用十进制，GiB 用 2³⁰ B，互联速率取单向值。以下是[项目内置的硬件参数](costmodel/hardware/specification.py)。

| 键与单位 | H200 | B300 |
| --- | ---: | ---: |
| `sm_count`，条件假设 | 132 | 148 |
| `bf16_tflops`、`fp8_tflops`、`fp32_tflops`，TFLOP/s | 989.5、1979、67 | 2250、4500、75 |
| `fp4_tflops`，TFLOP/s | 仅支持编码或解码 | 14000 |
| `memory_gb`，GB | 141 | 270 |
| `hbm_GBps`，GB/s | 4800 | 7700 |
| `nvlink_GBps`，GB/s | 450 | 900 |
| `pcie_GBps`，主机单向 GB/s | 64 | 64 |
| `nic_gbps`，每卡 Gb/s 假设 | 400 | 800 |

B300 主机带宽按 HGX 的 8 条 Gen5 x16 上行链路分摊，每卡每方向按标称 32 GT/s × 16 ÷ 8 计。主机拓扑不同时可覆盖 `pcie_GBps`。[NVIDIA HGX 参考架构](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components)

可为 `gpu` 指定其他设备名，同时提供上表除 `fp4_tflops` 外的全部参数。设备参数是可覆盖的分析条件。默认有 2 条通用流、每个 rank 有 1 条主机提交队列、2 个共享提交槽，最多 2 个并发内核。`queue_depth` 表示每个 rank 从开始提交至设备准入期间可同时持有的槽位总数。增加主机队列或设备流不会增加槽位。用 `streams`、`host_queues`、`queue_depth`、`concurrency` 和 `dma` 设置流数量、提交队列数、共享槽位数、并发数和复制引擎数量。默认每个 SM 可驻留 32 个块、2048 线程、64 个 warp、65536 个寄存器和 65536 B 共享内存。用 `sm_limits` 和 `block_limits` 中的 `threads`、`warps`、`registers`、`shared` 分别覆盖每 SM 和每块上限，`sm_limits.blocks` 设置驻留块数。

`hardware.implementations` 依次按原语名、通信种类和族名查找声明。默认 `compute` 使用全卡 SM，`collective` 使用一个 SM，`p2p` 使用 DMA。内核默认各 SM 一个 CTA，每 CTA 128 线程、每线程 32 寄存器、每 CTA 共享内存 4096 B。计算峰值按 `sm / sm_count` 缩放。`blocks` 是总块数，`cooperative` 要求同时驻留，`exclusive_sm` 使每个 CTA 独占一个 SM。DMA 使用复制引擎。两种通信都会占用端点带宽。下例声明一个 8 SM 条件设备的部分资源。

```json
{
  "gpu": "H200",
  "sm_count": 8,
  "streams": {"generic": 2},
  "dma": {"transfer": 2, "H2D": 1, "D2H": 1},
  "implementations": {
    "compute": {"sm": 6, "exclusive_sm": true},
    "collective": {"transport": "kernel", "sm": 2, "blocks": 2, "threads": 128, "registers": 32, "shared": 4096},
    "p2p": {"transport": "dma", "engines": "transfer"}
  }
}
```

将上述对象赋给计数输入的 `hardware`。在 `summary(result)["services"]` 逐项查看 `key.implementation`，用完整仿真核实可重叠时间。对照 6+2、6+3 个独占 SM 与 DMA 的小图见[通信争用测试](tests/test_traffic.py)。

显式分块的模型包可通过 `predict(raw, bundle=bundle, allow_static=True)` 使用 `hardware.device`、`hardware.topology` 和 `hardware.service` 三份明细。也可用 `counted_environment(raw, bundle)` 得到 `training` 和供 `CostModel.prepare` 使用的参数。设备明细声明卡数、容量和预留字节、SM 与 CTA 上限、计算和复制引擎、流序列及提交开销。拓扑声明节点大小、卡端口与节点共享端口带宽和延迟。服务明细按原语给出所需 SM 数、FLOP 和 HBM 字节数，DMA 声明可用的传输字节数与两端读写次数。缺少必需服务时返回 `PENDING(missing_service)`。按声明扩展的各卡使用独立显存池。

行块目录按 FP32 计算，其他计算精度返回 `PENDING(missing_service)`。支持节点内全双工交换 `full_duplex_crossbar`、节点间 `nonblocking`、`path_weight=1`、`protocol_header_bytes=0`，每条消息的线上字节数等于载荷。延迟、提交、同步和启动开销使用非负整数 ns。可选的 `topology.rank` 描述映射前的逻辑序号，格式为 `A*pp + B*dp + cp`，其中 A 填入 `world_size // pp`，B 填入 CP 并行度。调整规模时同步修改这两个系数。

内置稠密计算峰值对应 FP32 累加。用 `hardware.dense_tflops` 声明或覆盖单个组合，键为小写的 `计算类型+累加类型`，值为正数，单位 TFLOP/s。执行 FP16、TF32 计算或使用非 FP32 累加时必须提供相应组合。缺少峰值时入口会报出算子名和组合名。可在 `services` 和 `resource_lower_ns` 核对服务键、独占耗时和物理下界。下例使用合成峰值演示 FP16 累加，实际预测时应填入目标硬件的稠密峰值。

```bash
python3 -B - <<'PY'
import json
from pathlib import Path
from costmodel.prediction import predict
from costmodel.report import summary

config = json.loads(Path("tests/fixtures/inputs/absolute.json").read_text())
config["hardware"]["dense_tflops"] = {"fp16+fp16": 100}
config["model"]["precision_policy"] = {
    "operators": {"attention.q1": {"forward": {"compute": "fp16", "accumulate": "fp16"}}}
}
result = summary(predict(config, allow_static=True))
print(result["step_ms"], result["resource_lower_ns"]["g0.fp16+fp16"])
PY
```

`compute_efficiency`、`memory_efficiency`、`network_efficiency` 独立取 (0, 1]，默认均为 0.9。`reserve_gib` 默认每卡预留 4 GiB。预算为容量减预留量。峰值按执行顺序累计已保存的激活、工作区、已取回而尚未使用的包、传输缓冲和常驻状态。权重展开后保留到所有实际参数读者完成。预取增量可按 `prefetch` 分类核对，整步峰值还取决于其他工作区的存活区间。

逐项核对显存时，在 `result.plan.base.storage.objects` 中按 `category` 查看分配，`acquire` 和 `release` 分别指向申请和占用结束所依赖的指令。重算结果、统计量、索引和梯度桶切片各自追踪到所有读者完成。流水发送在载荷同宽且无需编码时可沿用本地实体，编码时从首次写入起保留整包。接收缓冲保留至最后一次解码或使用。多份梯度按原顺序打包，仍在图中的 `GradSum` 位置合并。参数预取和展开共用同一份编码时只分配一次。

`reserve_gib` 会改变可用预算，也可能改变首解队列。比较不同预留量时，分别核对选中的锁和峰值快照。若要单独考察预算，在硬件、输入、实现、依赖和指令身份一致时，用新预算重编译，按新基础计划的指纹重新绑定原队列并回放。核对绑定成功、完整排空时长和峰值后，才能归因到预算。`hypothetical_step_ms` 描述对应计划排空时的耗时。[同队列容量对照](tests/test_prediction.py)

每个算子分别取计算量 ÷ 有效计算峰值和逻辑读写量 ÷ 有效 HBM 带宽的较大值。默认 `gpus_per_node=8`，`node_nic_gbps` 为节点全部网卡单向注入总量，默认按每卡网卡速率乘节点卡数。默认跨节点按卡出口与节点均分出口的较小值计费。分层集合通信按物理参与组划分节点，域内分片后跨域交换，收集过程反向展开。全互换按本地和远端目的数拆分。非均匀组采用平坦跨节点近似。通信计入端点访存，启动开销取零。

当同节点设备可共享上行带宽时，在 `hardware` 设置 `shared_node_nic: true`，使用 `training.expand_replicas: true` 展开全部端点。每次跨机传输同时占用各卡的 `nic.tx`、`nic.rx` 和所在节点的 `uplink.send`、`uplink.recv` 中相应方向的资源。各方向独立竞争，活跃传输变化时对剩余工作重新计价。端点和节点记录同一批字节，统计流量时只取一层。节点内通信只用本地链路。将对称全双工的节点双向合计 GB/s 转成 `node_nic_gbps` 时，先除以 2 再乘 8。每节点的多条轨道聚合为一个收发资源对，节点内具体端口亲和性需要额外的布线数据。

流水段之间按实际输入、输出和版本依赖通信，执行顺序由调度选择或完整锁给定。前后向 PP 传输各计发送端一次逻辑 HBM 读和接收端一次写。预取按实际收集的通信包计入缓冲，跳过已缓存包。解码工作区计在使用权重的层。计算和异步通信可重叠。各操作及通信端点申报读写需求，仿真器在共享带宽、方向端口和设备资源约束下推进。缺少实测计数时，对缓存和并发度的假设只能用于条件分析。

### 可选的独立原语测量

已有独立微基准时，在 `hardware` 中填写设备和软件版本标识 `device_id`、`software_id`，用 `condition_id` 标记布局、缓存、驻留、时钟及功耗条件。用配置文件再次预测，查看报告中 `services` 的键和实际算子形状或通信规格。

在顶层添加 `microbenchmarks`，其中 `source` 固定为 `isolated_microbenchmark`，`points` 是测量记录数组。每条记录的 `key` 填 `services` 的外层哈希字符串。内层 `key` 对象用于核对原语和测量条件。记录还需提供预热次数 `warmup`、计时分辨率 `resolution_ns`、独立重复样本数组 `groups_ns`，以及布尔值 `timestamps=true` 和 `counters=true` 表示已具备时间戳和计数器证据。仅接受独立算子或通信测量。训练步骤、阶段和训练 trace 中的单核耗时均不适用。

每条记录至少预热 5 次，至少 3 组，每组至少 30 次。每个值须达到计时分辨率，组中位数极差不得超过组中位数的中位数的 5%。命中的原语使用该中位数作为独占服务时间（ns），并发仿真时仍受资源争用约束。混合模式下未覆盖项继续用峰值和效率计算。异常、重复、快于物理下界或未匹配的记录会使输入校验失败。提供样本时默认使用 `mixed`，可在顶层设 `evidence="strict"` 检查覆盖缺口。

下面用合成数组验证字段和匹配逻辑。样本由理论耗时取整生成，仅作接口测试。实际测量时将 `groups_ns` 换为各组独立观测值，并按采集时的设备、软件和实验条件填写三个标识。该脚本会执行两次默认预算预测。

```bash
python3 -B - <<'PY'
import json
from math import ceil
from pathlib import Path
from costmodel.prediction import predict
from costmodel.report import summary

config = json.loads(Path("tests/fixtures/inputs/absolute.json").read_text())
config["hardware"].update(device_id="demo", software_id="demo", condition_id="isolated")
catalog = summary(predict(config, allow_static=True))["services"]
key = next(k for k, row in catalog.items()
           if row["key"]["kernel"] == "attention.q1" and row["duration_ns"] > 0)
sample = ceil(catalog[key]["duration_ns"])
point = dict(key=key, warmup=5, resolution_ns=1, groups_ns=[[sample] * 30 for _ in range(3)],
             timestamps=True, counters=True)
config["microbenchmarks"] = dict(source="isolated_microbenchmark", points=[point])
report = summary(predict(config, allow_static=True))
assert report["measured_keys"] == [key]
print(report["mode"], report["services"][key]["source"])
PY
```

## 搜索与比较

单配置预测和搜索使用相同的编译、调度和仿真流程。`CostModel.optimize(prepared, constraints, budget)` 返回搜索结果。要复现单配置，把输入的 `training` 传给 `constraints["training"]`，预算另作第三个参数。下面把两次评估的预算都限制为一个候选，核对计划和完整运行记录。

```bash
COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B - <<'PY'
import json
from pathlib import Path
from costmodel.prediction import CostModel, predict, gain

raw = json.loads(Path("tests/fixtures/inputs/f5.json").read_text())
raw["budget"] = {"candidates": 1}
fixed = predict(raw, allow_static=True)
search = CostModel().optimize(fixed.prepared, {"training": {}}, {"candidates": 1})
key, = search.evaluations
assert fixed.plan == search.plans[key]
assert fixed.evaluation == search.evaluations[key]
after = predict(raw, allow_static=True)
print(gain(fixed, after))
PY
```

两次输入相同，输出增幅为 0。`gain` 计算后一次与前一次有效每卡吞吐之比减 1，乘 100 得百分数。比较改动时，应先核对两份 `Prediction.v1` 的模型、负载和设备条件。缺少有效指标、记录有失败或计划与评价不匹配时返回 `None`。

要搜索原生图的多种训练配置，省略 `constraints["training"]`，把固定选项放入 `fixed`，把可选值集合放入 `domains`。例如 `{"fixed": {"P": 1}, "domains": {"T": [1, 2]}}` 将流水并行度固定为 1，张量并行度还要符合设备数量、切分和实现规则。Flash 在绑定时已确定并行布局，比较不同布局需分别运行预测。

在 `search.outcomes` 查看每个候选的状态。`search.evaluations` 与 `search.plans` 按调度摘要关联。可行或可做条件估算的完整结果按步时、设备原始峰值、调度摘要依次升序比较。正式排名另见 `search.ranking`。`search.best_key` 为 `None` 时，先检查失败原因和预算，再读取计划。

### 调度预算与回放

在输入顶层的 `budget` 或 `optimize` 的第三个参数中设置预算。以下五项按训练配置计算，表中默认值也是上限。

| 参数 | 默认值 | 作用 |
| --- | ---: | --- |
| `per_config` | 8 | 候选仿真次数，最小值为 1。失败的仿真也计入次数。 |
| `combinations` | 32 | 编译前检查的原始组合数，最少 1。 |
| `bases` | 4 | 去重后保留的基础计划数，最少 1。 |
| `solves` | 16 | CP-SAT 调用次数。设为 0 时只评估首解。 |
| `deterministic` | 0.2 | 每次 CP-SAT 调用的确定性时间上限，单位由求解器定义。可设为 0。 |

全局预算中，`candidates` 限制已评估及正在评估的候选总数，`expansions` 限制搜索历史条数，`wall_ns` 限制搜索经过的纳秒数。程序在分派工作前检查这些限额，正在执行的工作可以超过时间上限。

全局限额用非负整数，`deterministic` 取 0 到 0.2 之间的数值，含两端。预算字段拼写错误会返回 `unknown`。在 `SearchSession` 中，`constraints.full` 和 `continue_search` 只接受布尔值。

调度器先构造首解。若某条指令的流选择发生冲突或完整绑定被拒绝，调度器会在剩余求解预算内尝试修复。成功运行后将按仿真暴露的等待和资源争用选择局部窗口。每条主机队列的提交次序、相对固定指令的间隙、流分配和可选等待共同区分候选。CP-SAT 使用一个 CPU 工作线程、种子 42，每个窗口最多调整 64 条指令。提案通过全图校验后才进入仿真。窗口内 `OPTIMAL` 仅表示局部目标达到最优。比较计划请用完整仿真结果。

CLI 在 `planning` 中返回覆盖统计。Python 读取 `Prediction.coverage` 或 `SearchResult.coverage`，`summary(result)` 单独生成报告。检查 `splits`、`combinations`、`evaluated`、`solves`、`truncated`，并用 `proposals` 和 `windows` 核对候选顺序与局部求解记录。搜索提前停止时查看 `SearchResult.stopped`。

`implementations` 按配置摘要列出实现组合。`checked` 逐项保存选项序号路径、训练输入摘要和失败原因，`remaining` 保存尚未展开的路径前缀。冲突组合也占用预算。若预算耗尽时仍有待查组合且尚未找到可用计划，单配预测返回 `INCOMPLETE(no_feasible_plan)`，在 `actual` 中可查规划统计。锁升级或补齐策略后，按实际绑定的调度摘要查询评价。

以下示例先约束 0 号卡只使用一条流，再完整回放选中计划。

```bash
COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B - <<'PY'
import json
from pathlib import Path
from costmodel.common.contracts import dumps, loads
from costmodel.prediction import CostModel, predict

raw = json.loads(Path("tests/fixtures/inputs/f5.json").read_text())
fixed = predict(raw, allow_static=True)
model = CostModel()
options = dict(training=raw.get("training", {}), streams=dict(locks=dict(counts={0: 1})))
search = model.optimize(fixed.prepared, options, dict(candidates=2))
best = search.plans[search.best_key]
lock = loads(dumps(best.schedule))
base = model.compile(fixed.prepared, best.base.training)
assert base.fingerprint == best.base.fingerprint
replay = model.replay(fixed.prepared, base, lock)
assert replay == search.evaluations[search.best_key]
print(lock.schema, len(lock.indices), replay.step_ns)
PY
```

部分锁用 Python 搜索接口的 `constraints["streams"]["locks"]` 传入。`counts` 指定每卡使用的流数，`placement` 把指令固定到某条流，`priority` 用 `(rank, lane)` 指定优先级。`order` 和 `submit` 都接受有序指令对，前者要求两条指令在同卡同流上依次执行，后者要求前一条提交完成后才开始下一条提交。单队列设备沿用同线程约束，多队列时允许跨线程显式提交边。

所有计划都可以按物理发射序号指定部分锁。序号从 0 开始，取值范围为 `range(len(base.columns.rank))`，`base.columns.rank[i]` 给出序号 i 对应的设备。行块图按实际发射编号，一份模板可能对应多次发射。普通算子图还可直接使用 `base.order` 中的指令标识。

按行切分的配置在 `hardware.device.host_queues` 指定每卡提交队列数，设备预设在 `hardware.host_queues` 指定。两种入口按 `rank + 队列序号 × 参与排程的 rank 数` 分配线程 ID。例如两个 rank 各两条队列时，rank 0 使用 0、2，rank 1 使用 1、3。单队列默认以 rank 编号，允许显式共享逻辑线程。

完整硬件表在 `devices[].capabilities.host_queues` 声明数量，默认 1。线程数受所在 NUMA 节点的核数和 `hosts[].threads` 限制。线程本地 ID 是互异的非负整数。`capabilities.host_threads` 可指定与队列数等长的本地 ID 子集，单队列也遵守此约束。省略时，多队列按声明顺序取前若干项，单队列可选该节点任一线程。

锁和日志使用全局线程 ID。按 `prepared.machine.hosts` 的规范键顺序处理节点，首次出现的 ID 保留，重名项按节点内声明顺序从所有本地 ID 的最大值加一开始编号。用 `prepared.machine.thread_ids[numa_id, local_id]` 查询。不同 rank 使用同一全局 ID 时共享该线程的提交时间。单队列首选与 rank 同号的可用线程，缺少时按 rank 对可用线程数取模，在硬件声明顺序中选取。策略显式给出候选集时按全局 ID 升序选取。`training.schedule.threads` 与 `constraints.streams.threads` 对同一 rank 取交集，非法成员、重复项和空交集均会拒绝。完整锁和 `locks.queues` 可以选定交集内的线程。

首解选预计最早可用的线程，同刻取最小 ID。若提交和同步均为零时长，首解可以只用一条队列。Python 接口可用 `training["schedule"] = {"threads": {0: [0, 2]}, "locks": {"queues": {4: 2}}}` 限定 rank 0 的合法线程并把物理发射 4 固定在线程 2 上。示例要求发射 4 确实属于 rank 0。整数形式的 `threads[rank]` 固定一个线程。完整锁仅列出实际有指令的队列。跨线程提交同一设备流时，后项等待前项提交完成。独立流可能提前占满共享槽位，锁定后遇到真实等待环会报告死锁。[提交队列回归](tests/test_progress.py)

训练配置中的 `training.schedule` 在编译、绑定和回放时持续生效。外加锁可收紧决策，冲突的计数、放置、优先级、顺序或提交约束会触发拒绝。搜索返回的 `best.base.training` 包含合并后的锁与线程约束。重新编译和回放时配套使用该配置与 `best.schedule`。

每个设备的可选线程编号使用互不重复的非负整数。优先级使用对应设备流声明的整数等级，`true`、`false` 不能代替编号或等级。[锁与线程检查](costmodel/planning/schedule.py)

完整锁 `Schedule.v2` 包含基础计划摘要、设备、策略、执行流、提交队列、优先级、指令顺序 `order`、逐指令流号 `lanes` 和可选等待边 `gates`。用 `lock.indices` 查看顺序。完整锁通过 `predict(..., schedule=lock)`、搜索的 `constraints["schedule"]` 或 `replay(prepared, base, lock)` 传入。配套使用生成锁时的训练配置，校验通过后直接回放。[CLI 示例](#导出与复现)

完整锁的 `priorities` 用每个实际占用的 `(rank, lane)` 作键，每条流恰有一个整数等级。设备和流上所有指令都必须允许该等级，已有的 `locks.priority` 也必须匹配。若允许 0 和 1，直接锁定 1 即可，无须在策略中重复声明。布尔值和浮点数不能代替整数。

完整硬件表中的 `devices[].capabilities.priorities` 给出默认等级列表。若为某个引擎声明 `capabilities.stream_priorities[引擎名]`，该引擎的流按专用列表选择和校验等级，其余引擎沿用默认列表。

### 旧配置迁移

| 原用法 | 当前写法 |
| --- | --- |
| `offline`、`absolute` 预测命令 | 统一用 `costmodel predict --input 文件名`。保留原生图或计数型 Flash 各自的输入格式。 |
| 具名 `pipeline`、`delay_dw`、`max_delay` | 省略 `pipeline` 或使用 `"free"`。删除旧延迟字段。需要固定顺序时改用 `locks.order` 或 `locks.submit` 指定前后关系。具名策略和 `delay_dw` 可触发 `legacy_schedule`，未知字段触发 `unknown`。 |
| 取回策略 `movement`、`distance`、`fetch_position` | 原生图在 `training.schedule` 或搜索的 `constraints["streams"]` 中设置。`movement="demand"` 按需取回。预取时 `distance` 为从首个本地读者向前数的非负步数，`fetch_position` 可选 `"entry"` 或 `"reader"`。仅对有相应取回操作和读者信息的工作生效。每卡在途数另设 `training.inflight`。Flash 使用 `forward_prefetch` 和 `backward_prefetch`。 |
| 旧任务快照 `PreparedTask D03.v1` | 收到 `version` 且 `required=prepare` 时，用原始任务、硬件和目录重新执行 `prepare`，得到 `D03.v2`。兼容模型包可在日常环境直接加载。机器描述仍使用 `D03.v1`。 |
| `Schedule.v2` 旧锁 | 按行块执行的任务使用 `D05.v8`，其余任务使用 `D05.v7`。按原输入重编译，并核对准备快照和完整绑定图的摘要。重建旧版签名时，按原版字段投影每次尝试的图元数据。仅当完整物理计划与原锁指纹一致时可重新绑定。主机提交锁与设备执行依赖独立校验。|
| `D06.v1` 完整锁 | 程序按旧版完整记录或当前指纹核对原生基础计划。继承原配置的 `fixed_submit`。仅当提交和流序完整、原始锁与设备约束全部满足时才可升级。旧紧凑图的整段锁需重新编译。见到 `recompile`、`base` 或 `coverage` 时，用原配置重新预测并导出新锁。 |
| 不兼容的旧模型 | 从兼容版本读取旧产物以核对历史结果。在当前版本重新发布 v2 模型。 |
| 旧搜索游标或日志 | 使用早期调度策略的快照和日志在恢复时会返回 `version`。请新建搜索并使用新的日志路径。[版本与复用条件](#缓存与中断恢复) |

### 缓存与中断恢复

YAML 先按[模型内容和选中签名](#生成-model-ir)查找进程内与磁盘缓存。读取持久化图时，`_read` 按图文件、文件变更时间、清单摘要和图索引复用读取结果。

一次搜索中，编译器在遇到实现分支时缓存布局、恢复需求、算子描述和通信生成结果，按配置、端口和依赖等输入复用。变更影响下游输入时会重新计算相应节点。编译缓存随编译器释放。

需跨进程恢复搜索时，可在支持 `fcntl` 的系统上用 `ResultStore` 保存进度。下例模拟领到一个候选后退出。再次打开同一数据库，程序重新分派未提交的候选，打印恢复后的步时 `7`（ns）。

```bash
COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B - <<'PY'
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from costmodel.prediction import predict
from costmodel.search.search import SearchSession
from costmodel.search.transactions import ResultStore

raw = json.loads(Path("tests/fixtures/inputs/f5.json").read_text())
fixed = predict(raw, allow_static=True)

def session():
    return SearchSession(fixed.prepared, {"training": {}}, {"candidates": 1})

with TemporaryDirectory() as folder:
    db = Path(folder) / "search.db"
    with ResultStore(db, session()) as store:
        lease, = store.claim_batch()
        store.checkpoint()
    with ResultStore(db, session()) as store:
        restored = store.run()
        assert store.tickets[lease.key].lease.attempt == 2
        assert restored.best_key == lease.key
        print(restored.evaluations[lease.key].step_ns)
PY
```

对独立调度，`store.run(workers=2)` 允许最多两个候选同时执行，`workers=1` 可用来串行复核。实际并发还受可发放的候选数、批次策略和主机内存预算限制。需要显式设置预算时，从 `costmodel.planning.columns` 导入 `memory_budget`，将构建和运行放在 `with memory_budget(1_024_000_000, reserve=8_388_608, pending=0):` 内。三个值分别是进程限额、安全余量和已承诺空间，单位均为 B。遇到 `host_memory` 时检查进程驻留量、保留的结果视图和在途数。模拟设备的显存峰值见评价中的 `capacity`。

示例退出时会删除临时目录。实际续跑时把 `db` 改为持久路径，保持同一份准备结果、约束、预算、求解器版本和存储策略。进程内可用 `SearchSession.snapshot()` 和 `restore(state)` 保存、恢复 `D10.v2` 状态。设置 `wall_ns` 后，恢复快照会计入此前已用时间。恢复时还会核对候选分支、锁、评价、排名及撤销状态。遇到 `inconsistent`，检查快照是否完整、计划和评价是否来自同一次搜索。

日志版本为 `D11.v1`。搜索恢复还校验编译缓存键和调度策略。指定 `training.row_block` 的任务使用 `D05.v8` 和 `D10.v2-policy9`，其余任务使用 `D05.v7` 和 `D10.v2-policy8`。行块任务须按新常驻规则重新计算旧版计划的评价和容量。旧游标或事务日志版本不匹配时，请重新生成候选并另建日志。要在新配置中复核旧结果，可给新 `ResultStore` 传入 `previous=旧搜索结果`，程序重新检查可复用范围。[恢复测试](tests/test_offline.py) · [失效判定](costmodel/search/invalidation.py)

## 从训练配置估算步时与显存

接入行分片模型时，可用 `Extent("tokens")` 和 `Extent("supervised")` 区分有效 token 和有正权重的监督位置。固定形状也可用 `TensorSpec((4, 8), axes=("feature", "tokens"))` 指定第二维是 token 轴。首个固定形状张量未标出 token 或监督轴时，默认沿第一维分行。其他固定输入未标出行轴时按静态张量处理。若视图改变了行轴且无法确定分片后的对应关系，分布式编译会返回 `PENDING(row_layout)`。

若 `s = y.sum()`，`s * s` 在乘法前需要完整的 `s`，`(y * s).sum()` 的反向还需要合并来自各分片的标量梯度。跨卡时在 `catalogs.exchanges` 提供覆盖该组的 `AllReduce` 规则和服务。分块按完整元素对齐。跨波时，每张卡还需匹配一个声明 `kinds=["Accumulate"]` 的本地实现，可用 `match={"members": [rank]}` 分别匹配各卡。服务键含输入数量 `arity`、形状、数据类型和实际归约字节数 `size`。缺少实现或服务时返回 `PENDING`。

查看 `result.plan.base.exchanges.calls` 里 `request.attributes.get("row_sum")` 为真的记录。核对 `request.inputs`、`request.outputs` 和 `messages` 可区分同卡累加和跨卡消息。只有局部贡献的可加损失如 `(y * y).sum()` 沿用最终梯度聚合。[完整输入示例与回放断言](tests/test_stage_engine.py)

提供独立测量时，按算子实际端口顺序填写 `key.strides`，单位为元素。例如，将一个标量广播到二维后直接作为 `LinearDX` 的 `dy`，该输入的步长为 `(0, 0)`。仅有连续输入测点时，这个服务可能返回 `PENDING(uncovered)`。阶段的 `key` 可指定实现信息。设备、形状、步长和端口类型取自实际发射。非单位缩放的加法还需核对 `key.alpha`。单位缩放时服务键省略该字段。行块融合遇到未支持的缩放会返回 `PENDING`。[测点和回放示例](tests/test_stage_engine.py)

原生符号图入口支持[混合精度声明](#混合精度与逐算子审计)。模型对象在 `task.model.precision_policy` 指定策略，字符串模型可用 `task.precision_policy`。用 `projection.0.Linear` 或 `layer.0.attention.Linear` 选择模块内一类算子，用 `layer.0.attention.q1` 单独覆盖第一段 Q 投影。角色和实例来自模型包，实例精度声明优先级最高。检查候选的 `precision_audit` 可核对分片后的本地转换。缺少对应算子或通信服务时保留 `PENDING`。

普通图可用 `task.precision_overrides` 按前向调用的 `<模块路径>.<算子名>` 覆盖精度，例如投影模型的 `projection.0.Linear`。同一策略或同一实例在两处声明时，两份内容须一致。遇到 `unknown_selector` 先核对模块路径和层号，遇到 `conflict` 再检查重复声明。[精度绑定](costmodel/model/model.py) · [任务解析](costmodel/task/prepare.py)

### 状态与分片检查

模型库按 D01 编码匹配结构、损失和输入签名。默认字段先和显式输入合并，列表与元组按相同的有序项匹配，布尔、整数和浮点值分别匹配。省略可选条件后若仍命中多个条目，补全条件以消除 `ambiguous_version`。

核对联合图中参数的 `graph.metadata["tensors"][value]`。其中 `storage_bytes` 是实际分配字节数，`offset` 和 `stride` 以元素计。普通完整副本保留底层分配，访问按实际地址计。检查 `base.storage.states[rank, name, "weight"]` 和 `base.storage.objects` 的容量，再对照 `instruction.cost.accesses`。可训练参数和可变缓冲区需要可证明的单射写入，遇到 `storage_overlap` 时改用独立可写存储。只读广播可以保留。

旧联合图缺少参数分配证据时会提示 `recapture`。可用已有完整归档通过 `old.with_parameter_storage(captured)` 检验，或将结构迁移到显式声明存储布局的模型包。更新包后重新执行 `prepare`，在重编译的物理计划上核对旧锁。

接入含注册缓冲区的模型后，在 `result.prepared.graph.metadata["state_slots"]` 查看每个源的名称、底层存储归属、字节数、元素偏移及步长。未使用的注册表也占用容量。用 `result.plan.base.storage.states[rank, name, "buffer"]` 查找常驻对象。多个别名可返回同一存储号。参数或缓冲区任一维长度为零时，视图读取和写回均为 0 B。原偏移保留在张量描述中，空访问区间的端点至多为底层存储的字节数。容量仍按完整底层存储计。标量形状 `()` 占一个元素，所有非空视图均须落在底层存储范围内。首波按任务提供的初值打开缓冲区，后续波用上一波的结果。检查 `result.evaluation.records[0].select("state_commit")` 的 `detail["versions"]`，同一 rank、同一状态的相邻版本应首尾相接。重算沿原读取端口恢复输入，提交只发生在原计算中。

同一个行和可同时用于更新缓冲区和计算全局损失。前者在本波的副本内求和，后者在整个更新内求和。两条路径共享的纯计算按需在两个范围各执行一次，检查指令的 `state_copy` 标记即可定位副本。损失直接读取某次写入后的缓冲值时，读到的是本次调用的值。例如输入无需梯度，`s = x.sum()`、`z = s*s`、`count.add_(z)`。损失中的独立项 `weight.sum()*z` 使用整次更新的行和，`weight.sum()*z*count` 则使用本槽的行和，反向按相同范围读取保存的 `z`。

若入口状态与行和的线性组合本身就是更新系数，普通损失另读该系数时保留整步分支。仅在损失里把行和加到写前读值的表达式按调用求值。改变输入的求导标志不改变前向作用域。后续读取本次写值或随机样本的派生系数沿调用域传递。无法分离的共享操作会报告 `PENDING(state_scope)`。

对照 `graph.metadata.get("invocation_ports", {})` 和实际梯度读取。若每波执行 `count.add_(x.sum())`，则损失 `weight.sum() * count` 对每个权重元素的梯度是各副本、各波更新后计数的和。CP 分片先在同槽凑齐输入，每槽只计一份。只读且整步不变的系数则只计一次。例如 `s = Linear(x).sum()`，将本槽的 `count` 加到 `s` 后再平方，前向和反向都在该槽使用完整的 `s`。若损失为 `s*s + s*count`，平方项使用整个更新的行和，乘计数的项使用本槽的行和。令 `v` 为权重矩阵，`(v*s*count).sum()` 和 `(v*(s*count)).sum()` 的前向和反向都按槽使用 `s`。若损失为 `(v*s + v*count).sum()`，第一项只按完整更新计一次，第二项按槽累加。

共享张量的联合反向来源可在包内 `graph.metadata.get("adjoint_sources", {})` 查看。旧包仍可通过端口和存活路径证明唯一来源。无法分离共享张量与伴随量的多个作用域时会报告 `PENDING(row_layout)`，旧包缺少来源且提示 `recapture` 时按同一工厂重新接入。当前联合图中仍有多个有效来源时，相关读口标记为 `None`，诊断会指出联合图歧义。若两个分支同时需要不同作用域的伴随而联合图已经合并它们，可分别构造两个独立的纯前向表达式。需要跨波改变 CP 成员或跨 CP 切分调用梯度时，检查 `state_scope` 诊断。

计数型 `training.row_block` 要求参与分块的用户输入以第 0 维为 token 轴，查看 `graph.metadata["row_inputs"]` 核对。对 `Extent("tokens")`，先按 `training.sequence_length` 校验接入守卫并实例化图中各端口、视图和工作量，再按副本数及波数统计总量。反轴输入即使两维等长，也会得到 `PENDING(row_layout)`。普通图可通过显式转置把 token 轴移回投影所需的位置。行块任务在首次提交前按设备预留权重和只读缓冲区的完整底层存储，共享底层在同一设备上只计一次。冻结权重持续持有，可训练权重的旧值在更新等实际读者全部完成后释放。含可变写入或随机流的行块返回 `PENDING(row_state)`，可用普通图检查提交与重算。

例如两个形状均为 `(5, 3)` 的 BF16 张量沿列拼接，其中一个按 token 分行，另一个是完整静态表。连续上下文分片按 3 行与 2 行分配时，静态表的读取字节区间依次为 `[0, 18)` 和 `[18, 30)`。用 `instruction.cost.accesses` 核对这些区间。若静态输入是 `(1, 3)` 并用于逐元素乘法，各分片都读同一行。沿行轴拼接改变逻辑行归属时需要显式映射，无法证明覆盖时返回 `PENDING(row_layout)`。[端口与状态用例](tests/test_operator_reuse.py)

行块通过 `graph.metadata["tile_axes"]` 核对拼接、切片、拆分和索引操作的轴。特征维拼接按输入读取及输出写回收费。例如，2 行 4 列的 FP32 输出可在 `hardware.service["aten.cat.default"]` 声明 `{"sm": 2, "flops": 0, "hbm_bytes": 64}`。缺失该服务会得到 `PENDING(missing_service)`。沿行轴切片和拆分须使用单位步幅，边界应对齐行块。路由的 `route_blocks` 要与每个专家实际收到的行块数和顺序一致，索引与逆索引各为 `int32` 或 `int64`，按各自的元素宽度计费。投影端口须与真实专家归属一致。

旧任务仍含未绑定的行数或缺少当前图所需的 `tile_axes`、`state_slots`、`port_layouts`、`row_inputs` 或 `invocation_ports` 时，按 `required="prepare"` 提示在无 Torch 环境用原模型包重新执行 `prepare`。旧缓冲区缺少 `storage_bytes` 时，即使零偏移且连续，也要在接入环境重新捕获。可变缓冲区缺少 `mutations[name]["history"]` 会得到同样的 `required="recapture"` 提示。重新编译后用完整物理签名核对旧锁，签名变化时重新搜索并生成锁与游标。旧结果缓存随绑定图或策略版本失效。[接入检查](.agents/skills/costmodel-intake/SKILL.md)

多次更新共享同一执行计划。回放前会逐次核对逻辑行、路由槽与专家归属、更新状态和算子模板。即使专家总数相同，若行的去向改变，所需的消息或读者也可能变化。无法复用时返回 `PENDING(topology_change)`，位置为首次不匹配的 `(sequence, attempt)`。可用 `CostModel.compile` 按这两个索引查看各次更新的通信计划。

```bash
COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B -m costmodel predict --input tests/fixtures/inputs/f5.json --allow-static > f5-result.json
COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B -m costmodel predict --input tests/fixtures/inputs/f5.json --allow-static --without-services > f5-without-services.json
```

第一条使用[单卡合成样例](tests/fixtures/inputs/f5.json)，报告 `ESTIMATED`。两条命令都用 `--allow-static` 允许基于静态模型包做条件估算。省略该开关时，样例在绑定前返回 `PENDING`，原因是 `static`。第二条额外使用 `--without-services` 移除性能目录和校准条件。此时仍可查看工作量，但缺少服务时长，`step_ns` 和 `metrics` 均为 `null`。

| 输入位置 | 换用自己的配置时要核对什么 |
| --- | --- |
| `task` | 用 `model` 选择模型结构。另需填写精度、损失、优化器、序列长度 `length` 和全局批量 `global_batch`。 |
| `task.load` | `length` 与任务一致。每条 `sequences` 的每次 `updates` 中，`packs` 数量等于全局批量。按实际样本填写文档区间和标签。 |
| `training` | 原生符号图使用 `T`、`P`、`C`、`D` 指定张量、流水、上下文和数据并行度，均默认 1。四项之积 `N` 须等于 `hardware.devices` 的长度。`mapping` 是 0 到 N−1 的全排列。只模拟部分设备时，在输入中仅列出参与的设备并同步调整链路与实现目录。小写 `cp` 选择上下文通信算法，可选 `ring`、`ulysses`、`gather`、`hierarchical`。`world_size`、`tp`、`pp` 属于计数型输入。 |
| `hardware` | 设备和主机标识、容量（B）、峰值（FLOP/ns）和带宽（B/ns）。 |
| `catalogs` | 布局、算子和通信实现规则。修改设备或张量形状后，同步检查规则及 `performance.points` 中的服务键、版本与耗时（ns）。 |
| `training.inflight`、`task.constraints.reserve_bytes` | 前者限制每卡同时取回的数量，须为正整数。后者按字节指定每卡预留显存。 |
| `budget` | 顶层 `budget.candidates` 限制仿真次数。输入文件中 `training` 与 `budget` 同级。`constraints["training"]` 用在 Python 的 `optimize` 调用中。 |

单卡样例的 `task.model` 取值为 `"F5"`，对应[测试库中的单层投影](tests/fixtures/models/F5/v1/model.yaml)。核对计算量或梯度时，可[按功能查找算子](DESIGN.md#按功能查找算子)。

### 复用或扩展算子

带路由的模型按层声明专家数和选择数。普通 `Router` 按得分矩阵列数确定专家数，`choices` 指定每行选取数。工作负载、专家分配和搜索都读取这份声明。测试包含四个专家中任选两个的例子。[逐层路由和并行分配](tests/test_operator_reuse.py)

原生 `task.load.routing` 可用 `mode="actual"` 按位置提供 `rows`，每行包含 `experts`、`gates` 和 `valid`。若模型支持溢出丢弃，可同时声明 `capacity` 和 `overflow="drop"`。负载按位置、槽编号顺序分配每个专家的容量，记录超限槽并保留其余槽的原始编号。清单声明 `overflow="none"` 的结构遇到实际丢弃会返回 `route_overflow`。

算子别名可通过兼容族复用布局和实现规则。派生类需显式声明兼容族，显式配置的规则优先。算子版本、结构、能力或梯度定义有变动时，重新提取并封存模型包。

已有计算语义的变体优先用 [YAML 公共块](#扩展-attention-和-moe) 组合。新增 Model IR 算子时，用 `infer`、`work`、`vjp` 定义形状与别名、工作量和梯度，声明版本与切分能力，通过 `default_registry()` 或 `ModelAnalyzer(registry)` 复用。PyTorch 结构映射通过公共块声明特殊算子的逻辑语义。独立实现和服务数据用于估算步时。未知语义或工作量按缺口处理。[算子接口](costmodel/model/operators/registry.py) · [复用测试](tests/test_operator_reuse.py)

### 组合边界与融合

组合以命名端口连接下游，嵌套调用形成 `pair.left` 一类路径。对已发布子图，可参照[模型包示例](#接入和复用模型包)通过 `compositions` 指定前向节点、外部输入和导出端口。`[2, "y"]` 表示提取时的节点 2 的输出 y。参数、共享关系和副作用见 `package.graph.metadata["compositions"]`。

组合按叶调用展开。需要融合时，在 `catalogs.kernels` 中另声明按升序排列的 `covers` 和等价性 `equivalence`，通过 `training.implementations` 为覆盖范围的最后一个节点选择实现 ID 和版本。这里用绑定后的图编号。外部读者仍需使用的内部输出要在 `force` 或 `optional` 中导出，例如 `force=[[3, "y"]]`。隐藏必需端口会报 `hidden_output`。跨阶段、含副作用或存在不兼容的精度重写时需保留叶级实现。[共享参数、跳连和融合样例](tests/test_operator_reuse.py)

`composition(result, path)` 默认取序列、周期和更新序号均为 0 的记录，可指定 `sequence`、`cycle`、`attempt`、`rank`、`wave`。模型包示例第二行输出 `180 3 3 5`，依次为投影及其反向的 FLOP、事件耗时之和、活动区间并集和首尾跨度，时间单位 ns。跨边界融合事件见 `shared`，由覆盖全部叶子的组合计费。[事件归因](costmodel/evaluation/exposure.py)

### 跨块依赖与分段通信

以下字段用于原生符号图的实现目录。紧凑输入先展开每个局部工作项、依赖与传输，两种输入共用可执行计划和回放。完整的两卡合成配置见 [pipeline 示例](tests/test_chunks.py)，它通过 `CostModel.load` 和 `CostModel.predict` 检查实际的发送、到达和消费时刻。

- **计算块**。算子在 `traits.partition` 中声明逻辑轴和沿首维读取的端口，例如 `dict(axis="m", inputs=("x",))`。匹配的 `catalogs.kernels` 条目用 `row_block=1` 指定每块一行，`halo={"x": 1}` 表示还要读取相邻各一行。生产者可用 `publish=true` 逐块发布。静态服务量出现尾块时提供 `tail_stages`。沿归约轴切分时还要用 `merge.dtype`、`merge.stages` 声明部分和类型及合并服务。缺少这些条件或无法安全分块时按完整算子编译。[分块条件](costmodel/planning/lowering.py)
- **通信包**。在 `catalogs.exchanges` 的匹配规则上设置 `block_bytes=6`、`publish=true`、`buffers=2`，还需声明相应服务。P2P 和 AllGather 在连续布局且可证明完整覆盖时，消费块等待与其读取范围相交的全部包。单槽复用须等待上一读者释放，同一读者需同槽两代时改读组装后的值。关闭发布、无法证明覆盖或需整包转换时保留整包依赖。[发布与覆盖检查](costmodel/planning/exchange.py)
- **分段集合通信**。给 AllReduce 或 GradientSum 的规则增加 `phases` 数组。环形和树形各两段，分层算法三段。每段可以分别指定 `block_bytes`、`channels`、`path` 和 `service`，例如先用计算内核归约，再用 DMA 分发。示例以 `training.algorithms={"AllReduce": ["mix", 1], "*": ["copy", 1]}` 选择已注册的实现。用 `result.plan.base.exchanges.calls` 的 `request.attributes` 核对 `logical_position`、`phase_index`，再用 `record.select("lease")`、`record.select("release_lease")` 和存储中的 `handoff` 检查阶段交接。

示例中每个消费块读取 6 B。以第一次发送开始为零点，双缓冲使首块在 3000 ns 启动，与第二包传输重叠。改为 `publish=False` 或增加一行邻域后，首块在 6000 ns 启动。只读事件窗口用于确认依赖与重叠，整步时间见 `result.evaluation.step_ns`。

### 给每张卡预留 1 MiB

```bash
COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B - <<'PY'
import json
from pathlib import Path
from costmodel.prediction import predict
from costmodel.report import readable, summary

raw = json.loads(Path("tests/fixtures/inputs/f5.json").read_text(encoding="utf-8"))
raw["task"]["constraints"] = {"reserve_bytes": 1 << 20}
report = readable(summary(predict(raw, allow_static=True)))
for key, row in report["evaluations"].items():
    device = next(r for r in row["capacity"] if r["resource"] == [0, "device"])
    print(row["step_ns"], device["peak_B"], device["budget_B"])
PY
```

预期输出 `7 352 1072693248`。模拟步时为 7 ns，原始设备峰值为 352 B，可用预算由 1 GiB 减去 1 MiB 得到。

### 读懂结果

- 顶层 `status` 是单配置预测状态。样例 `ESTIMATED` 表示静态条件估算。搜索的覆盖范围与停止原因单独见 `SearchResult.coverage` 与 `SearchResult.stopped`。
- `evaluations` 以选中计划的摘要为键，行内的 `schedule` 为调度摘要。样例的 `records[0].status` 为 `COMPLETE`，6 次更新共 42 ns，其中后 3 次计入 `metrics`，所以 `step_ns = 21 / 3 = 7`。JSON 中的分数字符串（如 `"9/350"`）保留精确值。
- `capacity` 逐资源列出峰值、预算和修正。样例的设备峰值为 352 B。容量缺少校准修正，候选行仍为 `PENDING`，原因见 `missing_correction`。未提供独立测量记录时，`Q` 中的五项检查均为 `NOT_RUN`。可在 `missing` 和 `gaps` 中查原因。
- 在 Python 中用 `result.evaluation.overlap` 查看逐卡通信重叠。单个融合事件的计算和通信计入 `fused_ns`，不同事件间的重叠计入 `overlap_ns`。只有整段汇总且计时窗口只覆盖其中一段时，相应项会缺失。需要复核时保留事件明细后重新回放。

### 检查计划列和回放

在源码目录运行下面的 F5 样例。`plan.base` 和 `plan` 是 Python 对象。`base` 与 `bound` 分别指向 C++ 的 `BaseRows` 和 `BoundRows`。这里直接检查扩展提供的列，日常读取报告用 `result.evaluation`。

```bash
COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B - <<'PY'
import json
from pathlib import Path
from costmodel.prediction import CostModel, predict

raw = json.loads(Path("tests/fixtures/inputs/f5.json").read_text())
result = predict(raw, allow_static=True)
plan = result.plan
base, bound = plan.base.columns.handle, plan.native
ranks = memoryview(base.column("rank"))
lanes = memoryview(bound.column("lane"))
assert ranks.readonly and lanes.readonly
assert len(ranks) == len(lanes) == len(base) == len(bound)
print(type(base).__name__, type(bound).__name__, len(base), ranks[0], lanes[0])

record = result.evaluation.records[0]
print(record.endpoints, result.evaluation.step_ns)
assert CostModel().replay(result.prepared, plan.base, plan.schedule) == result.evaluation
PY
```

本例有 19 行发射指令，首行在 0 号卡的 0 号流上。6 次更新在 7、14、21、28、35、42 ns 完成，稳态步时为 7 ns。`base.layout()` 和 `bound.layout()` 列出实际列名、长度和元素宽度。`bound.predecessors(i)` 返回第 `i` 行的前驱，`bound.submit(i)` 读取提交信息。释放视图后，所属列才能随最后一个引用回收。[跨语言数据结构](DESIGN.md#跨语言数据结构)

| 想调整的内容 | 入口 |
| --- | --- |
| 提交顺序、流、优先级或等待 | 通过 [`streams.locks`](#调度预算与回放) 约束 `optimize`。已有完整锁时用 `replay` 重新校验、绑定和仿真 |
| 切分、放置、重算或通信实现 | 给 `compile` 传入新训练配置，按新基础计划生成调度。也可修改请求后调用 `predict` |
| 模型、负载、精度或硬件 | 修改相应的 YAML 或请求，重新调用 `predict`，让 `prepare` 重建任务 |
| 需要更多事件细节 | 重新回放并选择记录方式，按下节查询或导出新记录 |

### 查询和保存仿真记录

一次评价可能包含多条序列，每条序列有独立的 `RunRecord`。以下示例保存 F5 的第一条记录，按摘要校验并重新读取。目标路径必须尚未存在。将 `record` 换成 `result.evaluation` 可以保存该候选的完整评价。

```bash
COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B - <<'PY'
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from costmodel.prediction import predict
from costmodel.evaluation.archive import load_result, save_result

raw = json.loads(Path("tests/fixtures/inputs/f5.json").read_text())
result = predict(raw, allow_static=True)
record = result.evaluation.records[0]
with TemporaryDirectory() as folder:
    path = Path(folder) / "run.json"
    checksum = save_result(path, record)
    restored = load_result(path, expected=checksum)
    assert restored.fingerprint == record.fingerprint
    print(restored.status, restored.time_ns, restored.stats["events"])
    if restored.index:
        instance = next(iter(restored.index))
        print([event.kind for event in restored.inspect(instance)])
PY
```

临时目录在示例结束时删除。长期保存时，把文件写入持久目录并单独保存返回的校验值。大记录可通过 `record.changes[i]` 读单条事件，用 `record.inspect(instance)` 查看一次发射的变化，或用 `record.select("publish", instance)` 筛选信号发布。直接遍历所有明细会逐条解码。分析完成后释放记录和派生视图，最后一个引用释放后系统才能回收相应的映射页。[结果存档](costmodel/evaluation/archive.py) · [记录查询](costmodel/simulation/run_record.py)

直接使用 `Simulator.run` 或 `run_many` 调试多帧计划时，可传入 `recording={"detail": True, "journal": "extended", "destination": "mapped"}`，保留事件明细并按跨帧信号计算日志摘要。小记录可将 `destination` 设为 `"memory"`。常规预测由运行选项选择记录方式。已有摘要需要复核时，`CandidateRunner(prepared, plan).rebuild(plan, summary)` 会重新评价并核对摘要，匹配后返回时间线。[回放实现](costmodel/evaluation/replay.py)

批量回放的返回顺序与输入一致。若给每条序列单独传入 `stop_at`，列表长度须与序列数相同。逐条检查 `record.failure`，一条输入准备失败时，其他合法序列仍可得到运行结果。[批量回放](costmodel/simulation/native_run.py) · [序列隔离测试](tests/test_native_records.py)

若要分析两份可比记录，`step_delta(baseline, variant)` 用基线与变体最后一次更新完成时刻的差值除以尝试次数。任一记录失败或缺少端点时返回 `None`，尝试次数不同会抛出 `ValueError`。比较保留激活和重算两份完整时间线时，`rematerialization(keep, replay, sequence, rank=None)` 返回两份资源用量和差值。登记验证数据时，`bind_prediction` 将选中的计划、设备峰值与预算关联到研究记录。[时间差](costmodel/evaluation/exposure.py) · [重算差异](costmodel/evaluation/remat_delta.py) · [验证记录](costmodel/validation/evidence.py)

### 导出与复现

CLI 将可读报告写到标准输出，`--export` 将完整预测对象（包括计划和运行记录）或失败对象写到新文件。选择已存在、可写且支持硬链接的目录。程序先生成报告，再分块写入同目录的临时文件，读回验证成功后才发布到目标路径。已有文件会被拒绝。重新读取快照时，先导入 `costmodel.prediction` 注册类型，再调用 `costmodel.common.contracts.loads`。

下面在临时目录中导出预测，分别保存模型快照和完整锁，再用同一任务回放。两次预测的覆盖统计可以不同。示例核对计划及完整评价相同，最后打印 `ESTIMATED 7 1 0`，即估计步时 7 ns、回放仿真 1 次、求解 0 次。

```bash
work=$(mktemp -d)
COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B -m costmodel predict --input tests/fixtures/inputs/f5.json --allow-static \
  --export "$work/prediction.json" > "$work/report.json"
COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B - "$work" <<'PY'
import json
from pathlib import Path
import sys
from costmodel.prediction import CostModel
from costmodel.common.contracts import dumps, loads

folder = Path(sys.argv[1])
raw = json.loads(Path("tests/fixtures/inputs/f5.json").read_text())
name = raw["task"].pop("model")
bundle = CostModel().load(name, loss=raw["task"]["loss"])
saved = loads((folder / "prediction.json").read_text())
assert saved.structure == bundle.fingerprint
(folder / "task.json").write_text(json.dumps(raw))
(folder / "bundle.json").write_text(dumps(bundle))
(folder / "lock.json").write_text(dumps(saved.plan.schedule))
PY
COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B -m costmodel predict --input "$work/task.json" --allow-static \
  --bundle "$work/bundle.json" --schedule "$work/lock.json" \
  --export "$work/replay.json" > "$work/replay-report.json"
COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B - "$work" <<'PY'
import json
from pathlib import Path
import sys
import costmodel.prediction
from costmodel.common.contracts import loads

folder = Path(sys.argv[1])
before, after = (loads((folder / f"{name}.json").read_text())
                 for name in ("prediction", "replay"))
assert before.plan == after.plan and before.evaluation == after.evaluation
stats = json.loads((folder / "replay-report.json").read_text())["planning"]
print(after.status, after.evaluation.step_ns, stats["evaluated"], stats["solves"])
PY
```

`--schedule` 接受用 `dumps` 单独编码的完整调度。大型调度可用 `costmodel.planning.archive` 中的 `save_schedule(path, schedule)` 分块写入新文件，返回文件的 SHA-256 摘要。用 `load_schedule(path)` 读回调度。保留 `$work` 下的输入、模型、锁和原始预测，即可在相同版本的环境中复核。[调度读写](costmodel/planning/archive.py) · [快照编解码](costmodel/common/contracts.py) · [回放示例](tests/test_offline.py)

`--records` 指向存放 `study.json`、`errors.json`、`blind.json` 的独立测量记录目录。CLI 在预测完成后核验适用范围、误差和盲测记录，资格结果单列于 `qualification` 和 `Q`。[证据检查逻辑](costmodel/validation/evidence.py)

## 复核与排错

CLI 退出码 0 表示生成了预测对象。先查看顶层 `status`，其中 `ESTIMATED` 表示条件估算，`FEASIBLE` 表示可行，`PENDING` 表示证据或条件尚未满足，`OOM` 表示容量超限。退出码 1 表示返回了 `Failure`，JSON 的 `error` 提供原因。退出码 2 表示命令行或文件处理出错，例如重复 JSON 键、文件不存在或导出目标已存在。

| 现象 | 排查方法 |
| --- | --- |
| Python 找不到 `costmodel` 或样例文件 | 核对虚拟环境、已安装的包和工作目录。本文的相对路径从 `tools/costmodel` 起算。 |
| 找不到 `_lazyinfra_costmodel` 或原生符号 | 用当前环境执行 `python3 -c "import _lazyinfra_costmodel as m; print(m.__file__)"` 核对加载路径。在工具目录用同一解释器运行 `python3 -m pip install .` 重新构建并安装。 |
| `F5` 返回 `missing_bundle` | 先确认当前目录有 `tests/fixtures/models/F5/v1/model.yaml`，再给命令加上 `COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models"`。仅安装 wheel 时使用自己的输入和模型库。 |
| `INVALID_INPUT`、`missing_bundle` 或 `ambiguous_version` | 从 `error.reason`、`location`、`actual` 和 `required` 核对输入层级、模型版本、结构参数、损失和输入签名。 |
| `REJECTED` | 当前配置或调度不满足实现约束。例如 `mesh_size` 需核对设备数和并行度，`legacy_schedule` 需迁移旧策略。 |
| `digest_mismatch`、`version` 或 `shape_guard` | 核对图文件与清单摘要、算子版本、模型支持的符号形状范围。核对实际序列长度是否同时满足 `max_seq_len`、`symbols.length` 和 Attention 声明。回放和续跑还需检查锁、日志及求解器版本。 |
| `missing_routes`、`route_overflow` | 按层核对每次更新的路由。声明 `overflow: none` 时须保留所有分派项。 |
| `row_layout`、`attention_padding` | 核对 Q、K、V 分片是否覆盖所需的完整头。普通图的稠密 Attention 还要求每个包的有效位置数等于序列长度。 |
| `mixed_bucket_precision` | 同一梯度桶内统一存储和通信编码，或把规格不同的梯度分桶后重新编译。 |
| `step_ns` 为 `null` | 检查 `local_gaps` 和候选行的 `reasons`。遇到 `uncovered` 时补齐对应的计算或通信服务。工作量见 `work`。 |
| `OOM` | 在 `capacity` 核对设备峰值、预留和预算，Flash 可按 `stages` 的 `peak_event` 查峰值时刻仍存活的缓冲。 |
| `host_memory` | 检查运行进程的 RSS、在途候选和保留的结果视图。用 `workers=1` 复核单个候选的内存需求，核对 [主机内存预算](#缓存与中断恢复)。 |
| `simulation_budget` | 紧凑回放超出时间或进程内存限额，查看失败对象的 `required` 和[预算规则](DESIGN.md#离散事件仿真器与性能评估器)。 |
| `INCOMPLETE`、`no_feasible_plan` 或无可选计划 | 查看 `error.causes`、搜索的 `outcomes` 和 `history`。核对设备能力、顺序锁、依赖和预算。遇到 `deadlock`，检查等待边和释放资源所需的后续工作。 |

## 源码测试

在 `tools/costmodel` 目录使用独立的开发环境。先用默认安装核对结构签名、磁盘缓存、F5 快照与锁回放。

```bash
python3 -B -m unittest -v \
  tests.test_model_ir.ModelIRTests.test_signature_catalog \
  tests.test_model_ir.ModelIRTests.test_disk_and_corrupt_cache \
  tests.test_offline.OfflineTests.test_default_snapshot_and_locked_schedule
```

完整测试包含模型接入、原生内核和端到端预测，需安装两个可选依赖组。

```bash
python3 -m pip install '.[capture,test]'
python3 -B -m unittest discover -s tests
```

只验证运行时可安装 `.[test]`，缺少 Torch 时会跳过接入用例。持久化恢复依赖 POSIX 的 `fcntl` 文件锁，缺少该模块时会跳过对应测试。首次导入 [tests.native](tests/native.py) 时，测试进程在临时目录编译独立的 C++ 探针，需要与[源码安装](README.md#运行第一个预测)相同的系统构建工具。正式 wheel 只包含运行所需的原生扩展。
