# 训练 Cost Model 使用说明

[简介与快速开始](README.md) · [架构与源码导航](DESIGN.md)

从仓库根目录进入工具目录。以下命令使用 Python 3.9+ 标准库，分析结果以 JSON 写到标准输出。

```bash
cd tools/costmodel
```

## 接入和复用模型包

1. 读模型工厂、层实现、前向、自定义反向和参数注册。先确定结构、共享与冻结关系，保留符号行数，逐个核对算子、梯度和副作用。需要新数学语义时先[扩展注册表](#复用或扩展算子)。
2. 用 `CostModel.extract` 封存 `ModelBundle.v1`。输入只含结构和训练语义。模型包在另一个进程可凭相同版本的算子注册表装载。设备、样本、微批与并行候选在绑定时给出。
3. 核对包内 `coverage`、调用与梯度贡献。新模型获授权后再按实际负载核验一次更新的物理事件。静态证据用 `--allow-static` 或 `allow_static=True` 显式启用条件估算。缺算子定义或必需梯度时先处理 `PENDING(missing_semantics)`。

下面先封存结构，再读入负载、硬件和实现目录。示例给 F5 的前向投影命名为 `unit`，用内存中的文本演示跨进程传递的快照格式。

```bash
python3 -B - <<'PY'
import json
from pathlib import Path
from costmodel.common.contracts import dumps, loads
from costmodel.evaluation.exposure import composition
from costmodel.prediction import CostModel, predict

group = dict(path="unit", nodes=[2], inputs={"x": [0, "value"]}, outputs={"y": [2, "y"]})
saved = dumps(CostModel().extract(dict(kind="F5", compositions=[group]), loss="sum"))

raw = json.loads(Path("examples/f5.json").read_text())
del raw["task"]["model"]
package = loads(saved)
result = predict(raw, bundle=package, allow_static=True)
print(package.fingerprint, result.plan.fingerprint, result.evaluation.step_ns)
row = composition(result, "unit")
print(row["work"].flops, row["work_ns"], row["union_ns"], row["elapsed_ns"])
PY
```

将 `saved` 写到文件后，CLI 使用 `--bundle 文件名` 读取。此时原生输入省略 `task.model`。下述计数型 Flash 输入仍通过 `model` 指定策略，结构字段要与包一致。模型、梯度或注册定义变更后重新提取。

比较设备、并行、微批或精度时，复用同一份已封存的包，核对各次报告的 `structure` 一致。结构摘要包含原始声明。用 `{"kind":"flash"}` 提取的包与直接读取计数示例时显式补齐默认结构项的包，即使绑定后的 `graph` 相同，`structure` 和计划标识也会不同。

`predict` 调用 `CostModel.predict(bundle, candidate, environment, policy)`。原生输入中的 `training` 对应 `candidate`，`environment` 包含 `task`、`hardware` 和 `catalogs`。绑定时用包、样本和优化器生成 `result.prepared.graph`，结合候选编译 `result.plan.base`。绑定流序后得到可执行计划 `result.plan`，仿真事件见 `result.evaluation.records`。搜索和锁定调度回放共用这条链路。[预测入口](costmodel/prediction.py) · [编译与回放核对](tests/test_offline.py)

## 单配置预测

```bash
python3 -B -m costmodel predict --input examples/absolute.json --allow-static
```

从[匿名模板](examples/absolute.json)开始。输入包含 `hardware`、`training`、`model`，可选 `evidence`、`microbenchmarks`。Python 入口为 `costmodel.prediction.predict(config, allow_static=True)`，用 `costmodel.report.summary(result)` 获取报告。CLI 检查重复 JSON 键。整步和阶段耗时、基线以及验收记录均在预测参数之外。

### 读取结果

| 字段 | 含义 |
| --- | --- |
| `lower_bound_ms`、`limiting_resource` | 逐资源累计工作量除以峰值，结合依赖路径的下界取最大值。见 `resource_lower_ns`，单位 ns。 |
| `upper_tokens_per_second_per_gpu` | 每步物理位置数 × 1000 ÷ 卡数 ÷ 资源下界毫秒数。定长输入按全局批量 × 序列长计算，打包输入用 `packing.physical_positions`。`upper_effective_tokens_per_second_per_gpu` 用有效 token 数作分子。 |
| `step_ms`、`tokens_per_second_per_gpu`、`effective_tokens_per_second_per_gpu` | 给定效率、执行顺序、通信争用和重叠方式下的条件估计。吞吐使用该步耗时作分母。 |
| `stages` | 每个报告 rank 给出 `service_ns`、显存峰值、预算和峰值快照。`replica_factor` 表示同构副本数量。服务时间含可重叠部分。 |
| `critical_path` | 回放中的一条关键路径。`instruction` 记录 rank、阶段和调用，`wave` 标识微批，起止时刻单位 ms。 |
| `status`、`peak_memory_bytes` | 峰值超过预算时返回 `OOM`，步时与可用吞吐为空。若有完整排空记录，`hypothetical_step_ms` 保留忽略容量约束的结果。各 rank 预算见 `stages` 中的 `budget_bytes`。 |
| `mode`、`services` | `theory` 使用理论估算，`mixed` 优先使用独立测量，`strict` 要求完整服务覆盖。每项服务带来源、独占时间与资源需求。 |

计数型 Flash 输入默认估算排空的一步。顶层 `window` 可指定 `drain` 或 `steady`，报告的 `windows` 给出实际计时区间。假设见 `assumptions`，合成结果标记 `formal=false`。资格与五项核对见 `qualification` 和 `Q`。

### 训练配置

在 `training` 中填写 `framework`（`titan` 或 `megatron`）、`world_size`、`global_batch_size` 和 `sequence_length`。同构组可用代表卡编译，设置 `expand_replicas=true` 展开各副本。

- `tp`、`pp`、`vpp`、`cp`、`ep` 和 `micro_batch_size` 默认为 1。当前支持 TP=1。DP = 卡数 ÷ (PP × CP)，定长输入每次更新的微批数 = 全局批量 ÷ (DP × 微批量)，均需整除。CP 整除序列长度，PP × VPP 整除 40 层，EP 同时整除 384 和每段卡数。
- `effective_tokens_per_step` 默认为每步物理位置数。可传不超过该值的正数，用作有效吞吐的分子。
- `overlap_p2p_comm` 默认开启，设为 false 时所有跨段发送同步。开启时可用 `overlap_p2p_comm_warmup_flush=false` 单独关闭流水线填充和排空时的异步发送。
- `forward_prefetch`、`backward_prefetch`、`overlap_grad_reduce`、`overlap_param_gather` 默认关闭。依次控制同一逻辑段相邻层的前向和反向参数预取、末微批逐层梯度同步、更新后参数发布。

#### 变长打包

已知实际微批数和位置总量时，在 `training` 中添加 `packed`。例如额定全局批量 40、序列上限 262144、CP=8、DP=2、微批量 1 时，可以使用以下片段描述一次更新。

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

若已知逐微批位置数，在 `packed.microbatch_positions` 中按执行顺序给出整数数组。每一项须为 CP × 微批量的正整数倍，且不超过序列上限 × 微批量。数组长度和总和分别匹配 `microbatches` 和 `positions_per_dp`。输出 `packing.mode` 分别以 `balanced`、`explicit` 标明均分和显式输入，`packing.microbatch_positions` 列出实际排程。逐算子审计的 `microbatch_indices` 给出复用该形状的微批序号。

可用 `packed.microbatch_cp` 按波指定 CP 大小。每个正整数须整除该段卡数。同一波各段按相同顺序把连续 rank 划为等大的组。每卡行数始终等于该波位置数除以静态 CP，乘当波 CP 得到每组位置数，不能超过额定序列长 × 微批量。组数按段内卡数除以当波 CP 计算，整步物理位置数仍为 `positions_per_dp` 乘静态 DP。例如静态 CP=8、段内 16 卡、每波 256 个位置，`microbatch_cp=[8,4]` 对应 2 组 × 256 和 4 组 × 128，每卡每波 32 行。此时可用 `packed.microbatch_head_rows=[0,20]` 声明代表卡每波的监督行数，代替固定的 `model.head_rows`。两数组分别可选，长度均须匹配波次数。

每种形状独立推导注意力、计算、传输和工作区，依次进入同一条流水线。初始化、梯度同步及优化器按每步一次处理。文档边界按额定 `document_lengths` 的比例映射。稀疏表逐波计算本地引用数，按最大引用数乘波次数估计整步触及量上界，再按表分片副本数汇总，并限制在本卡持有的行数内。每波内的组间负载偏斜、异构组宽、指派变化和数据迁移成本仍待建模。

### 模型选项

`model` 可传空对象采用默认值，输出 `config.model` 给出绑定后的策略。结构选择另由模型包记录，打包负载见 `packing`。

| 用途 | 设置 |
| --- | --- |
| 计算与编码 | `precision` 取 `bf16` 或 `fp8`，`gradient_dtype` 取 `fp32` 或 `bf16`。默认权重和激活常驻 BF16，主权重和优化器状态用 FP32。`weight_comm`、`expert_weight_comm`、`ep_dispatch`、`engram_row_comm` 支持 `bf16`、`fp8`、`fp4`。逐算子声明使用 `precision_policy`。 |
| 梯度与输出 | `gradient_comm` 和 `expert_gradient_comm` 默认跟随梯度存储类型。`expert_grad_accum` 控制专家梯度累积。`router_precision`、`output_precision`、`output_forward_precision` 控制路由及输出头的数值路径。`moe_output_in_fp32` 选择 FP32 的 MoE 输出。 |
| 专家通信 | `ep_protocol` 取 `assignment`、`rank` 或 `node`，分别按每份分派、按目标卡去重或按节点去重后在节点内分发。EP=1 时，`expert.permute` 直接写入对齐后的本地专家输入，省去跨卡交换。 |
| HybridEP 路由元数据 | `hybrid_ep_metadata=true` 启用变长路由图路径，替代 `dynamic_ep` 的计数交换。EP 组先对 1 个 int64 行数做 MAX 归约，再 AllGather 每卡的布尔路由图。每行每专家 1 B，组内最大行数向上对齐到 16。对称代表卡用本地行数代替组最大值。前向与全层重算各执行一次，反向复用已有句柄。默认关闭。模型按依赖等待归约完成，尚缺 CPU 等待、启动延迟和组内到达偏斜。 |
| 专家权重缓存 | `expert_packet_cache_bytes` 为每卡的完整编码包预算。启用时需 `expert_fsdp > 1` 且 `expert_weight_comm="fp4"`。按末层优先缓存，前后向通信编码不同则重新收集。 |
| 优化器与存储 | `optimizer` 取 `adamw` 或 `muon`，`muon_steps` 控制迭代数。`fsdp` 和 `expert_fsdp` 默认分别在整段和同专家副本内分片。`optimizer_shard` 开启优化器分片。`keep_dense_layers`、`keep_expert_layers` 从末层起保留展开权重。`dense_across` 允许跨微批保留普通权重，`dense_grad_accum` 控制普通梯度累积。 |
| 普通梯度累积范围 | `dense_grad_accum=true` 时，`dense_grad_scope` 默认 `all`。选 `transformer` 时，仅 40 个解码层的普通 FSDP 组跨微批累积，分片的嵌入层和分类头每个微批都执行 ReduceScatter。 |
| 重算与负载 | `recompute` 取 `none`、`selective` 或 `full`。`document_lengths` 给出每条打包序列内的文档长度，总和为序列长。`attention_padding` 控制稀疏槽补齐，`index_cache` 控制索引缓存。`dynamic_ep` 计入计数交换，`expert_alignment` 控制专家行数对齐。 |
| Engram 与视觉 | `engram_shards`、`engram_trainable` 控制表分片及训练。`engram_offload` 取 `none`、`optimizer`、`full`。卸载时分别计入 PCIe 搬运和主机优化器的计算、访存。`vision_grids` 为每幅图的 patch 高宽对，均为 3 的倍数。`vision_enabled`、`vision_frozen` 控制视觉模块和冻结策略。 |
| 词表头选行 | `model.head_rows` 为单卡每微批中标签不等于 −100 的行数，缺省时投影全部本地位置。空片设为 0，该分片投影矩阵乘法工作量为零。 |
| 联合投影与交叉熵 | `joint_ce=true` 按原地写入概率、反向再次更新且另存整张梯度的实现计费。用 `loss.grad` 的 `backward.output` 声明梯度精度，用 `head.output` 的 `dx.output` 声明矩阵乘输出，随后转换至隐藏状态精度。缺省采用分离节点。 |
| 专家投影 | `expert_gate_up=true` 将路由专家 gate 和 up 合为一个双宽投影，矩阵组以 [专家, 输出, 输入] 给出，Muon 按两个半宽矩阵分别更新。物理投影名为 `expert.gate_up`，两个源投影的精度需要兼容。缺省按独立投影执行。 |
| 索引投影 | `index_projection="latent"` 从低秩查询生成各头 Q，另投影头权重。每个 KV 源从压缩潜在向量投影一份各头共享的 K，后层复用。默认 `hidden` 从隐藏状态投影独立的各头 Q 和 K。 |
| Engram 投影 | `engram_projection="concat"` 为短历史补齐哈希槽，把 24 个 256 维表项拼接，投影至各流的键和共享的值。默认 `sum` 先合并有效表项，再投影至隐藏宽度。 |
| CP 分割视觉 | `vision_local` 填每卡每微批的 `patches`、`merged_rows` 和可选的 `attention_pairs`（本卡各图 patch 数的平方和，按单头计）。另填整组每微批的 `vision_total_rows`，留空 `vision_grids`。有图但缺少配对数时，视觉注意力配对 FLOP 按零计，需补齐该项才可比较完整工作量。 |

CP 按连续均分切片估计滑窗，跨界补行取各边界所需的文档内最大值。使用 `vision_local` 时，全组投影工作量按 `vision_total_rows` 计算，其他视觉工作量按本卡外推。CP 大于 1 且组内有图时，所有卡都参与一次 `vision.features` AllReduce，包括本卡无图的情况。`vision_frozen=false` 时反向再做一次同形的 `vision.features.grad` AllReduce。全组无图时仅计视觉常驻状态。

### 混合精度与逐算子审计

运行[完整混合精度示例](examples/precision.json)，或在 Python 中读取 `summary(result)["precision_audit"]`。

```bash
python3 -B -m costmodel predict --input examples/precision.json --allow-static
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

`precision_audit` 每条记录用 `pp_rank`、`layer`、`precision_id` 定位。查看 `name`、`phase`、`inputs`、`compute`、`accumulate`、`output_encoding` 和 `wire` 可核对实际精度。`conversions` 按执行次序列出 Cast、Quantize、Pack、Unpack 和 Dequantize 等操作。每条转换提供指令计数、读写字节、尺度和填充字节。`workspace_bytes` 是该模板新增的临时空间，`cache_bytes` 和 `weight_cache_bytes` 为新增缓存。命中时 `reused` 和 `producer` 指向前次转换。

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

主机有优化器工作时，在 `hardware.host_service` 提供每节点的 `fp32_Gflops` 和 `memory_GBps`。两项均为正数，由节点上的参与 rank 均分。缺少服务时结果为 `PENDING(missing_service)`。例如合成测试用 `{"fp32_Gflops":1024,"memory_GBps":320}`。[主机服务与梯度统计测试](tests/test_offline.py)

计数型更新在各流水段同步结束后按参数所有权统计梯度范数和溢出，稀疏表按触及行数计算。梯度读取使用配置的 `gradient_dtype`。各段的 FP32 统计量和布尔标志共 5 B，归约结束后才启动优化器。

`hardware.gpu` 选择下表的稠密峰值。其余键可在 `hardware` 中覆盖。GB 和 TB 用十进制，GiB 用 2³⁰ B，互联速率取单向值。设备规格参见 [NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/) 与 [NVIDIA Blackwell Ultra](https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-ultra-datasheet?lx=AJq6FY)。

| 键与单位 | H200 | B300 |
| --- | ---: | ---: |
| `bf16_tflops`、`fp8_tflops`、`fp32_tflops`，TFLOP/s | 989.5、1979、67 | 2250、4500、75 |
| `fp4_tflops`，TFLOP/s | 仅支持编码或解码 | 14000 |
| `memory_gb`，GB | 141 | 270 |
| `hbm_GBps`，GB/s | 4800 | 7700 |
| `nvlink_GBps`，GB/s | 450 | 900 |
| `pcie_GBps`，GB/s 假设 | 64 | 128 |
| `nic_gbps`，每卡 Gb/s 假设 | 400 | 800 |

内置稠密计算峰值对应 FP32 累加。用 `hardware.dense_tflops` 声明或覆盖单个组合，键为小写的 `计算类型+累加类型`，值为正数，单位 TFLOP/s。执行 FP16、TF32 计算或使用非 FP32 累加时必须提供相应组合。缺少峰值时入口会报出算子名和组合名。匹配结果用于独立服务键、定价和物理下界，可在 `services`、`resource_lower_ns` 核对。下例使用合成峰值演示 FP16 累加，实际预测时应填入目标硬件的稠密峰值。

```bash
python3 -B - <<'PY'
import json
from pathlib import Path
from costmodel.prediction import predict
from costmodel.report import summary

config = json.loads(Path("examples/absolute.json").read_text())
config["hardware"]["dense_tflops"] = {"fp16+fp16": 100}
config["model"]["precision_policy"] = {
    "operators": {"attention.q1": {"forward": {"compute": "fp16", "accumulate": "fp16"}}}
}
result = summary(predict(config, allow_static=True))
print(result["step_ms"], result["resource_lower_ns"]["g0.fp16+fp16"])
PY
```

`compute_efficiency`、`memory_efficiency`、`network_efficiency` 独立取 (0, 1]，默认均为 0.9。`reserve_gib` 默认每卡预留 4 GiB。预算为容量减预留量。峰值按执行顺序累计已保存的激活，反向用完即释放，叠加当层工作区、相邻层预取缓冲、流水双缓冲和常驻状态。

每个算子分别取计算量 ÷ 有效计算峰值和逻辑读写量 ÷ 有效 HBM 带宽的较大值。默认 `gpus_per_node=8`，`node_nic_gbps` 为节点全部网卡单向注入总量，默认按每卡网卡速率乘节点卡数。跨节点按卡出口与节点均分出口的较小值计费。分层集合通信先按组步长划分节点，域内分片后跨域交换，收集过程反向展开。全互换按本地和远端目的数拆分。非均匀组采用平坦跨节点近似。通信计入端点访存，启动开销取零。

普通流水使用 1F1B，交错流水按 PP 个微批一组推进虚拟段，不足一组的尾批独立排空。前后向 PP 传输各计发送端一次逻辑 HBM 读和接收端一次写。预取按实际收集的通信包计入缓冲，跳过已缓存包。解码工作区计在使用权重的层。计算和异步通信可重叠。各操作及通信端点申报读写需求，仿真器在共享带宽、方向端口和设备资源约束下推进。缺少实测计数时，对缓存和并发度的假设只能用于条件分析。

### 可选的独立原语测量

已有独立微基准时，在 `hardware` 中填写设备和软件版本标识 `device_id`、`software_id`，用 `condition_id` 标记布局、缓存、驻留、时钟及功耗条件。运行下列命令查看 `services` 中的键和实际算子形状或通信规格。

```bash
python3 -B -m costmodel predict --input examples/absolute.json --allow-static
```

在自己的配置上导出目录并核对测量环境。可在顶层添加 `microbenchmarks`，其中 `source` 固定为 `isolated_microbenchmark`，`points` 是测量记录数组。每条记录提供目录中的 `key`、预热次数 `warmup`、计时分辨率 `resolution_ns`、独立重复样本数组 `groups_ns`，以及布尔值 `timestamps=true` 和 `counters=true` 表示已具备时间戳和计数器证据。仅接受独立算子或通信测量。训练步骤、阶段和训练 trace 中的单核耗时均不适用。

每条记录至少预热 5 次，至少 3 组，每组至少 30 次。每个值须达到计时分辨率，组中位数极差不得超过组中位数的中位数的 5%。命中的原语使用该中位数，直接按 ns 计入排程。混合模式下未覆盖项继续用峰值和效率计算。异常、重复、超物理峰值或未匹配的记录会使输入校验失败。

## 搜索与比较

原 `offline`、`absolute` 的预测工作统一使用 `costmodel predict`。搜索通过 `CostModel.optimize` 单独发起。以下示例在固定候选与单候选搜索之间核对计划、轨迹和评估。

```bash
python3 -B - <<'PY'
import json
from pathlib import Path
from costmodel.prediction import CostModel, predict, gain

raw = json.loads(Path("examples/f5.json").read_text())
fixed = predict(raw, allow_static=True)
search = CostModel().optimize(fixed.prepared, {"training": {}}, {"candidates": 1})
key, = search.evaluations
assert fixed.plan == search.plans[key]
assert fixed.evaluation == search.evaluations[key]
after = predict(raw, allow_static=True)
print(gain(fixed, after))
PY
```

两次输入相同，输出增幅为 0。比较改动时分别生成两份 `Prediction.v1`，再用 `gain` 返回有效每卡吞吐增幅，乘 100 得百分数。缺少可比结果时返回 `None`。旧阶段曲线、时间窗和整步实测仅供结果封存后核对。

### 自动预取与延迟调度

通过 Python 搜索的 `constraints.streams.movement="auto"` 启用。下面用 F5 的输入卸载演示，给主机与设备之间的两个搬运方向分别声明合成 DMA 服务。回放使用相同的训练配置和基础计划。

```bash
python3 -B - <<'PY'
import json
from pathlib import Path
from costmodel.prediction import CostModel, predict

raw = json.loads(Path("examples/f5.json").read_text())
raw["window"] = "drain"
raw["training"] = dict(policy=dict(values=[dict(node=0, mode="offload")]), inflight=1)
caps = raw["hardware"]["devices"][0]["capabilities"]
caps.update(streams=dict(compute=1, copy=1), queue_depth=8)
raw["catalogs"]["performance"]["mode"] = "mixed"
for direction, traffic in (("H2D", "write"), ("D2H", "read")):
    peaks = {"g0.hbm." + traffic: 32, "cpu.bandwidth": 10}
    service = dict(key=dict(device="g0", transport="dma"), discrete=dict(engines=direction),
                   resources=list(peaks), peaks=peaks)
    raw["catalogs"]["exchanges"].append(dict(id=direction, version=1, kinds=[direction], service=service))

fixed = predict(raw, allow_static=True)
model = CostModel()
options = dict(training=raw["training"], streams=dict(movement="auto", distance=2, max_delay=2))
search = model.optimize(fixed.prepared, options, dict(candidates=9))
for key, ev in search.evaluations.items():
    policy = search.plans[key].schedule.policy
    print(policy["movement"], policy["distance"], policy["max_delay"], ev.step_ns)
if search.best_schedule is not None:
    replay = model.replay(fixed.prepared, fixed.plan.base, search.best_schedule)
    record, = replay.records
    print(replay.step_ns, len(record.select("reserve")), len(record.select("fallback")))
PY
```

按同一次搜索内的 `demand` 行比较。这里按需为 8 ns，选中调度为 7 ns，成功试占 1 次。直接预测的初始流序可能与搜索采用的分流方案不同。将 `staging_bytes=1` 加到 `streams`，需要提前暂存的候选会记录 `fallback` 并按需重试，此例各候选均为 8 ns。以上均为本机 CPU 合成仿真。[预取、延迟与回退测试](tests/test_progress.py)

- 搜索先试按需且无延迟的基线。对已声明的能力分别试 1、2 档，再组合有完整可比回放的单项。`distance` 限制预取提前的计算读取位置数，`max_delay` 限制可延迟计算就绪后等待的派发段数。两者设 0 可分别关闭对应试验。`candidates=1` 可仅查基线，剩余分支见 `search.frontier`。
- 预取面向已独立物化的 Expand、H2D 或标有 `fetch_for` 的指令。计数型 Flash 先在 `training` 开启 `forward_prefetch` 或 `backward_prefetch`，使相应收集可独立调度。源值版本和硬依赖仍限制最早时间。`training.inflight` 限制每卡在途数量，`streams.staging_bytes` 限制每卡试占字节。联合请求需全员满足资源和后续必需段的容量要求。缺通信实现或服务时查 `missing_implementation`、`missing_service`。
- 在原生实现目录的独立前向或反向计算项中写入 `"schedule":{"delayable":true}` 即可参与延迟搜索。可独立派发的权重梯度（DW）由 `weight_gradient` 默认启用，`delayable=false` 显式关闭。原子段、跨叶融合及 `splittable=false` 保持整体。调度保留前反向依赖与输入保活，优先执行输入梯度（DX）等就绪工作，达到上限、阻塞已提交读者或下一段容量吃紧时提升延迟任务。`unit` 仅接受 F/B 分组。用 `dispatch`、`start`、`finish` 核对实际次序。
- 固定配置可在原生 `training.schedule` 中选 `movement="demand"`，或指定 `movement="fixed"`、`distance`、`delay_dw=true` 和 `max_delay`。`delay_dw` 是所有可延迟计算共用的开关。完整 `Schedule` 与搜索的 `streams` 互斥。`best_schedule` 按步时、设备最大峰值和候选标识选择，包含可比的条件估算。缺少可比结果时为 `None`。正式排名另看 `search.ranking`。

## 从训练配置估算步时与显存

原生符号图入口支持[混合精度声明](#混合精度与逐算子审计)。模型对象在 `task.model.precision_policy` 指定策略，字符串模型可用 `task.precision_policy`。用 `projection.0.Linear` 或 `layer.0.attention.Linear` 选择模块内一类算子，用 `layer.0.attention.q1` 单独覆盖第一段 Q 投影。Python 构图时，`GraphBuilder.apply(..., role="q1")` 声明模块内角色，`precision=` 实例策略优先级最高。检查候选的 `precision_audit` 可核对分片后的本地转换。缺少对应算子或通信服务时保留 `PENDING`。

```bash
python3 -B -m costmodel predict --input examples/f5.json --allow-static
python3 -B -m costmodel predict --input examples/f5.json --allow-static --without-services
```

第一条使用[单卡合成样例](examples/f5.json)。第二条去掉算子服务时长，便于区分静态计算量和依赖服务数据的时间估计。

| 输入位置 | 换用自己的配置时要核对什么 |
| --- | --- |
| `task` | 用 `model` 选择模型结构。另需填写精度、损失、优化器、序列长度 `length` 和全局批量 `global_batch`。 |
| `task.load` | `length` 与任务一致。每条 `sequences` 的每次 `updates` 中，`packs` 数量等于全局批量。按实际样本填写文档区间和标签。 |
| `training` | 原生符号图使用 `T`、`P`、`C`、`D` 指定张量、流水、上下文和数据并行度，四项之积等于硬件设备数。小写 `cp` 选择上下文通信算法。`world_size`、`tp`、`pp` 属于计数型输入。 |
| `hardware` | 设备和主机标识、容量（B）、峰值（FLOP/ns）和带宽（B/ns）。 |
| `catalogs` | 布局、算子和通信实现规则。修改设备或张量形状后，同步检查规则及 `performance.points` 中的服务键、版本与耗时（ns）。 |
| `constraints`、`budget` | `constraints.training` 固定训练选择。`inflight` 限制每卡同时取回的数量，须为正整数。`budget.candidates` 限制评估数量，两项通过 Python 搜索接口传入。设备预留量另填在 `task.constraints.reserve_bytes`。 |

单卡样例的 `task.model` 取值为 `"F5"`，由 `ModelAnalyzer` 展开成只有一层的 `ProjectionModel`。修改层或参数时，从[模型结构](costmodel/model/architectures/)查找调用位置。核对形状推导、计算量或梯度时，可[按功能查找算子](DESIGN.md#按功能查找算子)。

### 复用或扩展算子

带路由的模型按层声明专家数和选择数。普通 `Router` 按得分矩阵列数确定专家数，`choices` 指定每行选取数。工作负载、专家分配和搜索都读取这份声明。测试包含四个专家中任选两个的例子。[逐层路由和并行分配](tests/test_operator_reuse.py)

算子别名可通过兼容族复用布局和实现规则。派生类需显式声明兼容族，显式配置的规则优先。算子版本、结构、能力或梯度定义有变动时，重新提取并封存模型包。

复用已有算子时，在模型的 `build` 中调用 `b.apply("Linear", {"x": x, "w": w})["y"]`。其中 `b` 是构图器，`x` 和 `w` 是同一张图中的输入和权重。多个模型可以共用同一个注册表。[投影模型](costmodel/model/architectures/projection.py) · [复用测试](tests/test_operator_reuse.py)

新增算子时，在对应功能文件中实现 `OpDef` 的 `schema`、`infer` 和 `work`，声明 `replay_rule` 和相关能力，需要求导时补充 `vjp`。把定义加入 `default_registry()`，或在 Python 中把自定义的 `OpRegistry` 传给 `ModelAnalyzer(registry)`。从符号工作量进一步估算步时，还需匹配实现目录和服务数据。[算子接口](costmodel/model/operators/registry.py) · [公共规则](costmodel/model/operators/common.py) · [注册入口](costmodel/model/operators/__init__.py)

### 组合边界与融合

在 `Module.build` 中调用 `b.compose("left", module, {"x": x})`，用返回的命名端口连接下游。嵌套调用形成 `pair.left` 一类路径。已有子图也可像[模型包示例](#接入和复用模型包)那样，通过 `compositions` 指定前向节点、外部输入和导出端口。`[2, "y"]` 表示提取时的节点 2 的输出 y。参数、共享关系和副作用见 `package.graph.metadata["compositions"]`。

组合按叶调用展开。需要融合时，在 `catalogs.kernels` 中另声明按升序排列的 `covers` 和等价性 `equivalence`，通过 `training.implementations` 为覆盖范围的最后一个节点选择实现 ID 和版本。这里用绑定后的图编号。外部读者仍需使用的内部输出要在 `force` 或 `optional` 中导出，例如 `force=[[3, "y"]]`。隐藏必需端口会报 `hidden_output`。跨阶段、含副作用或存在不兼容的精度重写时需保留叶级实现。[共享参数、跳连和融合样例](tests/test_operator_reuse.py)

`composition(result, path)` 默认取序列、周期和更新序号均为 0 的记录，可指定 `sequence`、`cycle`、`attempt`、`rank`、`wave`。模型包示例第二行输出 `180 3 3 5`，依次为投影及其反向的 FLOP、事件耗时之和、活动区间并集和首尾跨度，时间单位 ns。跨边界融合事件见 `shared`，由覆盖全部叶子的组合计费。[事件归因](costmodel/evaluation/exposure.py)

### 跨块依赖与分段通信

以下字段用于原生符号图的实现目录。计数型 Flash 的预分区模板按已绑定的区域和传输编译。两种输入都在可执行计划上回放。完整的两卡合成配置见 [pipeline 示例](tests/test_chunks.py)，它通过 `CostModel.extract` 和 `CostModel.predict` 检查实际的发送、到达和消费时刻。

- **计算块**。算子在 `traits.partition` 中声明逻辑轴和沿首维读取的端口，例如 `dict(axis="m", inputs=("x",))`。匹配的 `catalogs.kernels` 条目用 `row_block=1` 指定每块一行，`halo={"x": 1}` 表示还要读取相邻各一行。生产者可用 `publish=true` 逐块发布。静态服务量出现尾块时提供 `tail_stages`。沿归约轴切分时还要用 `merge.dtype`、`merge.stages` 声明部分和类型及合并服务。缺少这些条件或无法安全分块时按完整算子编译。[分块条件](costmodel/planning/lowering.py)
- **通信包**。在 `catalogs.exchanges` 的匹配规则上设置 `block_bytes=6`、`publish=true`、`buffers=2`，还需声明相应服务。P2P 和 AllGather 在连续布局且可证明完整覆盖时，消费块等待与其读取范围相交的全部包。单槽复用须等待上一读者释放，同一读者需同槽两代时改读组装后的值。关闭发布、无法证明覆盖或需整包转换时保留整包依赖。[发布与覆盖检查](costmodel/planning/exchange.py)
- **分段集合通信**。给 AllReduce 或 GradientSum 的规则增加 `phases` 数组。环形和树形各两段，分层算法三段。每段可以分别指定 `block_bytes`、`channels`、`path` 和 `service`，例如先用计算内核归约，再用 DMA 分发。示例以 `training.algorithms={"AllReduce": ["mix", 1], "*": ["copy", 1]}` 选择已注册的实现。用 `result.plan.base.exchanges.calls` 的 `request.attributes` 核对 `logical_position`、`phase_index`，再用 `record.select("lease")`、`record.select("release_lease")` 和存储中的 `handoff` 检查阶段交接。

示例中每个消费块读取 6 B。以第一次发送开始为零点，双缓冲使首块在 3000 ns 启动，与第二包传输重叠。改为 `publish=False` 或增加一行邻域后，首块在 6000 ns 启动。只读事件窗口用于确认依赖与重叠，整步时间见 `result.evaluation.step_ns`。

### 给每张卡预留 1 MiB

```bash
python3 -B - <<'PY'
import json
from pathlib import Path
from costmodel.prediction import predict
from costmodel.report import readable, summary

raw = json.loads(Path("examples/f5.json").read_text(encoding="utf-8"))
raw["task"]["constraints"] = {"reserve_bytes": 1 << 20}
report = readable(summary(predict(raw, allow_static=True)))
for key, row in report["evaluations"].items():
    device = next(r for r in row["capacity"] if r["resource"] == [0, "device"])
    print(row["step_ns"], device["peak_B"], device["budget_B"])
PY
```

预期输出 `7 356 1072693248`。模拟步时为 7 ns，原始设备峰值为 356 B，可用预算由 1 GiB 减去 1 MiB 得到。

### 读懂结果

- 顶层 `status` 是单配置预测状态。样例 `ESTIMATED` 表示静态条件估算。搜索的覆盖范围与停止原因单独见 `SearchResult.coverage` 与 `SearchResult.stopped`。
- `evaluations` 按候选键组织。样例的 `records[0].status` 为 `COMPLETE`，6 次更新共 42 ns，其中后 3 次计入 `metrics`，所以 `step_ns = 21 / 3 = 7`。JSON 中的分数字符串（如 `"9/350"`）保留精确值。
- `capacity` 逐资源列出峰值、预算和修正。合成样例缺少校准修正，候选仍为 `PENDING`。未提供独立测量记录时，`Q` 中的五项检查均为 `NOT_RUN`。可在 `missing` 和 `gaps` 中查原因。

### 导出与复现

- `--export` 将计划与运行记录写入新文件。已有文件会被拒绝。在新 Python 进程中，先导入 `costmodel.prediction` 注册快照类型，再调用 `costmodel.common.contracts.loads` 读取导出内容。
- `--schedule` 用于锁定调度。传入用 `costmodel.common.contracts.dumps` 单独编码的完整 `Schedule`，并配套相同训练配置。[快照编解码](costmodel/common/contracts.py) · [导出与回放示例](tests/test_offline.py)
- `--records` 指定含 `study.json`、`errors.json`、`blind.json` 的独立测量记录目录。CLI 在预测完成后核验适用范围、误差与盲测记录，资格结果单列于 `qualification` 和 `Q`。[证据检查逻辑](costmodel/validation/evidence.py)

## 复核与排错

| 现象 | 排查方法 |
| --- | --- |
| Python 找不到 `costmodel` | 检查工作目录是否为仓库中的 `tools/costmodel`，该目录下应同时有 `examples` 和 `costmodel`。 |
| 缺少模型语义 | 查 `error.location`，对照模型中参数归属、前向调用、梯度端口和冻结规则。 |
| `step_ns` 为 `null` | 查 `local_gaps` 和候选 `reasons`。`--without-services` 会产生 `uncovered`，计算量仍可在 `work` 中查看。缺失的耗时不能按零计算。 |
| 没有候选结果 | 查 `error` 或搜索的 `outcomes` 的 `reason`、`location`，对照输入约束，并核对搜索预算。 |

用以下命令运行测试。持久化恢复依赖 POSIX 的 `fcntl` 文件锁，缺少该模块时会跳过对应测试。

```bash
python3 -B -m unittest discover -s tests
```
