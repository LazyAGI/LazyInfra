# 训练 Cost Model 使用说明

[简介与快速开始](README.md) · [架构与源码导航](DESIGN.md)

从仓库根目录进入工具目录。以下命令使用 Python 3.9+ 标准库，分析结果以 JSON 写到标准输出。

```bash
cd tools/costmodel
```

## 单配置预测

```bash
python3 -B -m costmodel.absolute examples/absolute.json
```

从[匿名模板](examples/absolute.json)开始。输入包含一份 `hardware`、`training`、`model`，以及可选的 `microbenchmarks`。Python 调用为 `costmodel.absolute.predict(config)`。入口拒绝未知字段、重复 JSON 键、基线、整步或阶段时长。

### 读取结果

| 字段 | 含义 |
| --- | --- |
| `lower_bound_ms`、`limiting_resource` | 固定算子、精度和通信路径，把各 PP 段每卡各精度工作量、各类链路发送量分别除以未折扣峰值，跨段跨资源取最大值。允许资源理想重叠。逻辑 HBM 读写可能命中缓存，排除在下界之外。 |
| `upper_tokens_per_second_per_gpu` | 每步物理位置数 × 1000 ÷ 卡数 ÷ 资源下界毫秒数。定长输入按全局批量 × 序列长计算，打包输入用 `packing.physical_positions`。`upper_effective_tokens_per_second_per_gpu` 用有效 token 数作分子。 |
| `step_ms`、`tokens_per_second_per_gpu`、`effective_tokens_per_second_per_gpu` | 给定效率、执行顺序、通信争用和重叠方式下的条件估计。吞吐使用该步耗时作分母。 |
| `stages` | 每个物理流水段由一张对称代表卡描述。`work` 按精度列出 FLOP，按存储和链路列出 B。`service_ms` 是每步各类独占服务之和，重叠时有重复占用。 |
| `critical_path` | 回放中的一条最长依赖链，时刻单位 ms。`F/逻辑段/微批` 表示前向，`B` 表示反向，`send` 表示跨段传输。逻辑段号为虚拟段号 × PP + 物理段号。 |
| `status`、`peak_memory_bytes`、`budget_bytes` | 峰值超过预算时返回 `OOM`，步时与可用吞吐为 null。`hypothetical_step_ms` 保留忽略容量约束的计算结果。各段的 `peak_event` 和 `memory` 给出峰值位置和组成，`host_bytes` 单列。 |
| `mode`、`primitive_templates` | `theoretical` 使用硬件推算，`mixed` 含独立测量。模板命中数按微批展开前的算子和传输记录计数。 |

条件估计描述排空的一步。静态 CP、专家负载均衡、算子实现和稀疏访问等假设见 `assumptions`、`warnings`。单步结果保留 `qualification=PENDING`、`Q1_Q5=NOT_RUN`。

### 训练配置

在 `training` 中填写 `framework`（`titan` 或 `megatron`）、`world_size`、`global_batch_size` 和 `sequence_length`。可选项如下。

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

`model` 可传空对象采用默认值，输出 `config.model` 给出补齐后的完整选项。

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
| Engram 与视觉 | `engram_shards`、`engram_trainable` 控制表分片及训练。`engram_offload` 取 `none`、`optimizer`、`full`，CPU 路径仅定价 PCIe 搬运。`vision_grids` 为每幅图的 patch 高宽对，均为 3 的倍数。`vision_enabled`、`vision_frozen` 控制视觉模块和冻结策略。 |
| 词表头选行 | `model.head_rows` 为单卡每微批中标签不等于 −100 的行数，缺省时投影全部本地位置。空片设为 0，执行时补 1 行，该行不进入有效 FLOP。 |
| 联合投影与交叉熵 | `joint_ce=true` 按原地写入概率、反向再次更新且另存整张梯度的实现计费。此时先算 DX 再算 DW，梯度与原概率保留至联合反向结束。用 `loss.grad` 的 `backward.output` 声明梯度精度，用 `head.output` 的 `dx.output` 声明矩阵乘输出，随后转换至隐藏状态精度。缺省采用分离节点。 |
| 专家投影 | `expert_gate_up=true` 将路由专家 gate 和 up 合为一个双宽投影，矩阵组以 [专家, 输出, 输入] 给出，Muon 按两个半宽矩阵分别更新。策略用 `expert.gate_up` 和 `expert.gate_up.muon.*`。缺省按独立投影执行。 |
| 索引投影 | `index_projection="latent"` 从低秩查询生成各头 Q，另投影头权重。每个 KV 源从压缩潜在向量投影一份各头共享的 K，后层复用。默认 `hidden` 从隐藏状态投影独立的各头 Q 和 K。 |
| Engram 投影 | `engram_projection="concat"` 为短历史补齐哈希槽，把 24 个 256 维表项拼接，投影至各流的键和共享的值。默认 `sum` 先合并有效表项，再投影至隐藏宽度。 |
| CP 分割视觉 | `vision_local` 填每卡每微批的 `patches`、`merged_rows` 和可选的 `attention_pairs`（本卡各图 patch 数的平方和，按单头计）。另填整组每微批的 `vision_total_rows`，留空 `vision_grids`。有图但缺少配对数时，略去视觉注意力配对 FLOP 并提示工作量不完整。 |

CP 按连续均分切片估计滑窗，跨界补行取各边界所需的文档内最大值。使用 `vision_local` 时，全组投影工作量按 `vision_total_rows` 计算，其他视觉工作量按本卡外推。CP 大于 1 且组内有图时，所有卡都参与一次 `vision.features` AllReduce，包括本卡无图的情况。`vision_frozen=false` 时反向再做一次同形的 `vision.features.grad` AllReduce。全组无图时仅计视觉常驻状态。

### 混合精度与逐算子审计

运行[完整混合精度示例](examples/precision.json)，或在 Python 里调用 `predict(config, audit=True)`。

```bash
python3 -B -m costmodel.absolute examples/precision.json --audit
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

`conversion_bytes` 和 `conversion_instructions` 对应单次模板。`conversion_step_bytes`、`conversion_step_instructions`、`conversion_ns`、`compute_ns`、`transfer_ns` 对应代表卡展开后的整步独占服务。`precision_summary.conversion_totals` 按实际卡数汇总，`service_ns` 是各卡服务时间之和。转换指令按 FP32 向量峰值近似，排除在计算 FLOP 下界之外。多微批累积从第二个微批开始读取旧梯度。在本地 DW 或分片 ReduceScatter 后计入额外读取与加法。`gradient_accumulation_executions` 和 `gradient_accumulation_ns` 分别列出次数和已计入 `compute_ns` 的服务时间。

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

编译器先将每个矩阵操作数转换为 FP32，再按每元素三次转换和两次残差相减估计 `SplitBF16`。假定每个分量读入一次后在九组乘积间复用，主算子的 BF16 FLOP 为原来的九倍，共用 FP32 累加器。默认物化的三分量占每元素 6 B，融合时设置 `fuse=true` 以按寄存器内拆分计费。实际分块、缓存和拆分融合程度仍取决于实现。向量算子不支持这种分解。可在审计行检查 `components`、`products`、`workspace_bytes` 与 `resource`。同一配置的其他矩阵可继续选用 `tf32`、`bf16x3` 或直接按 `bf16` 计算并用 FP32 累加。

### 硬件、服务与调度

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

内置稠密计算峰值对应 FP32 累加。用 `hardware.dense_tflops` 声明或覆盖单个组合，键为小写的 `计算类型+累加类型`，值为正数，单位 TFLOP/s。执行 FP16、TF32 计算或使用非 FP32 累加时必须提供相应组合。缺少峰值时入口会报出算子名和组合名。匹配结果用于独立服务键、定价和物理下界，可在审计行的 `resource` 及对应段的 `work`、`resource_lower_ms` 核对。下例使用合成峰值演示 FP16 累加，实际预测时应填入目标硬件的稠密峰值。

```bash
python3 -B - <<'PY'
import json
from pathlib import Path
from costmodel.absolute import predict

config = json.loads(Path("examples/absolute.json").read_text())
config["hardware"]["dense_tflops"] = {"fp16+fp16": 100}
config["model"]["precision_policy"] = {
    "operators": {"attention.q1": {"forward": {"compute": "fp16", "accumulate": "fp16"}}}
}
result = predict(config)
print(result["step_ms"], result["stages"][0]["resource_lower_ms"]["fp16+fp16"])
PY
```

`compute_efficiency`、`memory_efficiency`、`network_efficiency` 独立取 (0, 1]，默认均为 0.9。`reserve_gib` 默认每卡预留 4 GiB。预算为容量减预留量。峰值按执行顺序累计已保存的激活，反向用完即释放，叠加当层工作区、相邻层预取缓冲、流水双缓冲和常驻状态。

每个算子分别取计算量 ÷ 有效计算峰值和逻辑读写量 ÷ 有效 HBM 带宽的较大值。默认 `gpus_per_node=8`，`node_nic_gbps` 为节点全部网卡单向注入总量，默认按每卡网卡速率乘节点卡数。跨节点按卡出口与节点均分出口的较小值计费。分层集合通信先按组步长划分节点，域内分片后跨域交换，收集过程反向展开。全互换按本地和远端目的数拆分。非均匀组采用平坦跨节点近似。通信计入端点访存，启动开销取零。

普通流水使用 1F1B，交错流水按 PP 个微批一组推进虚拟段，不足一组的尾批独立排空。前后向 PP 传输各计发送端一次逻辑 HBM 读和接收端一次写。预取按实际收集的通信包计入缓冲，跳过已缓存包。解码工作区计在使用权重的层。计算和异步通信可重叠，同方向端口按就绪顺序串行。算子和搬运并发时按独立 HBM 服务估计，缺少共跑实测时可能高估重叠收益。

可设置 `hardware.shared_hbm=true` 进行无缓存压力分析。每个算子、通信本地端点及 PP 对端分别计入其逻辑读写，按 `hbm_GBps × memory_efficiency` 的可用带宽以等权最大最小公平规则分配进度，方向端口继续按就绪顺序排队。此情景仅支持理论服务，输入须省略 `microbenchmarks`。缓存命中与 SM 并发缺少实测计数时，共享带宽结果只用于敏感性分析。

### 可选的独立原语测量

已有独立微基准时，在 `hardware` 中填写设备和软件版本标识 `device_id`、`software_id`，用 `condition_id` 标记布局、缓存、驻留、时钟及功耗条件。运行下列命令查看 `primitive_catalog` 中的键和实际算子形状或通信规格。

```bash
python3 -B -m costmodel.absolute examples/absolute.json --catalog
```

在自己的配置上导出目录并核对测量环境。可在顶层添加 `microbenchmarks`，其中 `source` 固定为 `isolated_microbenchmark`，`points` 是测量记录数组。每条记录提供目录中的 `key`、预热次数 `warmup`、计时分辨率 `resolution_ns`、独立重复样本数组 `groups_ns`，以及布尔值 `timestamps=true` 和 `counters=true` 表示已具备时间戳和计数器证据。仅接受独立算子或通信测量。训练步骤、阶段和训练 trace 中的单核耗时均不适用。

每条记录至少预热 5 次，至少 3 组，每组至少 30 次。每个值须达到计时分辨率，组中位数极差不得超过组中位数的中位数的 5%。命中的原语使用该中位数，直接按 ns 计入排程。未覆盖项继续用峰值和效率计算。异常、重复、超物理峰值或未匹配的记录会使输入校验失败。

## 用已有耗时回放跨卡改动

```bash
python3 -B -m costmodel.projection examples/projection.json
python3 -B -m costmodel.projection examples/pipeline.json
```

按数据来源复制一份 JSON 模板，将命令末尾的路径换成自己的文件。两种模板都用 `platform` 标记平台，用 `curves` 提供目标平台的基线服务时间，用 `steps` 指定要回放的步。这里的服务是一次可独立计时的工作，例如把一批数据发给其他卡。每步选择阶段列表或流水线时间窗。

### 各卡的阶段耗时

[四卡示例](examples/projection.json) 的 `steps[0].phases` 先做数据交换，再更新参数。按以下顺序替换数据。

1. 在 `curves` 中为每个服务填入若干组 `[工作量, 毫秒]`。工作量可以是字节数或行数，同一服务的曲线和请求要用相同单位。两项都要大于零。
2. 每个阶段填 `name` 和 `rank_ms`。数组从 rank 0 起按卡列出基线总耗时，包含后面要替换的工作。用 `groups` 描述组内等待，`width` 和 `after_width` 分别给出改动前后的组宽，均须整除卡数。`layout` 默认按相邻卡分组（`contiguous`），也可按固定间隔分组（`strided`）。
3. 在 `terms` 中按执行顺序填写 `service` 和 `work`。用 `after_service` 切换实现，或用 `after_work` 改变工作量。若有一段固定工作与该服务重叠，填写 `cover_ms`，两者取较长时间。基线总时长扣除已建模部分后，剩余时间在两次回放中复用。
4. 用 `parallel` 列出并行分支，给出各分支的 `ranks`、可选的 `broadcast` 和 `terms`。用 `after_parallel` 更换分工。分支在同一 rank 上串行，汇合时等待最晚完成者。若要在阶段中途插入一次组内同步，在 `terms` 的相应位置添加 `{"barrier": {"width": 2}}`。

若已知改动后服务的耗时，可直接在 `curves` 中声明新服务。只有其他环境的前后对照数据时，可以用 `calibration` 按工作量迁移。每个 `pairs` 元素是 `[工作量, 源环境基线毫秒, 源环境改动后毫秒]`。`base` 指定目标平台的基线服务，曲线中的每个工作量都要有对应的观测对。

| `mode` | 迁移方法 | 示例 |
| --- | --- | --- |
| `ratio` | 目标基线乘以各对耗时比值的中位数 | 通信从 6 降到 3、从 8 降到 4，目标的 4 ms 对应 2 ms。 |
| `delta` | 目标基线加上各对耗时差的均值 | 计算从 5 降到 2、从 4 降到 3，平均少 2 ms，目标的 4 ms 对应 2 ms。 |

### 流水线时间窗

[流水线示例](examples/pipeline.json) 用 `steps[0].pipeline` 描述跨卡依赖。按发射顺序给出节点，每个节点填唯一的 `id`、所在的 `rank`、同一时间轴上的 `start_ms` 和 `end_ms`。`parent` 引用列表中更早的上游节点。跨卡时在接收节点填写 `transfer`，同一发送卡的同一队列按序传输（`transfer_lane` 默认为 3，可选大于等于 3 的整数）。节点内可用 `terms` 指定要替换的计算。

这份示例可以分三次核对。

1. 先看图的 `endpoint_ms`。第一段从 6 ms 缩短到 4 ms，后续传输和计算提前，模拟终点从 12 ms 提前到 10 ms。
2. 再看整步。给定的 `wall_ms` 是 14 ms，图外还有 2 ms。把这段固定开销加回来，整步从 14 ms 变为 12 ms。省略 `wall_ms` 时直接用图的终点。
3. 最后看目标步。顶层可选的 `target_wall_ms` 把模板的平均**时间差**加到每个目标步上。这里 `[15, 19]` 变成 `[13, 17]`，平均步时从 17 ms 降至 15 ms，吞吐提高约 13.33%。省略该字段时直接汇总模板步。

如果想只看模板本身，可在内存里去掉目标步列表。

```bash
python3 -B - <<'PY'
import json
from pathlib import Path
from costmodel.projection import project

config = json.loads(Path("examples/pipeline.json").read_text(encoding="utf-8"))
del config["target_wall_ms"]
report = project(config)
print(report["baseline_ms"], report["predicted_ms"], round(report["gain_pct"], 2))
PY
```

预期为 14 ms、12 ms 和 16.67%。比较 `steps[0].before` 和 `steps[0].after` 的 `critical_path` 和跨卡边数 `cross_edges`。通过 `coverage` 查看命中、插值与外推次数，通过 `lookups` 查估算所用的曲线点。再用 `100 × (baseline_sum_ns / predicted_sum_ns − 1)` 复算 `gain_pct`，负值表示变慢。

阶段曲线只描述工作量与时长的关系。即使曲线恰好命中，严格服务校准仍显示 `d03_status = "PENDING"`。跨卡回放的 `Q1_Q5` 为 `NOT_RUN`，`formal` 为 `false`。

## 从训练配置估算步时与显存

原生符号图入口支持[混合精度声明](#混合精度与逐算子审计)。模型对象在 `task.model.precision_policy` 指定策略，字符串模型可用 `task.precision_policy`。用 `projection.0.Linear` 或 `layer.0.attention.Linear` 选择模块内一类算子，用 `layer.0.attention.q1` 单独覆盖第一段 Q 投影。Python 构图时，`GraphBuilder.apply(..., role="q1")` 声明模块内角色，`precision=` 实例策略优先级最高。检查候选的 `precision_audit` 可核对分片后的本地转换。缺少对应算子或通信服务时保留 `PENDING`。

```bash
python3 -B -m costmodel.offline --input examples/f5.json
python3 -B -m costmodel.offline --without-services
```

第一条使用[单卡合成样例](examples/f5.json)，省略 `--input` 也会读它。第二条去掉算子服务时长，便于区分静态计算量和依赖服务数据的时间估计。

| 输入位置 | 换用自己的配置时要核对什么 |
| --- | --- |
| `task` | 用 `model` 选择模型结构。另需填写精度、损失、优化器、序列长度 `length` 和全局批量 `global_batch`。 |
| `task.load` | `length` 与任务一致。每条 `sequences` 的每次 `updates` 中，`packs` 数量等于全局批量。按实际样本填写文档区间和标签。 |
| `hardware` | 设备和主机标识、容量（B）、峰值（FLOP/ns）和带宽（B/ns）。 |
| `catalogs` | 布局、算子和通信实现规则。修改设备或张量形状后，同步检查规则及 `performance.points` 中的服务键、版本与耗时（ns）。 |
| `constraints`、`budget` | `constraints.training` 固定训练选择。`inflight` 限制每卡同时取回的数量，须为正整数。`budget.candidates` 限制评估数量，CLI 省略预算时只评估一个。设备预留量另填在 `task.constraints.reserve_bytes`。 |

单卡样例的 `task.model` 取值为 `"F5"`，由 `ModelAnalyzer` 展开成只有一层的 `ProjectionModel`。修改层或参数时，从[模型结构](costmodel/model/architectures/)查找调用位置。核对形状推导、计算量或梯度时，可[按功能查找算子](DESIGN.md#按功能查找算子)。

### 复用或扩展算子

复用已有算子时，在模型的 `build` 中调用 `b.apply("Linear", {"x": x, "w": w})["y"]`。其中 `b` 是构图器，`x` 和 `w` 是同一张图中的输入和权重。多个模型可以共用同一个注册表。[投影模型](costmodel/model/architectures/projection.py) · [复用测试](tests/test_operator_reuse.py)

新增算子时，在对应功能文件中实现 `OpDef` 的 `schema`、`infer` 和 `work`，需要求导时补充 `vjp`。把定义加入 `default_registry()`，或在 Python 中把自定义的 `OpRegistry` 传给 `ModelAnalyzer(registry)`。从符号工作量进一步估算步时，还需匹配实现目录和服务数据。[算子接口](costmodel/model/operators/registry.py) · [公共规则](costmodel/model/operators/common.py) · [注册入口](costmodel/model/operators/__init__.py)

### 给每张卡预留 1 MiB

```bash
python3 -B - <<'PY'
import json
from pathlib import Path
from costmodel.offline import analyze, readable, summary

raw = json.loads(Path("examples/f5.json").read_text(encoding="utf-8"))
raw["task"]["constraints"] = {"reserve_bytes": 1 << 20}
report = readable(summary(analyze(raw)))
for key, row in report["evaluations"].items():
    assert row["summary"] == report["replay_checks"][key]
    device = next(r for r in row["capacity"] if r["resource"] == [0, "device"])
    print(row["step_ns"], device["peak_B"], device["budget_B"])
PY
```

预期输出 `7 356 1072693248`。模拟步时为 7 ns，原始设备峰值为 356 B，可用预算由 1 GiB 减去 1 MiB 得到。断言核对同一候选在搜索与独立回放中的摘要。

### 读懂结果

- 顶层 `status` 表示搜索进度。默认样例中 `coverage.evaluated = 1`、`stopped = "candidates"`，尚有待搜索分支，所以结果是 `INCOMPLETE`。
- `evaluations` 按候选键组织。样例的 `records[0].status` 为 `COMPLETE`，6 次更新共 42 ns，其中后 3 次计入 `metrics`，所以 `step_ns = 21 / 3 = 7`。JSON 中的分数字符串（如 `"9/350"`）保留精确值。
- `capacity` 逐资源列出峰值、预算和修正。合成样例缺少校准修正，候选仍为 `PENDING`。未提供独立测量记录时，`Q` 中的五项检查均为 `NOT_RUN`，`formal_ranking` 为空。可在 `missing` 和 `gaps` 中查原因。

### 导出与复现

- `--export` 将计划与运行记录写入新文件。已有文件会被拒绝。
- `--schedule` 用于锁定调度。传入用 `costmodel.common.contracts.dumps` 单独编码的完整 `Schedule`，并配套相同训练配置。[快照编解码](costmodel/common/contracts.py) · [导出与回放示例](tests/test_offline.py)
- `--records` 指定含 `study.json`、`errors.json`、`blind.json` 的独立测量记录目录。CLI 在搜索和复现完成后核验适用范围、误差与盲测记录，资格结果单列于 `qualification` 和 `Q`。[证据检查逻辑](costmodel/validation/evidence.py)

## 复核与排错

| 现象 | 排查方法 |
| --- | --- |
| Python 找不到 `costmodel` | 检查工作目录是否为仓库中的 `tools/costmodel`，该目录下应同时有 `examples` 和 `costmodel`。 |
| 跨卡回放耗时异常 | 先核对毫秒单位、服务的工作量与曲线覆盖范围，再核对前驱和同卡串行顺序。检查基线时间是否足以容纳填入的服务。 |
| `step_ns` 为 `null` | 查 `local_gaps` 和候选 `reasons`。`--without-services` 会产生 `uncovered`，计算量仍可在 `work` 中查看。缺失的耗时不能按零计算。 |
| 没有候选结果 | 查 `error` 或 `static_outcomes` 的 `reason`、`location`，对照输入约束，并核对搜索预算。 |

用以下命令运行测试。持久化恢复依赖 POSIX 的 `fcntl` 文件锁，缺少该模块时会跳过对应测试。

```bash
python3 -B -m unittest discover -s tests
```
