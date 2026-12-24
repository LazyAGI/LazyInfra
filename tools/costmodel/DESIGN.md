# 训练 Cost Model 设计概览

[简介](README.md) · [使用说明](USAGE.md)

假设某次通信从 4 ms 缩短为 2 ms，同时还有一段 3 ms 的计算。若两者一起启动，下一阶段又必须等两者完成，等待时间只会从 4 ms 降到 3 ms。要估算整步收益，先要知道哪些工作可以重叠、下一阶段在等谁。

## 总体架构

![训练负载、资源限制、模型图、硬件拓扑和单事件性能模型共同决定配置搜索与性能评估的结果。](figures/system.png)

*图 1　搜索器提出候选配置，编译器生成逐卡执行计划，仿真器记录各卡运行过程。评估器算出步时和容量，供搜索器筛选后续分支。*

图 1 描述 [offline](costmodel/offline.py) 的搜索流程。给定模型、负载、硬件和实现目录后，搜索器按稳态步时比较满足容量与资格要求的候选。[projection](costmodel/projection.py) 从已有阶段耗时或流水线时间窗构建两张图，复用计划绑定和离散事件仿真器，比较改动前后的关键路径。

[absolute](costmodel/absolute.py) 直接估算一份 Flash 配置。它按物理流水段选择代表卡，展开微批和虚拟段，用设备峰值、给定效率或独立原语测量为计算和通信定价，再排出一次更新。它与 `projection` 共用固定时长任务的依赖排序和关键路径计算。[Flash 工作量](costmodel/model/absolute_flash.py) · [原语定价](costmodel/hardware/roofline.py) · [流水排程](costmodel/simulation/absolute_pipeline.py) · [公共 DAG](costmodel/common/dag.py)

### 按软件层查找源码

| 软件层 | 主要职责 | 代码入口 |
| --- | --- | --- |
| [common](costmodel/common/) | 共享记录、标识符、快照编解码、单位换算与字节计数 | [contracts.py](costmodel/common/contracts.py) · [units.py](costmodel/common/units.py) · [encoding.py](costmodel/common/encoding.py) |
| [task](costmodel/task/) | 固定比较条件，把负载、模型图、设备和实现目录组合成任务快照 | [prepare.py](costmodel/task/prepare.py) |
| [model](costmodel/model/) | 选择模型结构，构建前向、损失、反向和参数更新的符号图 | [model.py](costmodel/model/model.py) · [builder.py](costmodel/model/builder.py) · [graph.py](costmodel/model/graph.py) |
| [model/architectures](costmodel/model/architectures/) | 定义各模型的层、参数与算子调用顺序 | [projection.py](costmodel/model/architectures/projection.py) · [flash.py](costmodel/model/architectures/flash.py) |
| [model/operators](costmodel/model/operators/) | 按功能组织算子与组合逻辑，复用形状和工作量规则 | [默认注册表](costmodel/model/operators/__init__.py) · [注册接口](costmodel/model/operators/registry.py) · [公共规则](costmodel/model/operators/common.py) |
| [hardware](costmodel/hardware/) | 描述设备与拓扑，查询单事件时长和资源需求 | [hardware.py](costmodel/hardware/hardware.py) · [performance.py](costmodel/hardware/performance.py) |
| [planning](costmodel/planning/) | 推导逐卡操作与依赖，绑定执行流和同步信号 | [compiler.py](costmodel/planning/compiler.py) · [executable.py](costmodel/planning/executable.py) |
| [simulation](costmodel/simulation/) | 推进全局时钟，处理共享资源争用与内存分配 | [simulator.py](costmodel/simulation/simulator.py) |
| [evaluation](costmodel/evaluation/) | 回放候选，计算稳态指标与容量，生成时间线 | [replay.py](costmodel/evaluation/replay.py) · [evaluation.py](costmodel/evaluation/evaluation.py) |
| [search](costmodel/search/) | 枚举配置和调度分支，计算下界，记录覆盖范围与排名 | [search.py](costmodel/search/search.py) · [bounds.py](costmodel/search/bounds.py) |
| [validation](costmodel/validation/) | 核对服务覆盖、盲测和版本适用范围 | [evidence.py](costmodel/validation/evidence.py) |
| [baseline](costmodel/baseline/) | 为 `projection` 生成前后两套计划，按阶段曲线回放 | [projection_graph.py](costmodel/baseline/projection_graph.py) · [stage_engine.py](costmodel/baseline/stage_engine.py) |

## 按功能查找算子

下表列出 `default_registry()` 注册的 17 个算子。构图器按名称和版本查找定义。各功能模块共用形状检查、输出规格推导和矩阵乘计数逻辑，例如线性投影、分组矩阵乘和优化器中的矩阵乘都调用 `gemm`。[公共规则](costmodel/model/operators/common.py) · [注册入口](costmodel/model/operators/__init__.py)

| 功能 | 注册名 | 实现 |
| --- | --- | --- |
| 词表与特征查表 | `Embedding` | [embedding.py](costmodel/model/operators/embedding.py) |
| 线性投影与分组矩阵乘 | `Linear`、`GroupedMatmul` | [linear.py](costmodel/model/operators/linear.py) |
| 注意力与候选索引 | `SparseAttention`、`Index` | [attention.py](costmodel/model/operators/attention.py) |
| 专家路由、分发与合并 | `Router`、`Dispatch`、`Combine` | [moe.py](costmodel/model/operators/moe.py) |
| 激活 | `SwiGLU` | [activation.py](costmodel/model/operators/activation.py) |
| 归一化 | `RMSNorm` | [normalization.py](costmodel/model/operators/normalization.py) |
| 残差相加与多路混合 | `Add`、`Mix` | [residual.py](costmodel/model/operators/residual.py) |
| 张量归约、视图、复制与分段聚合 | `Reduce`、`View`、`Copy`、`Segment` | [tensor.py](costmodel/model/operators/tensor.py) |
| 损失与梯度 | `Loss` | [loss.py](costmodel/model/operators/loss.py) |

### 从模型功能追到算子

- Flash 从 token ID 开始建图。**Engram** 调用 `engram_lookup` 查表并用 `Segment` 聚合，再通过线性投影加到残差上。[查表与聚合](costmodel/model/operators/embedding.py) · [Flash 结构](costmodel/model/architectures/flash.py)
- **稀疏注意力**按可见配对数计算工作量，`rotary` 仅作为 `SparseAttention` 的属性。上下文并行（CP）的通信由规划层生成。[注意力规则](costmodel/model/operators/attention.py) · [CP 通信规划](costmodel/planning/patterns.py)
- **多路残差**在 `ResidualMix` 中组合。查看 mHC 风格的混合开销时，先看 `View` 和 `Linear` 如何生成系数，再看 `Mix` 如何统计混合与迭代归一化的工作量。[模型组合](costmodel/model/architectures/flash.py) · [残差规则](costmodel/model/operators/residual.py)
- **视觉编码**在 `Vision` 中组合线性投影与注意力。图像块合并与特征回填复用 `Segment`。[视觉模块](costmodel/model/architectures/flash.py) · [图像块处理](costmodel/model/operators/vision.py)
- **优化器**的入口是 `UpdateBuilder`。它根据梯度和参数组构建更新图，处理溢出、逐元素或矩阵更新与新版本发布。[优化器实现](costmodel/model/operators/optimizer.py)

若要单独估算分词、PLE、RoPE 或其融合版本、线性注意力、GDN、图像解码等操作的开销，需要补充相应的计算规则和服务数据。

### 两个模型怎样复用一个算子

`ModelAnalyzer` 按任务选择模型结构。模型通过 `GraphBuilder.apply("Linear", …)` 发起调用，构图器从 `OpRegistry` 查找 `LinearOp`。两种结构复用相同的形状推导、计算量和反向规则，各自声明权重。即使权重形状相同，每次调用也会生成独立的 `OpNode`，记录模块路径、输入、属性与输出。[算子复用测试](tests/test_operator_reuse.py)

| 调用位置 | 输入与权重 | 输出与前向计算量 |
| --- | --- | --- |
| 单卡样例的 `ProjectionModel` | 输入为 `2 × 3`，权重 `W` 为 `5 × 3`，调用时转置权重 | 输出为 `2 × 5`，共 `2 × 2 × 3 × 5 = 60` FLOP |
| DeepSeek Flash 注意力的第一段 Q 投影 | 输入为 `m × 5120`，该层的 `q1` 权重为 `5120 × 1280` | 输出为 `m × 1280`，共 `2 × m × 5120 × 1280` FLOP |

这里的 `m` 是输入行数。Flash 还包含稀疏注意力、专家路由与分组矩阵乘。展开训练图需要提供逐层操作、梯度、共享关系与匹配的负载，估算步时还需要对应的实现规则与服务数据。

## 执行计划编译器

![逻辑图经并行切分、资源映射和计算图变换，生成局部操作与通信事件，再由调度器安排执行顺序。](figures/compiler.png)

*图 2　并行布局决定分片，物理拓扑决定可用路径。编译器将计算、通信和存储依赖写进每个 rank 的指令。*

`PlanCompiler.lower` 生成基础中间表示（`BasePlan`）。同一切分可以尝试不同的流数量、指令顺序和优先级。`SchedulePlanner` 给出调度，`PlanCompiler.bind` 核对依赖，生成可回放的 `ExecutablePlan`。只改流优先级时可以复用基础计划。改动重算策略可能新增计算和通信，需要重新编译。

## 离散事件仿真器与性能评估器

![就绪队列、资源仲裁器和设备与主机内存池共用仿真时钟，记录时间戳、资源占用与等待原因。](figures/simulator.png)

*图 3　同一序列的所有 rank 共用一条时间轴。完成信号解除等待，资源仲裁和内存分配决定下一个操作何时能启动。*

`Simulator.run` 为每条回放序列创建独立的 `SimulationRun`。仿真器先按上一时间段的速率结算工作，再处理同一时刻的完成、释放和启动，更新资源份额后推进时钟。`Evaluator` 读取每条序列的 `RunRecord`，结合有效工作量与容量预算评估候选。

### 如何计时

一次更新以最后一个必需的完成信号为终点。默认要求连续 3 个周期的归一化边界状态一致，周期平均步时的极差不超过其中位数的 1%，随后再计时 3 个周期。压力序列参与容量检查。速度指标仅汇总计时序列，按序列权重累加分子、分母后相除。

- `step_ns` = 计时窗口总时长（ns）÷ 尝试更新次数。
- `tgs` = 有效 token 总数 ÷ 窗口总秒数 ÷ 设备数。
- `mfu` = 有效 FLOP ÷（窗口总时长（ns）× 各设备参考精度峰值之和（FLOP/ns））。缺少参考峰值时该值为空。

### 如何判定容量

硬件容量和传输量用 B，带宽用 B/ns。设备可用预算等于物理容量减去预留量。仿真器记录分配器保留的空间，分别检查设备、主机和锁页内存等资源。原始峰值超预算可以排除候选，峰值在预算内还要检查轨迹完整性和同版本的误差修正。[容量判定](costmodel/evaluation/capacity.py)

## 配置搜索器

![搜索器扩展部分配置，剪去不可行或无法改进的分支，评估完整配置并保存可行、拒绝或待定结果。](figures/search.png)

*图 4　步时下界限制了一个分支可能达到的最快速度。只有满足资格要求的可行解才能用于速度剪枝。*

`SearchSession` 外层选择并行切分、放置和实现策略，内层搜索逐卡调度。搜索和直接回放通过同一个 `CandidateRunner` 应用候选的内存池与取回并发限制。`offline` 对每个已评估候选独立编译并回放，核对摘要。`coverage` 和 `stopped` 给出评估范围与停止原因。[回放逻辑](costmodel/evaluation/replay.py)

## offline 与 projection 如何共用执行计划

```mermaid
flowchart TB
    Architecture["model/architectures · 模型结构"] --> Builder["GraphBuilder · 构建训练图"]
    Common["operators/common · 公共规则"] --> Operators["按功能组织的算子定义"]
    Operators --> Registry["OpRegistry · 名称与版本"]
    Registry --> Builder
    Common --> Update["UpdateBuilder · 优化器更新"]
    Update --> Builder
    Builder --> Prep["CostModel.prepare · 任务快照"]
    Offline["offline.analyze"] --> Prep
    Prep --> Search["SearchSession · 配置与调度"]
    Search --> Training["PlanCompiler.lower · 基础计划"]
    Project["projection.project"] --> Pair["baseline · 基线与改动后的阶段图"]
    Training --> Bind["PlanCompiler.bind · 绑定调度"]
    Pair --> Bind
    Bind --> Sim["Simulator.run · 事件回放"]
    Sim --> Record["RunRecord · 执行记录"]
    Record --> Eval["Evaluator · 稳态步时与容量"]
    Record --> Check["baseline · 核对终点与关键路径"]
    Eval --> Result["SearchResult · 覆盖与排名"]
    Check --> Gain["projection · 吞吐增幅"]
```

*图 5　箭头表示数据流。模型结构给出调用顺序，算子注册表提供每次调用的计算规则。`offline` 从训练图搜索候选，`projection` 从已有耗时构建计划。*

`common` 统一毫秒和纳秒之间的换算，并按数据类型、分组、填充和对齐计算存储及通信字节数。各层还通过这里定义的标识和版本化记录关联同一份计划。

导出的训练快照用 `schema` 标识预处理任务（`D03.v1`）、基础计划（`D05.v1`）、调度和可执行计划（`D06.v1`）、事件记录（`D08.v1`）与候选评估（`D09.v1`）。搜索结果（`D10.v1`）按候选键关联计划与评估。

## 从阶段耗时估算跨卡改动的收益

[建图逻辑](costmodel/baseline/projection_graph.py) 先让基线图复现输入的时间，再复用图中未改动的部分。两种输入对应不同假设。

- **阶段总耗时**只给出各卡经过的时间。模型先假设各卡同时到达，扣除已知服务后把余量对半放在服务前后，再根据各卡实际到达时间从后半段扣除同步等待。若剩余时间为负，基线就无法成立。
- **流水线时间窗**给出每个节点的起止时刻。模型保留本卡空闲且上游数据到达之后的额外发射延迟，以及节点内未替换的工作时长。改动后重新计算跨卡等待。

[阶段回放引擎](costmodel/baseline/stage_engine.py) 把工作表示为有向无环图。每个节点属于一张卡（`rank`）上的一条串行队列（`lane`）。同队列按输入顺序执行，额外前驱表示必须等待的完成信号。跨卡依赖本身只表达等待，传输耗时由显式服务或给定时长提供。

对每个节点取所有前驱的最晚完成时间作为开始时间，源节点从 0 开始。加上本节点时长即可得到完成时间。最晚完成的终点决定步时，沿最晚前驱回溯可得到一条关键路径。改动可能使另一条路径成为瓶颈，因此前后两张图分别求解。

[阶段服务曲线](costmodel/baseline/stage_services.py) 使用工作量和毫秒数配对。同一工作量取中位数，区间内线性插值，区间外按最近端点的单位工作量耗时外推。服务时长换算为整数 ns，至少为 1 ns。曲线体现给定条件下的阶段耗时，其他队列的争用和跨步重叠需要调用方在输入中体现。

相同工作量下，吞吐增幅为 `100 × (基线总时长 / 改动后总时长 − 1)`。例如每步从 4 ms 降至 3 ms，步时减少 25%，吞吐提高约 33.3%。多步比较直接用总时长计算。

## 哪些结果可以用于决策

合成样例可核对依赖、单位、内存预算及计算过程。回放摘要一致说明给定输入可复现。把某个阶段的耗时比值或差值迁移到目标平台时，收益还依赖于工作量、重叠和迁移假设。

训练入口对校准数据另做检查。服务查询会核对硬件、形状、精度、布局、实现版本等信息，测量点还需提供计时条件、预热、重复观测和稳定性证据。缺少匹配时保留缺口和可计算的下界。单凭硬件峰值无法确定实际步时。[校准逻辑](costmodel/hardware/calibration.py)

正式评估还要检查局部服务覆盖、参照负载、盲测误差、候选域及版本范围等证据。未提供记录时，五项检查均为 `NOT_RUN`。跨卡回放始终输出 `formal: false`，适合筛选值得进一步实测的方案。[证据检查](costmodel/validation/evidence.py)
