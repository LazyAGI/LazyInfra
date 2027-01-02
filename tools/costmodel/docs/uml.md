# 训练 CostModel 的 C++20 核心

C++20 静态库的 A 阶段生成已经求导的 ModelIR，C 为每个并行候选生成 PartitionedIR。两者都能在独立的 C++ 进程运行。Python 负责 Lark DSL、模型展开、扩展和用户交互。绿色是本次实际执行的路径，橙色虚线框是使用样本或占位表的部分。

```mermaid
flowchart TB
    X["ModelExtractor · 样本或手写 Flow"] --> D["Python · Lark 展开"]
    D --> R["PredictRequest"]
    H["HardwareCalibrator · 硬件样本"] --> R
    R --> P["C++ · CostModel.predict"]
    P --> A["A · ModelIRBuilder<br/>绑定规格与求导"]
    A --> M[("ModelIR")]
    M --> B["B · ParallelPlanner<br/>按序给出候选"]
    B --> |Mesh 与工作策略| C["C · DistributedCompiler.compile"]
    M --> C
    C --> T["partition · 静态编译<br/>局部规格、依赖与工作量"]
    T --> I[("PartitionedIR")]
    I --> G["DistributedIR<br/>持有模板，逐卡表为空"]
    G --> S["Scheduler · 每策略一份计划"]
    S --> F["Simulator.run_batch"]
    F --> E["PlanEvaluator · 收集结果与拒绝"]
    E --> U["Prediction"]
    classDef green fill:#e1f5ef,stroke:#197569,color:#123d38
    classDef blue fill:#e9f0ff,stroke:#486fae,color:#173967
    classDef future fill:#fff7eb,stroke:#b17637,stroke-dasharray:4 4,color:#764913
    class D,P,A,C,T green
    class M,I,R blue
    class X,H,B,G,S,F,E,U future
```

## 预测入口

[CostModel::predict](../native/predict.cpp) 每次创建独立的收集器。模型、候选图与各项诊断保留在 Prediction 中，预先筛掉候选或调度全部拒绝时也可以检查已完成的阶段。下面以默认容量 4 为例。更小的批在计划凑满时立即提交，结果逐个校验计划身份，最后按候选与策略原序显示。

```mermaid
sequenceDiagram
    participant U as Python
    participant M as CostModel
    participant A as Builder
    participant B as Planner
    participant C as Compiler
    participant S as Scheduler
    participant D as Simulator
    participant E as Evaluator
    U->>M: predict(request)
    M->>A: build_many
    A-->>M: 1 个 ModelIR
    M->>B: search
    B-->>M: tp2、tp2-sp
    loop 每个候选
        M->>C: compile
        C->>C: partition
        C-->>M: 图与切分模板
        M->>S: generate_plans
        S-->>M: 2 份计划
    end
    M->>D: run_batch(4)
    D-->>M: 4 条 INCOMPLETE
    M->>E: 校验身份后 add_results
    M->>E: finish
    E-->>M: 空排名、4 条记录
    M-->>U: Prediction 附图与统计
```

[DistributedCompiler](../native/compiler/distributed.cpp) 按逻辑图、Mesh 和候选策略复用静态模板。主循环在请求内索引已通过校验的候选，Python 编译器调用 `super().compile()` 时也能复用。含 Python 算子回调的图保留各自的编译调用。不同候选有独立的 DistributedIR。同一候选的策略共享图，计划各有独立身份。微批按 `by_microbatch` 取 `partitions`，只有单模板图提供 `static_ir`。逐卡表、物理计价、提交和事件均为占位，默认返回带原因的 `INCOMPLETE`。

## 迁移依据

沿用早期 4.2 万行实现的逐卡依赖建模和版本化思路，跨层和跨 rank 共享确定性的计算模板。每个节点独立绑定参数所有者、引用和存储，每个 rank 保留通信端点、依赖、资源引用和显存生命周期。精确时间和比率使用 Boost 多精度有理数，短资源列表用 Boost small_vector。连续存储、有序小端口表和构建期索引用 C++20 标准库。

先固定 `475a408` 源码与三组正式模型基线，依次迁移算子、逻辑图、静态编译，最后切换 DSL 和 CLI。设计期预计从 5,867 行增至 8,500–10,500 行，含模型、测试和文档。原预算约 2,500 行算子、2,700 行 IR 和编译、1,500 行绑定与接口。实测分项见文末。

## 所有权与扩展

```mermaid
classDiagram
  Registry *-- Definition
  Definition o-- Schema
  Definition o-- Op
  Definition o-- Component
  Op <|-- Linear
  Op <|-- PythonOp
  PythonOp --> Definition : 原生回退
  Op : infer(InferContext) LogicalResult
  Op : backward(BackwardContext) BackwardResult
  Op : partition(PartitionContext) PartitionResult
  Op : workload(WorkloadContext) WorkProfile
  ModelIRBuilder --> ModelIR
  ModelIR *-- Node
  Node --|> Definition
  Node o-- LogicalResult
  Node o-- BackwardResult
  LogicalResult *-- TensorSpec
  LocalTensorSpec *-- TensorSpec
  Templates ..> Node : bind
  Templates o-- Plan
  Plan *-- PartitionResult
  Plan *-- Phase
  PartitionedIRBuilder --> PartitionedIR
  PartitionedIR *-- LocalValue
  LocalValue *-- LocalTensorSpec
  PartitionedIR --> ModelIR
  DistributedIR --> PartitionedIR : partitions
  Prediction --> DistributedIR : graphs
  SimulationResult --> ExecutablePlan : plan
  ExecutablePlan --> DistributedIR
  RunState *-- RankState
  RunState --> ExecutablePlan
```

- [Registry](../native/ops/registry.hpp) 每个名称只注册一次。Definition 持有规则、Schema、回调位和可选的只读组件。Node 引用同一套规则，按拓扑保存自己的路径、端口、参数、need、dy 和具体依赖。ModelIR 与 PartitionedIR 以 `shared_ptr<const …>` 发布，Python 子视图保活父图。查询快照、文件序列化和 Python 回调参数按需复制。多个候选共享 ModelIR，多份调度共享逐卡图，每次执行新建 RunState。
- [TensorSpec](../native/common/spec.hpp) 记录 shape、dtype 和逻辑末维分段 segments。分段代表融合投影的独立输出区间，C 需要检查每段能否均分。[LocalTensorSpec](../native/parallel/mesh.hpp) 按值携带逻辑规格和 layout、stage、padded。局部大小由实际 Mesh 推导，LocalValue 保存具体形状、步长、分配和视图偏移。TP 只调整 Linear 的局部计算与通信。
- [算子库](../native/ops) 的 108 个名称和迁移前一致。catalog 声明端口与属性，basic、backbone、communication 分别实现各族规则。UpProj、DownProj、OutProj 共享 Linear，QKV 共用分片与 GEMM，保留三输出和独立的反向读写。Attention 的稠密、索引和稀疏路径按规则选取。逻辑算子身份、实现和分片在不同字段表达。
- [PythonOp](../native/bindings/ops.cpp) 是绑定层的 trampoline。Python 的 Linear 是指定原生基类规则的 Op 子类。注册时比较四个方法的实现，固定重写位。零重写直接注册原生规则。部分重写由 C++ 按位分派，调用 Python 时获取 GIL。可留存的上下文共享不可变的 Schema 和逻辑结果，同一节点的 workload 回调共用一份分片快照，各阶段分别持有自己的 Phase。纯 Python 扩展也通过 Schema 和 register_op 接入。Python 实现随注册表和图引用保活，文件记录名称与版本，加载端需在对应运行环境注册该实现。
- 模型结构组合由 DSL 展开成多个节点。原子算子的成本组合本轮只保存 Component 名称和参数，继续执行已注册的规则。组件表达式求值留待后续，声明本身产生零个额外的张量、核启动和依赖。
- [DSL](../costmodel/dsl) 先静态校验所有分支，再检查实际展开。Signature 按需读取并共用 C++ Schema，保留 Flow 字面量类型，在 JSON 参数入口按枚举声明转换字符串。原生入口再次校验外部数据。检查宏只计算一次条件，失败时格式化表达式与源码位置，Release 下继续执行。绑定映射 CostModelError、ShapeError、FormatError，节点上下文补充路径、算子、行号和相关端口。

## 两阶段调用和编译数据流

```mermaid
sequenceDiagram
  participant U as 调用方
  participant A as ModelIRBuilder
  participant O as 算子规则
  participant C as partition
  participant W as 权重与重算
  participant G as 梯度归并
  participant D as 分布式 Builder
  alt 新模型
    U->>A: 有序调用、输入、求导目标
    A->>O: infer 逻辑规格和参数
    A->>O: backward 活跃依赖
    A->>A: 绑定实际前向引用和条件写入
  else 读取已有求导结果
    U->>A: Flow IR 2
    A->>A: 恢复顺序、验证声明与规则版本
  end
  A-->>U: 共享只读 ModelIR
  loop 每个并行候选
    U->>C: 图句柄、Mesh、训练选项
    loop 按拓扑绑定节点
      opt 原生模板未命中或有回调
        C->>O: partition 计算局部规格
        C->>O: workload 按阶段计算负载
      end
      C->>W: 登记参数和按读恢复
      W->>D: 分配与恢复
      C->>D: 记录前向阶段
    end
    C->>W: 由 forward_reads 选择重算
    W->>D: 回放必要的前向阶段
    C->>G: 逆序收齐梯度贡献
    G->>O: 按实际梯度布局选边界转置
    G->>D: 梯度写入与归并
    G->>W: 参数梯度归位与同步
    W->>D: 登记同步
    C->>D: publish 校验
    D-->>U: PartitionedIR
  end
```

**A 阶段。** [ModelIRBuilder](../native/ir/model.cpp) 按端口顺序保存逻辑声明。[Autograd](../native/ir/autograd.cpp) 从 inputs 和可训练参数传播活跃性，考虑 freeze、stop，再从 targets 逆向求 need 和 dy。targets 缺省时选浮点输出，空数组表示无种子。对每个节点固化 reads、writes、aliases 和 forward_reads，按求导需要写辅助值。A 的上下文只包含逻辑信息。CLI 从 Mesh.option_names 读取候选选项，完成 A 后再实例化 Mesh。完整图的目标发生变化时，显式请求重新求导。

**Flow IR 2。** [写入](../native/ir/flow.cpp) 保留旧字段，增加顶层 `logic`，用数组保存拓扑、导出顺序和去重后的端口与阶段声明，同时保存别名、版本和分段。[加载](../native/ir/load.cpp) 按显式顺序恢复。旧文件依据 n 序号、Schema 端口、参数序号、已有种子和逻辑依赖还原。仅前向旧文件从入口输出数组或显式 targets 恢复目标，等值输出按名称稳定匹配，再执行一次缺失的求导。新旧完整文件加载直接复用求导结果。重复写、悬空引用和版本冲突报错。

**C 阶段。** [partition](../native/compiler/compiler.cpp) 编排下表各步骤。Python 整图建图、加载、编译和批量候选编译在原生计算期间释放 GIL。`partition_batch` 在一次跨语言调用内逐个编译候选，可由多个线程并发读取同一 ModelIR。

| 模块 | 只读输入 | 负责的状态和输出 |
| --- | --- | --- |
| [Partition 与 Workload](../native/compiler/templates.cpp) | 逻辑声明、分片输入和实际 Mesh | 局部端口规格、梯度布局、分阶段 FLOPs、访问范围、临时空间和传输需求 |
| [Weight](../native/compiler/weights.cpp) | 参数所有者、版本、切片、stage 和生存期策略 | 私有恢复表，按作用域和读请求恢复、绑定、同步 |
| [Recompute](../native/compiler/recompute.cpp) | 选区、forward_reads、依赖和随机状态声明 | 局部重放集合，引用已有前向模板 |
| [Gradient](../native/compiler/gradients.cpp) | 求导声明、已绑定端口和局部模板 | 私有贡献表，逆序归并，选择转置，跨 stage 先将梯度送回所有者 |
| [Communication](../native/compiler/communication.cpp) | 站点、组、方向和载荷 | 写入当前阶段的流量、归约计算和填充区开销，返回策略索引 |
| [PartitionedIRBuilder](../native/compiler/builder.hpp) | 各 Pass 的请求 | 唯一写入者，声明值、分配、别名、依赖、阶段和最终一致性校验 |

Builder 只对外提供 const 图视图及写入方法。连续表通过 NodeId、ValueId、ParameterId、LocalId、StepId 和 AllocationId 区分引用类型。别名保留物理步长并核验最后一个地址。度数 p 的集合通信按完整载荷乘 (p−1)/p 向上取整，AllReduce 翻倍，点到点按完整载荷计。每次失败丢弃未发布的图。

## 模板复用

缓存由一次建图或一次候选编译独占，跨线程共享只读结果。注册表读写用共享互斥锁，模板查找无需跨线程同步。模板数上限为本轮实例数，索引随阶段结束释放，逻辑模板随 ModelIR 释放。新调用天然隔离符号、规则、并行配置和选项变更。

| 结果 | 等价条件与处理 |
| --- | --- |
| 逻辑规格 | 同一注册表内的算子名、完整绑定属性、按名称及端口顺序编码的实际输入规格，包含 dtype、分段和可选端口缺席信息 |
| 反向依赖 | 同一逻辑模板加 need 与 dy。命中后按当前实例重新绑定具体引用。加载和独立计算时逐项核对声明再分配图内语义 ID |
| 分片和阶段负载 | 一个候选内以包含逻辑规格、属性和求导声明的反向模板 ID，加全部局部输入为键，含布局、stage 和 padding。规则与 Mesh 在作用域内固定。关闭 A 的计算复用后 C 仍可命中 |
| Python 规则 | 重写 infer 时逐次推导。重写 infer 或 backward 时逐次生成反向声明。含回调的节点逐次分片与计量，避免跨越可变 Python 状态复用 |
| 梯度转置与小量运算 | 梯度归并后按真实布局算转置。简单形状、字节换算、计数和流量公式直接计算，每个阶段都保留真实负载 |
| 物理计价接口 | 将来以完整负载、实现、硬件、通信拓扑和校准版本为键。资源竞争、端点状态和显存事件归运行实例 |

**SenseNova 反例。** TP2+SP 的 n31 和 n2425 前向都是 AllGather。n31 收到部分和，反向 ReduceScatter 发送 67,108,864 字节。n2425 收到完整梯度，反向本地 Slice 发送 0 字节。只有收到实际梯度后才确定物理转置。[边界实现](../native/ops/communication/boundary.cpp)

**ETP 拓扑。** 总设备数为 TP × DP × CP × EP × PP。采用 TP 内连续子组，要求 ETP 整除 TP。TP4、ETP2 对应分片组 [0,1]、[2,3] 和同分片副本组 [0,2]、[1,3]。旧路径把四份序列分片和两份特征分片相乘，四张卡只计入了一半专家工作。新路径先按原序列片执行 EP 路由，再在 ETP 组内收齐 token、概率与路由，特征由 ETP 分片，序列由副本坐标分片。算子规则提供收齐前的布局，Schema 声明通信组，Builder 据此写入中间值和阶段。Combine 反向同样收齐，逆向传输仅读取所拥有的序列片。专家参数梯度按同分片副本同步。输入已复制的路由段沿用原有路径。[专家算子](../native/ops/backbone/experts.hpp) · [拓扑](../native/parallel/mesh.cpp)

## 初次 C++ 迁移的验收记录

在 macOS arm64、Apple M5、Python 3.13.0、C++20 Release 下，用外部进程组设置 150 秒硬超时。静态回归从读取模型前开始至全部断言完成耗时 50.97 秒，包含逐字段比较。独立比较缓存开关下的嵌套字段、类型、列表顺序、访问、存储、依赖、计量和汇总。只忽略 JSON 对象成员顺序。

- 三份 ModelIR 的原字段与基线全部相同。新增的 logic 也通过了缓存开关对照和 JSON 键重排回读。TP2+SP 下新旧完整图载入后再次编译，infer 和 backward 调用均为零。
- DeepSeek 17、Qwen 17、SenseNova 15 组静态编译均通过缓存开关全字段对照。47 组和历史结果逐字段一致。另两组为 TP4、DP2、SP、EP2、ETP2、ZeRO3 的 16 卡配置，按正确拓扑独立核算。
- 两组修正涉及 DeepSeek 的 40 个序列分片路由段和 Qwen 的 49 个，分别增加 80、98 个收齐阶段。按每个专家 GEMM 的局部输入元素数 × 输出宽度 × 2 核验 120 + 98 个算子及其反向阶段，核对收发字节、引用、参数同步、未受影响的子图及全图合计。DeepSeek 另有 3 个路由段输入已复制。
- 每个模型的 15 个公共配置包含单卡、单独 SP、TP2、TP2/4+SP、DP4、DP4+TP2+SP、ZeRO1/2、ZeRO3+TP4+SP、FSDP4+TP2 两种 SP 选项、GTP8+TP2+SP、带重算的 FSDP2 和 GTP4 两组 TP2+SP。两个 MoE 模型另测 EP2 及上述 16 卡配置。
- 独立 C++ Release 测试通过，动态依赖只有 libc++ 与 libSystem。另用独立 C++ 程序读取 gzip 文件，逐项验证了从新旧 ModelIR 编译的 49 组结果完全相同，并对比三个模型的 TP2+SP Python CLI 产物。独立程序校验耗时 27.60 秒。Python 3.9、3.13 隔离安装 wheel 后各通过 16 项测试。三个模型走通 build、lower、show，单卡与 TP2+SP 的落盘结果分别对照基线。正式模型覆盖 99 个算子，另有 4 项测试覆盖其余 9 个。[测试入口](../tests)

### TP2+SP 调用次数

原 Python 版以算子构造和 backward 入口计数，通信边界的直接声明单列在求导逻辑中。A 的 TC 与 CUDA 列按各自计量函数的调用统计。

| 模型 | A 推导 / 反向 | A TC / CUDA | C 直接推导 / 反向 | 旧图加载加 C 推导 / 反向 |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek | 2962 / 2445 | 2009 / 3038 | 2962 / 2445 | 5733 / 4890 |
| Qwen | 3511 / 3138 | 2926 / 3751 | 3511 / 3138 | 6903 / 6276 |
| SenseNova | 2440 / 2091 | 1873 / 1727 | 2440 / 2091 | 4871 / 4182 |

新核心每格为「开启时实际调用 / 关闭时实际调用 · 命中率」。反向次数包含通信边界的声明。A 的 partition 和 workload、C 的 infer 和 backward 均为 0。模型在四个算子方法上的 Python 回调均为 0。只重写 Linear.workload 的单节点测试回调 3 次，分别对应 Forward、Dgrad、Wgrad。两个全自定义 Gate 的回调依次为 2、2、2、4。

| 模型 | infer | backward | partition | workload |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek | 213 / 2962 · 92.81% | 172 / 2771 · 93.79% | 216 / 2962 · 92.71% | 425 / 6360 · 93.32% |
| Qwen | 100 / 3511 · 97.15% | 90 / 3392 · 97.35% | 110 / 3511 · 96.87% | 242 / 7937 · 96.95% |
| SenseNova | 74 / 2440 · 96.97% | 67 / 2431 · 97.24% | 76 / 2440 · 96.89% | 168 / 5476 · 96.93% |

### 静态端到端耗时与峰值内存（475a408 与 3a35353）

使用同一份 TP2+SP 训练配置。每种模式运行三轮并轮换顺序，列出各列独立中位数。冷启动自 Python 脚本入口、导入模块和读取配置之前计时，热运行在同一进程释放前一份图后重新读配置。每次都完整展开 DSL 和建图，缓存仅作用于当次 A 和 C。单调时钟止于两份 JSON 序列化、gzip 级别 3 压缩并原子落盘。RSS 取进程峰值，热运行包含冷运行的高水位。测量范围止于静态产物，完整预测将另外包含逐卡编译、调度、仿真和汇总。

| 模型 | 进程 | 模板 | 导入与读取 ms | A 含 DSL ms | C ms | 输出 ms | 总计 ms | RSS MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek | 冷 | 原版 | 56.93 | 376.80 | 160.38 | 86.52 | 685.97 | 113.6 |
| DeepSeek | 冷 | 关闭 | 44.16 | 46.15 | 16.06 | 190.45 | 294.82 | 105.0 |
| DeepSeek | 冷 | 开启 | 42.48 | 42.05 | 9.51 | 164.42 | 257.76 | 95.0 |
| DeepSeek | 热 | 原版 | 0.17 | 372.05 | 162.77 | 85.09 | 619.42 | 122.2 |
| DeepSeek | 热 | 关闭 | 0.14 | 39.73 | 15.62 | 187.05 | 243.23 | 119.6 |
| DeepSeek | 热 | 开启 | 0.12 | 37.69 | 9.71 | 164.20 | 211.72 | 115.6 |
| Qwen | 冷 | 原版 | 57.35 | 439.62 | 212.50 | 100.18 | 814.55 | 132.7 |
| Qwen | 冷 | 关闭 | 45.66 | 43.09 | 19.46 | 215.49 | 326.09 | 118.3 |
| Qwen | 冷 | 开启 | 45.63 | 43.21 | 12.79 | 203.33 | 306.38 | 104.3 |
| Qwen | 热 | 原版 | 0.19 | 427.39 | 195.70 | 100.39 | 722.50 | 139.5 |
| Qwen | 热 | 关闭 | 0.14 | 39.40 | 18.28 | 210.54 | 268.51 | 137.9 |
| Qwen | 热 | 开启 | 0.14 | 39.91 | 13.14 | 201.69 | 255.30 | 129.8 |
| SenseNova | 冷 | 原版 | 56.80 | 311.10 | 147.43 | 70.95 | 586.72 | 102.9 |
| SenseNova | 冷 | 关闭 | 42.35 | 28.38 | 12.19 | 147.35 | 230.46 | 100.5 |
| SenseNova | 冷 | 开启 | 42.49 | 27.87 | 7.54 | 135.79 | 213.40 | 96.6 |
| SenseNova | 热 | 原版 | 0.16 | 307.77 | 159.30 | 73.08 | 537.85 | 111.2 |
| SenseNova | 热 | 关闭 | 0.12 | 24.61 | 12.21 | 149.52 | 186.68 | 122.0 |
| SenseNova | 热 | 开启 | 0.12 | 23.68 | 7.85 | 137.52 | 168.41 | 112.7 |

相对原版，开启缓存的冷启动加速 2.66–2.75 倍。单看缓存增益，C 冷运行缩短 34%–41%，完整静态输出缩短 6%–13%。A 的总耗时受 DSL 展开、跨语言输入转换和实例绑定影响，Qwen 冷运行的 A 相差 0.12 ms。缓存保留整组模板和重复声明的共享，简单算术直接执行。写出完整产物占冷运行 64%–66%，其绝对时间也高于原版。SenseNova 热运行峰值比原版多 1.5 MiB，比关闭缓存少 9.3 MiB。

### 初次迁移时的代码量

统计 `tools/costmodel` 跟踪文件的物理行，含空行与注释。为便于比较，把原来的 parse.py 和 flow.lark 计入 DSL，ops.py 计入算子，旧 Python IR 包的其余文件计入逻辑图。新版 C++ 共 6,978 行，Python 包内 1,000 行 .py 加 54 行 Lark 文法。按 Git 重命名检测，包内 .py 从 4,383 行中删除 3,608 行，新增 225 行，净减 3,383 行（77.2%）。

| 模块 | 475a408 | 本次 |
| --- | ---: | ---: |
| Python DSL 与文法 | 655 | 702 |
| Python 算子实现或扩展入口 | 1556 | 64 |
| Python 逻辑图 | 966 | 36 |
| Python 编译与编译接口 | 960 | 37 |
| Python 公共能力、CLI、其他接口 | 300 | 215 |
| Python 绑定类型声明 | 66 | 0 |
| C++ 公共能力 | 14 | 225 |
| C++ 并行与局部规格 | 0 | 210 |
| C++ 算子、Schema 与注册 | 0 | 2839 |
| C++ ModelIR、Autograd 与读写 | 0 | 988 |
| C++ 静态编译、校验与输出 | 0 | 1628 |
| C++ 硬件、计划、仿真与评估接口 | 168 | 366 |
| pybind11 | 70 | 722 |
| **实现与接口合计** | **4755** | **8032** |
| 正式模型与配置 | 761 | 761 |
| 测试 | 69 | 377 |
| 构建与忽略规则 | 47 | 61 |
| 文档 | 235 | 281 |
| **全部** | **5867** | **9512** |
