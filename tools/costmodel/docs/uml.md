# 训练 CostModel 的类图与时序图

[项目入口](../README.md) · [逻辑建图](#逻辑建图) · [初筛与计划](#初筛与计划) · [仿真与评估](#仿真与评估) · [完整预测](#完整预测) · [双流执行示例](#双流执行示例)

实心菱形表示持有数据，空心菱形表示共享引用，虚线表示调用或构建。图中的 `interface` 对应 Python Protocol 或 C++ 纯虚接口，`abstract` 表示抽象基类。已有代码可以执行逻辑建图和静态分布式推导。完整预测和双流执行两张时序图描述后续实现应满足的行为。

## 逻辑建图

A 接收手写或提取的 Flow 文本。Lark 解析模型组合，Python Op 声明端口和求导规则。每次调用的逻辑反向阶段都能追溯到前向值或参数所有者。

```mermaid
classDiagram
    direction TB
    class ModelExtractor {
        <<interface>>
        +extract(source, structure) str
    }
    class IR["costmodel.ir"] {
        <<module>>
        +trace(source, inputs, goals) ModelIR
        +differentiate(model, goals) ModelIR
    }
    class GradientTargets {
        targets
        inputs
        freeze
        stop
    }
    class Graph {
        +build(arguments) dict
        +expand()
    }
    class Op {
        +bind()
        +infer()
        +gradients()
        +forward(need, dy)
        +backward(need, dy)
    }
    class Linear {
        +backward(need, dy)
    }
    class ModelIR {
        forward
        backward
        seeds
        +portable()
    }
    class FlowText["Flow DSL · str"]
    ModelExtractor ..> FlowText : 生成
    IR ..> FlowText : 读取
    IR ..> Graph : 解析并展开
    IR ..> Op : 绑定端口和阶段
    IR ..> ModelIR : 逻辑求导
    ModelIR o-- GradientTargets : goals
    Op <|-- Contract
    Contract <|-- Linear
    Op ..> Spec : 规格
    Op ..> Phase : 读写声明
```

以 `g → Linear` 为例，Dgrad 读 dY 和 W，Wgrad 读 X 和 dY。二者共享 dY。冻结 W 时，求导路径会去掉 Wgrad 及其对 X 的读取。[建图入口](../costmodel/ir/autograd.py) · [Linear 声明](../costmodel/ir/ops.py) · [联合图检查](../tests/unit_checks.py)

## 初筛与计划

B 用模型、负载和校准后的硬件信息估算显存与性能。C 为每个候选绑定一次逐卡工作量、通信和存储，再选择调度策略。两份计划可以引用同一份只读逐卡图。

```mermaid
classDiagram
    direction TB
    class Calibrator {
        <<interface>>
        +calibrate() HardwareModel
    }
    class Searcher {
        <<interface>>
        +screen() Iterable
    }
    class ParallelCandidate {
        candidate_id
        mesh
        device_by_rank
        stage_by_layer
        replica_by_microbatch
        estimated_bytes_by_rank
    }
    class Compiler {
        <<interface>>
        +compile() DistributedIR
    }
    class Scheduler {
        <<abstract>>
        +strategies() Sequence
        +plans(graph, hardware) tuple
    }
    class ScheduleStrategy {
        <<interface>>
        +schedule(graph) ExecutablePlan
    }
    Calibrator ..> HardwareModel : 校准
    Searcher ..> HardwareModel
    Searcher ..> Workload
    Searcher ..> ModelIR
    Searcher ..> ParallelCandidate : 预估排序
    Compiler ..> ParallelCandidate
    Compiler ..> DistributedIR : 逐卡绑定
    Scheduler ..> DistributedIR
    Scheduler ..> ScheduleStrategy : 选择
    ScheduleStrategy ..> ExecutablePlan : 生成
    DistributedIR --o ExecutablePlan : 共享
    Submission --* ExecutablePlan : 流序与等待
```

`distribute()` 生成可序列化的局部规格和阶段模板。完整的 `Compiler.compile()` 还需按负载、放置和设备展开每个 rank 的实例及通信端点。调度器只增加流内顺序和额外等待。[初筛](../costmodel/search.py) · [编译](../costmodel/compiler/api.py) · [调度](../native/planning/schedule.hpp)

## 仿真与评估

D 按计划建立独立运行状态。图中的 Phase 指 C++ 逐卡阶段实例，Python 的同名类型用于 Op 声明。多个实例可引用同一份物理成本。每次通信有自己的参与方和就绪状态。

```mermaid
classDiagram
    direction TB
    class Simulator {
        <<interface>>
        +run_batch(plans)
    }
    class RankState {
        stream_cursors
        missing_predecessors
        remaining_work
        remaining_uses
        live_bytes
        peak_bytes
    }
    class RunState {
        now_ns
        ready_endpoints
        active_phases
    }
    class SimulationResult {
        status
        step_ns
        peak_bytes
        diagnostic
        +event(index)
    }
    class Evaluator {
        <<interface>>
        +rank(workload, results) Ranking
    }
    class Ranking {
        feasible
        best_by_candidate
        rejected
    }
    Simulator ..> RunState : 每计划独立
    RunState *-- RankState : 每卡独立
    RunState o-- ExecutablePlan
    Simulator ..> SimulationResult : 按输入顺序返回
    SimulationResult o-- ExecutablePlan
    ExecutablePlan o-- DistributedIR
    DistributedIR *-- Phase
    DistributedIR *-- Exchange
    DistributedIR *-- Allocation
    Phase --> WorkProfile : 计价引用
    Exchange --> Phase : 通信端点
    SimulationResult *-- TimelineEvent
    SimulationResult <.. Evaluator
    Evaluator ..> Ranking : 按完整步时排序
```

每份结果持有对应计划，计划持有逐卡图。Python 按下标读取原生事件，事件引用延长所属结果的生命周期。时间和资源量跨语言使用精确分数。[原生数据](../native/planning/distributed.hpp) · [仿真](../native/simulation/simulator.hpp) · [Python 绑定](../native/bindings/module.cpp)

## 完整预测

一次请求只构建一份求导目标固定的 Model IR。编译次数由并行候选数决定，仿真次数由生成的计划数决定。

```mermaid
sequenceDiagram
    participant P as CostModel
    participant A as costmodel.ir
    participant B as Searcher
    participant C as Compiler
    participant S as Scheduler
    participant T as ScheduleStrategy
    participant D as Simulator
    participant E as Evaluator
    Note over P: 监督进程启动单调计时和硬超时
    P->>P: 读配置，提取或读取 Flow，校准硬件
    P->>A: trace(source, inputs, goals=goals)
    A-->>P: 只读 ModelIR
    P->>B: screen(model, workload, hardware, constraints)
    B-->>P: 按预估性能排序的候选
    loop 每个并行候选
        P->>C: compile(model, workload, hardware, candidate, options)
        C-->>P: 一份 DistributedIR
        P->>S: plans(graph, hardware)
        S->>S: strategies(graph, hardware)
        loop 每种策略
            S->>T: schedule(graph)
            T-->>S: ExecutablePlan
        end
        S-->>P: 同一逐卡图上的多份计划
        P->>D: run_batch(plans)
        D-->>P: 各计划的状态、步时、逐卡峰值和时间线
    end
    P->>E: rank(workload, results)
    E-->>P: 可行排名、每个候选的最优调度和淘汰原因
    Note over P: 输出完整结果，记录总耗时、分阶段耗时和缓存命中
```

同一负载的可行方案按完整步时从短到长排列。理论吞吐上限为每步有效 token 数除以步时（秒）。显存超限只淘汰对应计划。[预测接口](../costmodel/api.py) · [评估接口](../costmodel/evaluation.py)

## 双流执行示例

沿用架构方案中 TP2 与序列并行同时开启的 Linear 反向片段。图 D 的示例假定 Wgrad 写入 32 MiB。Flow IR 2 的参数梯度使用 FP32，同样的 4096 × 4096 个元素实际写入 64 MiB。下图采用图 D 的假设展示事件顺序，静态验收按 64 MiB 校验。

```mermaid
sequenceDiagram
    participant R0 as Rank 0
    participant D as Simulator
    participant X as ReduceScatter
    participant R1 as Rank 1
    R0->>D: t = 2，Dgrad 完成
    D->>R0: 资源允许，启动 Wgrad
    R0->>X: 本地 dX 就绪
    Note over X,R1: 等待另一端，暂不占用链路
    R1->>D: t = 3，Dgrad 完成
    R1->>X: 本地 dX 就绪
    X->>D: 参与方到齐
    D->>D: 检查各卡显存与 SM 配额
    D->>R1: 启动 Wgrad
    D->>X: 启动通信
    Note over R0,R1: 每卡的 Wgrad 和通信平分 HBM 带宽
    D->>D: 按剩余工作量和速率推进到 t = 5
    D-->>X: 通信完成，释放链路
    D-->>R0: dH0 可用，Wgrad 完成，释放 X 与 dY0
    D-->>R1: dH1 可用，Wgrad 恢复全部 HBM 带宽
    R1->>D: t = 6，Wgrad 完成，释放 X 与 dY1
```

这个片段中，单流和双流都需要 6 刻，峰值分别为 144 MiB 和 176 MiB。若单卡容量介于两者之间，同一候选仍有可行的单流计划。
