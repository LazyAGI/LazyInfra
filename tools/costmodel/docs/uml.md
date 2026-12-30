# 训练 CostModel 的类图与时序图

[项目入口](../README.md) · [逻辑建图](#逻辑建图) · [初筛与计划](#初筛与计划) · [仿真与评估](#仿真与评估) · [完整预测](#完整预测)

实心菱形表示持有数据，空心菱形表示共享引用，虚线表示调用或构建。图中的 `interface` 对应 Python Protocol 或 C++ 纯虚接口，`abstract` 表示抽象基类。完整预测时序图描述各模块的接口约定。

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
    Op ..> Spec : 规格
    Op ..> Phase : 读写声明
```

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
