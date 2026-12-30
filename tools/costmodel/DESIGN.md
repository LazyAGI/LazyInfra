# 训练 Cost Model 设计概览

[简介](README.md) · [使用说明](USAGE.md) · [F5 源码导读](#从-f5-输入到预测报告) · [分层索引](#按软件层查找源码) · [跨语言数据结构](#跨语言数据结构) · [算子索引](#按功能查找算子)

假设某次通信从 4 ms 缩短为 2 ms，同时还有一段 3 ms 的计算。若两者一起启动，下一阶段又必须等两者完成，等待时间只会从 4 ms 降到 3 ms。要估算整步收益，先要知道哪些工作可以重叠、下一阶段在等谁。

## 总体架构

R4.3 将这个问题分成三步。模型接入者确定训练图的语义，编译器和规划器确定每张卡能做什么、按什么顺序提交，仿真器根据资源争用算出实际起止时间。

1. [离线接入模型](#离线接入模型)将结构、参数和共享关系写入 `model.yaml`。加载时由公共算子展开前向、损失和反向，生成可复用的 `ModelBundle.v2`。
2. [绑定与编译](#执行计划编译器)将一次任务转换为 `BasePlan`。[调度规划](#调度规划)选择流、提交顺序与可选等待，绑定后得到 `ExecutablePlan`。
3. [仿真与评估](#离散事件仿真器与性能评估器)核算步时、容量和等待原因。[配置搜索器](#配置搜索器)根据整份计划的仿真结果选择候选，保留调度锁和覆盖范围。

```mermaid
flowchart TB
    Capture["① Transformers · MS-Swift · TorchTitan"] --> FX["Python · PyTorch FX 捕获与映射"]
    FX --> IR["Git · ModelIR.v1 · model.yaml"]
    IR --> Key{"Python · 按结构签名查缓存"}
    Key -->|未命中| Expand["Python · 展开公共块与前反向"]
    Expand --> Load["Python · ModelBundle.v2 与 TrainingGraph"]
    Expand -->|publish| Cache["本地 · manifest.json + graph.jsonl"]
    Key -->|磁盘命中| Cache
    Cache -->|_read 与校验| Load
    Key -->|进程内命中| Load
    Library["外部模型包"] --> Load
    Load --> Compile["② Python · 绑定负载与编译"]
    Inputs["训练配置、硬件、实现目录"] --> Compile
    Compile --> Base["Python BasePlan 持有 C++ BaseRows"]
    Base --> Initial["Python · 确定性首解"]
    Initial --> Bind["Python · 绑定并校验完整调度"]
    Base -->|校验计划指纹| Bind
    Lock["已有完整锁 Schedule.v2"] --> Bind
    Bind --> Bound["Python ExecutablePlan 持有 C++ BoundRows"]
    Bound --> Run["③ C++ · 离散事件仿真"]
    Run --> Record["C++ Result → Python RunRecord"]
    Record --> Evaluate["Python · 按窗口评估步时、容量和覆盖范围"]
    Evaluate --> Result["Python · 按步时、峰值和锁指纹择优"]
    Evaluate -->|阻塞与峰值反馈| CP["Python 调用 OR-Tools 提案"]
    CP --> Bind
```

日常预测按结构签名加载模型，首次使用时展开 YAML 并写入本地缓存。已有完整锁时，基础计划与锁直接进入绑定校验，跳过首解和 CP-SAT。三种调用方式及其输出见[固定配置、搜索与独立比较](#固定配置搜索与独立比较)。

![训练负载和资源限制经模型分析、硬件建模、配置搜索与仿真后形成评估反馈。](figures/system.png)

*图 1　模型接入后的日常数据流。模型分析器读取图和负载，硬件模型提供拓扑与单项服务，评估结果反馈给搜索器。*

## 从 F5 输入到预测报告

在 `tools/costmodel` 下运行 `COSTMODEL_MODEL_PATH="$PWD/tests/fixtures/models" python3 -B -m costmodel predict --input tests/fixtures/inputs/f5.json --allow-static`。[命令行入口](costmodel/__main__.py) 的 `main` 读取 [F5 请求](tests/fixtures/inputs/f5.json)，交给 [`predict(raw, …)`](costmodel/prediction.py)。请求中已有 `task`，因此直接使用其中的模型名、损失和负载。F5 已完成离线接入，日常运行从读取模型包开始。

| 阶段 | 调用路径 | 可核对的结果 |
| --- | --- | --- |
| ① 复用接入结果 | [`ModelAnalyzer.load`](costmodel/model/model.py) 按 `F5` 和 `sum` 选择[单层投影](tests/fixtures/models/F5/v1/model.yaml)，编译或读取本地缓存。 | `ModelBundle.v2` 保存符号图。加载时无需导入 PyTorch。 |
| ② 编译 | `CostModel.predict` 调用 [`prepare`](costmodel/task/prepare.py) 绑定 2 个 token，再经 `optimize` 进入 [`SearchSession._outer`](costmodel/search/search.py)。[`PlanCompiler.lower`](costmodel/planning/compiler.py) 编译计算、通信和存储依赖。 | `PreparedTask` 固定本次输入。`BasePlan` 可供多份调度共用。 |
| ② 调度 | `SearchSession._plan` 先取 [`SchedulePlanner.initial`](costmodel/planning/schedule.py) 的首解，后续依据仿真反馈调用 [`propose`](costmodel/planning/cp_sat.py)。`_job` 将每份锁交给 [`StreamBinder.bind`](costmodel/planning/executable.py)。 | `ExecutablePlan` 同时保留基础计划 `base` 和完整锁 `schedule`。 |
| ③ 仿真与评估 | [`CandidateRunner.evaluate`](costmodel/evaluation/replay.py) 把同一计划的序列交给 [`Simulator.run_many`](costmodel/simulation/simulator.py)，再由 [`Evaluator.evaluate`](costmodel/evaluation/evaluation.py) 汇总记录。 | 默认共评估 8 份调度。所选计划的 `Evaluation` 给出步时 7 ns、设备 0 显存峰值 352 B。 |

**报告与回放。** `CostModel.predict` 用 `SearchResult.best_key` 取出计划和评价，组成 `Prediction`。[`summary`](costmodel/report.py) 将所选评价按计划指纹写入 `evaluations`，`main` 将搜索覆盖统计写入 `planning`。用 `--schedule` 指定完整锁后，`_plan` 直接返回该锁，仍要绑定并仿真。此时 `planning.evaluated` 为 1，`planning.solves` 为 0，`evaluations` 应与原报告一致。[导出与复现](USAGE.md#导出与复现) · [快照与回放回归](tests/test_offline.py#L404)

**权重容量边界。** [单卡行块回归](tests/test_stage_engine.py#L1036) 在接入环境中用 PyTorch 构造两层投影。[`Packed.initial`](costmodel/planning/ir.py) 和展开后的 [`StoragePlan.initial`](costmodel/planning/storage_plan.py) 都将两份权重列为初始存储。[原生执行器](native/simulation/execution.cpp)在首次提交前一起申请 1,024 B 和 8,192 B。第二层的参数视图只有 64 B，但整块底层存储都要驻留。

首层输入和输出同时占用 32,768 B 和 2,048 B，加上两份权重，峰值为 44,032 B。预留量为零时，物理容量从 44,031 B 增至 44,032 B，预测结果由 `OOM` 变为 `ESTIMATED`。该用例还对照展开计划的回放结果，检查步时、峰值和权重分配时刻。

## 离线接入模型

### 结构与性能语义

| 需要改变的内容 | 维护位置 | 如何核对 |
| --- | --- | --- |
| 层数、循环例外、权重共享、输入与输出 | 每个版本一份 [model.yaml](models/DeepSeek-V4.1-Flash/v1/model.yaml) | 用 `load` 检查签名、模块路径、参数和别名 |
| 已有算子的组合或框架类名 | [公共块 YAML](models/operators/) 的 `match`、`requires`、`config`、`extends` 和 `replace` | 查看 `capture_ir` 的 `source_map` 和 `counts`，核对折叠后的每层 |
| 新的计算、保存值或梯度规则 | Python [公共算子](costmodel/model/operators/)及[注册表](costmodel/model/operators/__init__.py)，按需补[组合层](costmodel/model/layers/)与布局、内核和服务 | 以真实端口核算 FLOP、访存、常驻量、重算、切分和通信 |
| 已捕获的细粒度操作 | [联合图接入](costmodel/model/torch_capture.py)或受支持的 [ATen 片段](costmodel/model/capture/trace.py) | 核对操作数、别名、版本和梯度来源。未识别的模块按捕获诊断补映射后重试 |

三个适配器用本地配置构造 `nn.Module`。FX 沿残差流识别公共模块、共享位置表与重复层，编译后核对参数形状、可训练性和共享投影。每个模型版本用一份 `model.yaml` 保存配置、网络、参数引用和例外。加载器按 `defaults`、`matrix` 与 `variants` 枚举带类型的签名，选中后才应用 `bind` 并构图。Flash 的 24 个配置组合和 `synthetic-v1` 共用一份网络。[捕获](costmodel/model/capture/) · [结构与签名](costmodel/model/ir.py) · [Flash 结构](models/DeepSeek-V4.1-Flash/v1/model.yaml)

`matrix` 的每一轴提供一组选项，轴间取笛卡尔积，`variants` 另列独立组合。各组合的签名必须唯一。声明中的 `max_seq_len` 与 `symbols.length` 取交集。普通图绑定时再按实际序列长度核对 Attention 的长度和用户给定的符号值。条件、布局规则和搜索选项按类型匹配，`true` 与 `1` 可选中不同的分支。[结构签名](costmodel/model/ir.py) · [条件展开](costmodel/model/compiler.py) · [规则匹配](costmodel/task/catalog.py)

编译器将 `repeat`、`residual` 和公共块展开为有序调用。`infer` 声明端口、形状、类型与别名，`work` 计算工作量，`vjp` 关联保存值与梯度贡献。反向按消费者顺序归并共享参数梯度。专家路由在负载绑定时确定接收槽和逆映射，切分和调度继续使用 `TrainingGraph`。新模型核对工作量、读写与生命周期、梯度、切分和通信。旧模型迁移另核对原图、签名和指纹。两个联合图样例保留带摘要的 ATen 片段。[编译器](costmodel/model/compiler.py) · [算子展开](costmodel/model/operators/expand.py) · [片段加载](costmodel/model/capture/trace.py)

缓存键包含模型内容、公共块、选中签名、编译实现和注册表。算子指纹覆盖 `work` 和实现类的继承链，修改基类的形状推导或反向规则也会使缓存失效。进程内按目录和键保留最近 8 项。磁盘缓存与外部模型包共用 `_read_variant`，核对图摘要、变体、存储关系和算子清单。[缓存](costmodel/model/cache.py) · [模型包校验](costmodel/model/model.py)

磁盘未命中或校验失败时，加载器在取得文件锁后复查，编译并验证一次，再从同一文件系统的临时目录发布。锁或目录不可用时可直接返回内存中的编译结果。编译失败会将原始错误交给调用方。

### PyTorch 联合图

需要保留 ATen 细节时，将模型工厂、损失和输入声明交给 `CostModel.extract`。捕获环境使用 PyTorch 2.10.0，在 CPU 上借助 FakeTensor 和 AOTAutograd 取得联合图。捕获器按实际端口核对算子、视图、共享存储、符号范围以及每个参数的梯度贡献。模型需输出单个标量损失，形状约束应可证明，算子应有对应实现。依赖张量数值的控制流、修改参数或用户输入等会阻止捕获。[捕获实现](costmodel/model/torch_capture.py) · [接入说明](USAGE.md#接入和复用模型包)

外部联合图包通过 `publish` 发布到指定目录。`manifest.json` 保存结构签名、版本、算子清单和内容摘要，`graph.jsonl` 保存训练图。`COSTMODEL_MODEL_PATH` 可指定外部库。加载器和本地缓存共用 `ModelBundle.v2` 的读写逻辑。[发布与装载](costmodel/model/model.py)

| 变更或诊断 | 处理方式 |
| --- | --- |
| 样本、微批、设备或并行策略变化 | 结构签名匹配且符号值在守卫范围内时复用模型包。重新准备任务，按新输入生成计划。 |
| 源模型结构、损失、算子定义或输入范围变化 | 先核对现有变体的覆盖范围。超出范围时重新接入并发布相应版本。 |
| `missing_bundle` 或 `ambiguous_version` | 按名称、版本、结构和输入声明定位唯一变体。 |
| `digest_mismatch`、`version` 或 `shape_guard` | 核对图文件、清单、注册表版本与实际绑定值。修复后再编译。 |

`CostModel.prepare` 将模型、负载、硬件、比较条件和实现目录固化为 `PreparedTask`。`ModelAnalyzer.bind` 绑定具体形状、梯度和更新。使用计数负载时，`packed_task` 整理样本与并行参数，`PreparedTask.layouts` 组合设备网格、放置和局部切分规则。静态覆盖的包在单配置预测时需要显式设置 `allow_static=True`。[任务准备](costmodel/task/prepare.py) · [负载](costmodel/model/workload.py) · [放置与工作声明](costmodel/model/placement.py)

## 按软件层查找源码

下表中 `costmodel/` 下的模块由 Python 实现，`native/` 下的模块由 C++20 实现。两边都有 `planning` 和 `simulation`。在 `planning` 中，Python 选择切分与顺序，C++ 持有执行列。在 `simulation` 中，Python 准备服务与查询记录，C++ 推进事件。

| 软件层 | 主要职责 | 代码入口 |
| --- | --- | --- |
| [common](costmodel/common/) | 共享记录、标识符、快照编解码、单位换算与字节计数 | [contracts.py](costmodel/common/contracts.py) · [units.py](costmodel/common/units.py) · [encoding.py](costmodel/common/encoding.py) |
| [task](costmodel/task/) | 固定比较条件，把负载、模型图、设备和实现目录组合成任务快照 | [prepare.py](costmodel/task/prepare.py) |
| [model/capture](costmodel/model/capture/) | 调用框架适配器，识别模块并折叠重复层 | [CLI](costmodel/model/capture/__main__.py) · [capture_ir](costmodel/model/capture/__init__.py) |
| [model](costmodel/model/) | 选签名、加载或编译 Model IR，绑定符号与更新 | [model.py](costmodel/model/model.py) · [ir.py](costmodel/model/ir.py) · [cache.py](costmodel/model/cache.py) · [compiler.py](costmodel/model/compiler.py) |
| [model/layers](costmodel/model/layers/) | 展开层级符号、共享来源和组合区域 | [层规则](costmodel/model/layers/__init__.py) · [构图](costmodel/model/builder.py) · [逻辑图](costmodel/model/graph.py) |
| [model/operators](costmodel/model/operators/) | 按功能组织算子与组合逻辑，复用形状和工作量规则 | [默认注册表](costmodel/model/operators/__init__.py) · [注册接口](costmodel/model/operators/registry.py) · [公共规则](costmodel/model/operators/common.py) |
| [hardware](costmodel/hardware/) | 描述设备与拓扑，查询单事件时长和资源需求 | [hardware.py](costmodel/hardware/hardware.py) · [performance.py](costmodel/hardware/performance.py) |
| [planning](costmodel/planning/) | 推导逐卡操作与依赖，绑定执行流和同步信号 | [compiler.py](costmodel/planning/compiler.py) · [executable.py](costmodel/planning/executable.py) |
| [simulation](costmodel/simulation/) | 校验执行输入，绑定服务与运行选项，提供只读结果视图 | [simulator.py](costmodel/simulation/simulator.py) |
| [native](native/)（C++） | 持有计划列，推进全局时钟，处理共享资源、内存分配与结果分页 | [simulation.cpp](native/bindings/simulation.cpp) · [execution.cpp](native/simulation/execution.cpp) |
| [evaluation](costmodel/evaluation/) | 回放候选，计算稳态指标与容量，生成时间线 | [replay.py](costmodel/evaluation/replay.py) · [evaluation.py](costmodel/evaluation/evaluation.py) |
| [search](costmodel/search/) | 按预算探索配置和调度，计算下界，记录覆盖范围与排名 | [search.py](costmodel/search/search.py) · [bounds.py](costmodel/search/bounds.py) |
| [validation](costmodel/validation/) | 核对服务覆盖、盲测和版本适用范围 | [evidence.py](costmodel/validation/evidence.py) |

### 原生扩展的目录

| 目录 | 主要职责 |
| --- | --- |
| [common](native/common/) | 定义连续列、精确数值、依赖索引、编码和进程内存预算。 |
| [planning](native/planning/) | 接收分批输入，封存基础列和绑定列，维护指令标识与调度索引。 |
| [simulation](native/simulation/) | 推进事件时钟，处理依赖、资源仲裁、内存分配与共享速率。 |
| [records](native/records/) | 将状态变化写成事件，累计统计、建立索引并管理结果页。 |
| [bindings](native/bindings/) | 通过 pybind11 接收计划与服务，提交仿真并向 Python 提供查询、评价和报告接口。 |

### 跨语言数据结构

[扩展入口](native/bindings/module.cpp)注册 `_lazyinfra_costmodel`。沿 [F5](#从-f5-输入到预测报告) 调用链，先分清 Python 记录与它引用的 C++ 对象。`ModelBundle`、`TrainingGraph`、`PreparedTask`、`BasePlan`、`Schedule`、`ExecutablePlan`、`RunRecord` 和 `Evaluation` 都由 Python 定义，继承 [FrozenRecord](costmodel/common/contracts.py)。例如 `TrainingGraph.fingerprint` 可以调用 C++ 的 [training_digest](native/bindings/proofs.cpp)，图本身仍由 [Python](costmodel/model/graph.py) 定义。

| C++ 定义 → Python 导出名 | Python 入口 | 能读什么，如何修改 |
| --- | --- | --- |
| [Column](native/bindings/column.hpp) | [column](costmodel/planning/columns.py) | 只读、连续、对齐且字节序与本机一致时，可借用 `bytes`、`Column`、`SealedColumn` 或 `ResultBuffer` 的存储。其他合法输入按需复制。输出只读，可查 `borrowed` 和 `copied_bytes`。[借用条件](native/bindings/module.cpp) |
| [PlanDraft](native/bindings/plan_io.hpp) 和 [Annotations](native/planning/annotations.hpp) | [seal_graph、annotations](costmodel/planning/extension.py) | 草稿按批 `extend` 指令与服务，`seal` 后得到只供传递的注解句柄。 |
| [Draft](native/planning/draft.hpp) → `RowDraft` | [RowBatch](costmodel/planning/columns.py) | 行块按批 `extend` 数值行与前驱，`seal` 产生 `BaseRows`。两类草稿封存后都关闭。 |
| [BaseRows、BoundRows](native/planning/sealed.hpp) | [plan.base.columns.handle](costmodel/planning/ir.py) 和 [plan.native](costmodel/planning/executable.py) | 基础列保存发射、依赖和服务索引。`bind_view` 创建持有基础列的新绑定，附加流、队列和同步。两者均支持 `layout()` 和 `column(name)`。`BoundRows.submit(i)` 和 `priority(i)` 均为查询。 |
| [ReadOnly](native/bindings/column.hpp) → `SealedColumn` | [view](costmodel/planning/columns.py) | `memoryview` 只读并保留所属表。改流序要用新调度重新绑定。[列绑定](native/bindings/columns.cpp) |
| [Promise](native/common/host_budget.hpp) → `_Promise` | [holding](costmodel/planning/columns.py) | `admit(retain=True)` 创建预留。一次只允许一个线程进入，使用期间仅该线程可用 `shrink` 缩减额度。外部调用 `close` 时若仍在使用，预留在该线程退出后释放。 |
| [Result](native/records/result.hpp) 和 [Buffer](native/records/result_blocks.hpp) → `ResultBuffer` | [run_record、Changes](costmodel/simulation/native_records.py) | 原生记录按索引读事件，`block` 和 `column` 返回只读缓冲区。`evict()` 释放当前缓存窗口的引用，已借出的页由视图保活。 |
| [Archive](native/bindings/result_bindings.cpp) → `ResultArchive` | [搜索历史](costmodel/search/history.py) | `archive_result` 或 `import_archive` 创建归档。`open` 产生新读取句柄，共享封存的数据。 |
| [Lower](native/bindings/assessment.cpp) → `EventLower` | [Python 同名映射](costmodel/evaluation/facts.py) | `assessment_work` 返回事件下界。Python 封装 `key`、`lookup` 和 `page`，按键查值或分页读。 |

[Python 批量入口](costmodel/simulation/native_run.py)将计划、服务、停止条件与指标字典交给 [simulate](native/bindings/simulation.cpp)。C++ 将运行统计写回 Python 字典，把执行轨迹封存为 `Result`。时钟、资源仲裁器和内存池在 C++ 内部维护。失败时 Python 也能直接构造 `RunRecord`，读取记录时优先使用 `inspect`、`select` 和 `changes`。[检查计划列和回放](USAGE.md#检查计划列和回放)

## 按功能查找算子

下表列出 `default_registry()` 注册的常用模型算子。绑定时按名称和版本查找定义。各功能模块共用工作量规则，例如线性投影、分组矩阵乘和优化器中的矩阵乘都调用 `gemm`。[公共规则](costmodel/model/operators/common.py) · [注册入口](costmodel/model/operators/__init__.py)

| 功能 | 注册名 | 实现 |
| --- | --- | --- |
| 词表与特征查表 | `Embedding` | [embedding.py](costmodel/model/operators/embedding.py) |
| 线性投影与分组矩阵乘 | `Linear`、`GroupedMatmul` | [linear.py](costmodel/model/operators/linear.py) |
| 注意力与候选索引 | `SparseAttention`、`Index` | [attention.py](costmodel/model/operators/attention.py) |
| 专家路由、分发与合并 | `Router`、`Dispatch`、`Combine` | [moe.py](costmodel/model/operators/moe.py) |
| 激活 | `SwiGLU` | [activation.py](costmodel/model/operators/activation.py) |
| 归一化 | `RMSNorm` | [normalization.py](costmodel/model/operators/normalization.py) |
| 残差相加与多路混合 | `Add`、`Mix` | [residual.py](costmodel/model/operators/residual.py) |
| 张量归约、视图、复制与分段聚合 | `Reduce`、`View`、`Copy`、`Segment` 和受支持的 `aten.*` | [tensor.py](costmodel/model/operators/tensor.py) |
| 损失与梯度 | `Loss` | [loss.py](costmodel/model/operators/loss.py) |

### 从模型功能追到算子

从 [Flash 结构](models/DeepSeek-V4.1-Flash/v1/model.yaml) 的模块路径和端口出发，可以按下列线索核对工作量。

- Engram 查表与聚合涉及 `Embedding`、`Segment` 或 `View`，随后通过线性投影接入残差。[查表与聚合](costmodel/model/operators/embedding.py)
- 稀疏注意力按可见配对数计算工作量。`SparseAttention` 将旋转维度计入前反向工作。上下文并行（CP）的通信由规划层生成。[注意力规则](costmodel/model/operators/attention.py) · [通信模式](costmodel/planning/patterns.py)
- 多路残差可先追踪 `View` 和 `Linear` 生成的系数，再看 `Mix` 如何统计混合与迭代归一化的工作量。[残差规则](costmodel/model/operators/residual.py)
- 视觉编码复用投影与注意力。图像块合并和特征回填可查 `Segment` 的分段规则。[张量处理](costmodel/model/operators/tensor.py)
- 更新阶段按参数和梯度归属检查优化器。`UpdateBuilder` 负责构建更新图，包括溢出处理、逐元素或矩阵更新与新版本发布。[优化器实现](costmodel/model/operators/optimizer.py)

若要单独估算分词、图像解码或当前未覆盖的融合操作，需要补充匹配的计算规则和服务数据。

### 两个模型怎样复用一个算子

模型包保存每次调用的 `OpNode`、模块路径、参数归属、输入和输出。两个模型可以从 `OpRegistry` 解析到同一个 `LinearOp`，各自保留调用和张量标识。前向、输入梯度（DX）、权重梯度（DW）是否独立以接入时封存的图为准。共享权重的多次调用各有贡献，更新按参数归并。[算子复用测试](tests/test_operator_reuse.py)

| 调用位置 | 输入与权重 | 输出与前向计算量 |
| --- | --- | --- |
| 单卡样例的 `F5` | 输入为 `2 × 3`，权重 `W` 为 `5 × 3`，调用时转置权重 | 输出为 `2 × 5`，共 `2 × 2 × 3 × 5 = 60` FLOP |
| DeepSeek V4.1 Flash 注意力的第一段 Q 投影 | 输入为 `m × 5120`，该层的 `q1` 权重为 `5120 × 1280` | 输出为 `m × 1280`，共 `2 × m × 5120 × 1280` FLOP |

这里的 `m` 是输入行数。Flash 还包含稀疏注意力、专家路由与分组矩阵乘。展开训练图需要提供逐层操作、梯度、共享关系与匹配的负载，估算步时还需要对应的实现规则与服务数据。

## 执行计划编译器

![逻辑图经并行切分、资源映射与计算图变换，生成局部操作与通信，最后绑定执行顺序。](figures/compiler.png)

*图 2　并行布局决定分片，物理拓扑决定可用路径。图中调度之前的工作生成基础计划，绑定之后才有可执行计划。*

`PlanCompiler.preview` 和 `lower` 共用一次决策流程。布局、计算实现、保存策略和通信算法有多个可选项时，预览返回待选项及其适用条件。实现若要求不同的布局或读集合，编译器从受影响的阶段重算。与锁定项冲突或重复进入同一状态时返回冲突原因。[编译入口](costmodel/planning/compiler.py)

绑定模型时记录值的行轴来源和工作量中的行数表达式。布局按每个 rank 和微批的有效 token、有效监督位置分别求值，矩阵乘还要核对局部端口的行数和收缩维。权重、权重视图和梯度贡献沿参数轴布局。合并梯度前，逐个检查每份贡献与该参数分片的坐标。[局部分片](costmodel/planning/layout.py) · [工作量回归](tests/test_chunks.py)

对按头切分的 Attention，布局先按查询分片和全局 Q/KV 分组比例推导需要的 KV 头，再逐端口检查覆盖范围。复制的 K、V 可以覆盖更多头，局部计算量按本片实际使用的头数计算。切断头内维度、缺少必需的头，或归一化切分需要额外归约时，返回 `PENDING(row_layout)`。[切分实现](costmodel/planning/layout.py) · [头覆盖回归](tests/test_model_ir.py)

动态上下文并行按样本长度、各阶段资源和剩余名额选择槽位。若样本只能放进已满的槽位，规划器从该槽位的已有样本出发，按广度优先寻找可移入空位的路径，沿路径重排并更新各槽位的预计耗时。[分配算法](costmodel/planning/mesh.py) · [竞争样例](tests/test_parallel.py)

行求和沿联合图追踪到读者。可加的损失尾部、仅使用形状的种子和最终由参数聚合器收取的局部梯度可以保留部分和。乘法、广播回行和非线性读者需要完整值。前向和反向分别按实际生产者决定归约。每张卡先合并各波的局部值，再以相同流水段内的 D、C 分片为组执行 AllReduce。TP 副本各自成组，求和收缩了 TP 分片轴时才把该轴加入组。完整值可供多个消费者读取，重新计算后按新的物化身份重新建立依赖。[部分和分析](costmodel/model/model.py) · [物化与恢复](costmodel/planning/recovery.py)

行梯度混入复制项时，每个 TP 副本的首波、首个 D/C 分片计入复制项一次。其余分片将复制项绑定到加法的第二个输入并使用 `alpha=0`，服务键和执行量随之调整。纯复制参数梯度直接使用本卡首波的完整值。

`invocation_ports` 记录由可变状态的读口、中间版本、最终写值或随机输出决定的贡献。只取形状的种子会截断这条依赖。调用项在每个数据副本、每波各计一次。纯调用梯度在相同 CP 序号间做数据并行同步，每个 CP 成员都能取得完整梯度。调用项混入行梯度时由本槽首个 CP 成员加入。调用项与静态项合并时，各 CP 成员只在第一个槽加入静态项。对涉及调用值的非线性表达式，从使用者沿实际张量端口反推需要在本槽完成的行和，经过中间加法、视图和广播时继续追踪。状态写入的共享纯计算由独立副本处理。反向对广播轴求和时，行轴按前向所需的作用域合并，特征轴的线性和延续原有贡献归属。用 `adjoint_sources` 将共享张量的反向读口关联到真实前向使用者，依据联合图的求导序号、算子和共同输入核对。多个前向算子可能共用同一个求导序号。接入从损失反查可微路径，遇到梯度截断点即停止，仅保留实际使用该保存值的来源。即使某个伴随量在不同调用中数值相同，也按所属的前向作用域保留贡献。若无法证明分片覆盖、缩放或归属，保留 `PENDING(row_layout)`。[布局与归属](costmodel/planning/layout.py)

判定入口状态与行和的线性累加项时，按入口版本和缩并的实际源端口集合核对它是否也参与状态转移。参与转移的这类中间值可在更新支路按槽求和、在独立损失支路按整步求和，纯算子的共享和重算遵循同一规则。仅供损失的写前读、后写版本、随机样本，以及与其他调用值非线性结合的分支按调用处理。反查损失读者时止于实际写入的版本。`detach` 只供状态转移时不产生额外的损失伴随。若另一损失分支在读取该中间值后截断梯度，可以重放纯前向计算取得两种范围的值，反向只沿未截断的实际路径计算。若同一可微中间值仍有两个损失读者分别需要整步和逐槽求和，且联合图已合并其伴随，则给出 `PENDING(row_layout)`。

D03 的 `port_layouts` 声明拼接与广播端口的对齐方式。布局先核对全局拼接轴，再按输出坐标与每段输入覆盖的范围求交，转回各源的局部坐标。非拼接轴逐维用同一组坐标。广播只复用原始长度为一的维度。输入覆盖目标子区间时，恢复计划沿生产者步长读取；无法证明坐标覆盖时返回 `PENDING(row_layout)`。

D02 联合图为每个参数记录底层存储号、分配字节数和以元素为单位的偏移及步长。读取和更新只覆盖视图地址。相同参数在多个端口使用时共用一个更新。不同冻结参数可共享一次底层分配和预置，独立写者共享底层存储时须先确定更新归属。参数与注册缓冲区的混合别名在接入时拦截。

原生图上的整份副本保留原存储。TP 切分和 F 分片各自分配局部实体，显式改变存储编码时按新格式计算容量。行块计划中，旧权重保留到全部消费者和更新读完，冻结权重持续驻留。排空后发布更新产生的独立权重和优化器状态。

D03 的 `state_slots` 将每个缓冲区或随机流的源、写值及提交信号关联到持久存储。模拟器在首帧发射前计入普通图的全部初始常驻存储，包括未使用和冻结的参数与缓冲区。行块缓冲区和每个物理副本的初始权重也在进场时按底层分配一次性申请，整组申请成功后才注册释放信号。权重来源指令可以排在其他工作之后，排程只改变就绪时刻。冻结权重常驻，可训练权重由最后一个真实读者（含更新）释放。容量证明分别检查初始持有量、逐操作共存量和最终常驻量，求解窗口内按实际读者扣除已结束的版本。区域图首波常驻的参数、梯度、优化器和主机对象也从进场起计费。新版本和展开缓存仍按实际发射和读者确定生存期。只读别名共用同一底层存储。任一轴长度为零时，空视图保留原偏移与底层容量，地址区间收敛到存储边界以内的空区间，读写和存储事务均为零。可变状态首波复制初值快照，后续 `StateRead` 同时依赖前波写值和 `Commit`，直接复用前波结果。写回和快照的 HBM 读写量按实际视图计算。更新的发布点等待原始提交和反向读者，帧边界保留持久对象。重算恢复原始版本并抑制写入。每帧内的版本跨度由波数和每次调用消耗的状态版本数确定。同一次调用内，CP 或 TP 成员在相同逻辑位置读取同一次随机抽样。分片坐标不同的抽样保留独立标识。每个成员各自维护状态和提交。

前向缓冲区按每个副本的每次调用更新。影响写值的行和在当前波同一输入槽的上下文分片内完成，张量并行仅合并实际分割归约轴的成员。不同数据副本各自维护状态，跨波按提交顺序传递。优化器的参数梯度仍使用其声明的贡献者集合。随机流的重算键包括序列、周期和尝试号，重算与原调用共享一次抽取。[状态绑定](costmodel/model/model.py) · [存储与读写](costmodel/planning/storage_plan.py)

同一个行和驱动缓冲区和损失时，从读口反向追踪两条路径，在每个原地写的输出处停止跨范围传播。对于行和派生且不承接梯度的纯系数，`invocation_ports` 中的 `copy` 按读取者选择本槽的结果，包括反向对保存值的读取。同一系数同时存在整次更新与本槽读取时，纯计算在两个范围分别执行。只有本槽读取时复用已有的本槽结果。线性累加为入口状态更新提供系数时，用入口版本和被缩并的输入端口集合识别其作用域。相同入口版本和行来源的线性改写沿用这个范围，即便捕获器重复生成相同系数。独立的输入张量、另一状态的读口以及只供损失使用且没有进入转移的组合各自追踪。后续每次真实写和抽样形成新的调用值，沿派生值传播，直到下一次写入或显式的整步行和。纯系数的多次计算与共享使用相同的读口归属规则。额外执行计入实际工作量，逻辑贡献只计一次。每次写的输出来源由接入时的 FakeTensor 版本变化与 FX 调用标记共同确定，单次调用仅提交最终版本。不能证明写入归属时，接入报告 `mutation`。无法安全复制的共享节点报告 `PENDING(state_scope)`。

恢复计划为每次物化和直接分片读取记录元素偏移及步长。存储访问区间与服务键共用这份布局。转置沿用底层存储的轴顺序，广播可以多次读取同一元素。独立精度转换用原步长读取源视图，后续计算读取转换结果。运行时仅更新首维行数时保留已绑定步长。[恢复计划](costmodel/planning/recovery.py) · [服务回归](tests/test_stage_engine.py)

| 阶段 | 要回答的问题 | 实现 |
| --- | --- | --- |
| 布局与局部工作 | 每个 rank 持有哪些分片，哪些输入需要从别处取得？ | [layout.py](costmodel/planning/layout.py) |
| 计算实现与恢复 | 每个算子读哪些值和版本？反向所需的值是保留、重新计算还是从主机取回？ | [lowering.py](costmodel/planning/lowering.py) · [recovery.py](costmodel/planning/recovery.py) |
| 传输与精度 | 谁与谁交换哪些字节？分块、编码、比例因子与同步协议允许何时发布？ | [communication.py](costmodel/planning/communication.py) · [exchange.py](costmodel/planning/exchange.py) |
| 依赖与存储 | 谁产生和消费每个值？哪些缓冲区可以复用？哪条指令标志一次更新完成？ | [ir.py](costmodel/planning/ir.py) · [storage_plan.py](costmodel/planning/storage_plan.py) |

例如，两个通信块可在不同流上传送，但复用同一个接收缓冲区时，后一块必须等前一块的最后一个读者用完缓冲区。若量化块还需要比例因子，发布也要等相应数据齐备。把传输结束直接当成缓冲可复用的时刻，会低估峰值或错误地允许重叠。[分块与末读测试](tests/test_chunks.py) · [精度测试](tests/test_precision.py)

### 基础计划与列表示

算子图和行块图决定如何划分工作。两者最终都用 [`BaseRows` 和 `BoundRows`](native/planning/sealed.hpp) 表示可执行计划。前者按物理发射编号组织设备、共享服务模板和约束，用 CSR 偏移表定位变长的前驱和读取端口。可选扩展表保存指令字段、输出、版本和别名等信息。后者绑定队列、流、同步与调度顺序。更换调度时可共享只读基础列，每个候选单独持有绑定和运行状态。[列的构建与预算](costmodel/planning/columns.py) · [按需读取指令](costmodel/planning/projection.py)

普通路由图按层、微批波次和实际发送卡逐槽分派。即使每个副本都持有全部专家，每卡也只计算本波分给它的行。局部填充、求和和专家计算分别使用分片后的输出、输入和实际接收行数。窗口交换可以与专家通信共存。显式派发必须匹配位置、逆映射、字节矩阵和加权方式。混合本地与远端结果时，读者等待返回通信完成。[路由与事件回归](tests/test_chunks.py)

`DependencyBuilder.connect` 汇集局部计算、通信、存储和版本依赖，`PlanVerifier.checkBase` 校验基础计划。`BasePlan.columns` 用整数编号索引发射指令，记录 rank、操作种类、时长估计、前驱、允许的流、联合启动组和资源需求。规划器按这些列访问依赖。

重新加载的计划由 `PlanVerifier` 核对指令、存储对象、别名和释放信号。一个对象可以同时供同一指令的多个端口读取，校验按引用次数匹配读取与释放。C++ 构造 `BaseRows` 时检查指令索引排列，`BoundRows` 再检查绑定列与提交队列。绑定成功后，Python 通过只读视图访问这些列。[计划校验](costmodel/planning/ir.py) · [列封存](native/planning/sealed.hpp)

普通算子图通过 [`Columns.project`](costmodel/planning/ir.py) 给指令分配稠密序号，`seal_graph` 将读写端口、信号等信息封存到原生列。Flash 的分组放置由 `LayoutPlanner` 展开为本地调用、版本化依赖、传输和缓冲区声明，交给同一编译流程。已经融合的局部服务按声明顺序运行，工作区随使用者的完成信号释放。[布局与数据依赖](costmodel/planning/layout.py)

指定计数型输入的 `training.row_block` 时，编译器从算子分块规则和包里的端口关系生成模板。每条读取引用前向原件或恢复所得的具体版本。展开时按流水段、微批波次和行块寻找持有数据的 rank，跨卡读取生成独立 DMA，规约按通信树逐边生成传输和累加。每次发射都保留独立编号、资源、前驱、读者和存储。列表示 `Packed` 用偏移表保存变长的依赖和末读关系，保留验证模板端口和别名所需的存储计划。执行计划可用 `materialize()` 展开成逐条指令，沿用原队列和流分配，逐事件核对时间和峰值。[物理表示](costmodel/planning/ir.py) · [矩形投影示例](USAGE.md#按行切分矩形投影)

- 行块大小需整除各上下文分片，展开全部副本且微批大小为 1。按行独立的矩形投影无需额外分区表。专家排列由包的 `metadata.partitions` 和输入的 `route_blocks` 共同决定，要求无填充的 top-1 排列，各专家收到的行数与图内切片对应。
- `tile_axes` 从封存的调用参数读取拼接、切分、切片和索引操作的轴。行切片按单个 DP 副本的微批独立计算起止位置，要求单位步幅并与块边界对齐。行拼接按端口次序组合整块视图，重排行跨卡时计入 DMA。特征维切片沿用原存储、步幅和偏移。特征拼接按端口次序执行 `aten.cat.default`，重复端口分别读取，空端口读取零字节，输出写一次。重算使用同一读写规则。视图不能覆盖所需的整块时返回 `PENDING(row_layout)`，复制服务缺项或工作量不符时返回 `PENDING(missing_service)`。
- 专家分派先按来源顺序为每个专家收集实际行块，容量仅给出上限。前向、重算和两种梯度通过前向权重核对声明的专家、实际有序行块和目标卡。逆映射要求完整且无重叠的专家行序。独立的正逆索引对在每张持有卡上按波次和来源块分别建账，字节数等于块行数乘以两端索引元素字节数之和。仅当同一对端口声明相同排列和专家归属时才能复用。卡内完整块的静态排列只改变引用顺序。跨卡发送及回送依赖真实数据和该块索引，按传输载荷收费，最后一次读取结束后释放索引。
- 每个专家并行组按静态归属持有权重。冻结权重的底层存储在同一卡上去重。未分到行的训练副本仍需持有权重并更新。规约树跳过没有局部梯度的子树，首个非空梯度可直接作为接收端的值，后续贡献逐个累加。按求和损失的契约，根将总梯度分发给所有持有者。每个副本在旧权重读完后完成一次更新，并按优化器配置持有相应状态。
- 对捕获图，`row_inputs` 按真实消费端口核对用户输入的 token 轴。路由表按独立的排列契约解释。只读缓冲区的底层存储在各持有卡上常驻，视图读取只覆盖实际访问区间。需要将驻留视图的局部区间打包传输时，当前 DMA 实现返回 `PENDING(row_layout)`。已投影为独立行块的结果可按流水段或专家归属传输。含写入或随机流的模板需要额外的状态提交和重算协议，当前返回 `PENDING(row_state)`。
- 行块模板按固定长度和 CP 展开。`packed` 中每波每个 DP 副本需恰好覆盖一个完整序列。若指定逐波 CP 与输出行数，应与固定分片一致。总投影工作量按实际波数和 DP 副本数累计，有效 token 可按输入单独计数。[行块回归](tests/test_stage_engine.py)
- 当前行块回放覆盖一次排空更新、求和损失、全重算或保留、带或不带动量的 SGD。提供的局部服务需要和形状、计算量及读写量一致。缺少实现或服务时返回 `PENDING`，不能完成形状、版本或路由校验时返回具体诊断。
- 普通图也可在单项计算实现中指定 `row_block`，其分块、尾块和相邻行读取条件见[跨块依赖与分段通信](USAGE.md#跨块依赖与分段通信)。

### 复用边界

| 变化 | 需要重做的工作 | 可以复用的内容 |
| --- | --- | --- |
| 改变算子切分或行块大小 | 生成物理发射、端口和存储依赖，校验新计划 | 适用范围内的模型包 |
| 只改变队列、流或可选等待 | 校验调度并生成绑定列，重新仿真 | 基础列与共享模板 |
| 同一计划回放多条负载序列 | 为每条序列初始化运行状态，按帧绑定路由、溢出和信号 | 已验证的执行计划 |
| 改变记录的存储位置 | 选择内存页或映射文件 | 同一物理计划、调度和事件规则 |

同一基础计划可以试不同的流分配、顺序和等待。改动重算、放置或通信算法可能改变指令与依赖，需要重新编译。实现选择出现分支后，同一个编译器可按输入摘要复用局部切分、读集合、服务描述和通信结果。缓存的作用域限于当前实现目录、硬件和算子注册表。[编译缓存](costmodel/planning/compiler.py)

### Flash 的存储与集体通信

按值版本、算子端口和物理操作记录分配与释放。多输出算子的主输出、统计量和索引可以有不同的类型和末次读取位置。重算生成独立结果，梯度桶的各片从实际写入持续到编码或同步，优化器工作区按实际操作区间占用。流水发送可复用同宽的本地结果，编码包与接收后的解码结果按各自的生存期分配。跨段共享值沿真实生产者和读者连接。[端口与分片](costmodel/model/placement.py) · [物化与传输](costmodel/planning/layout.py) · [存储回归](tests/test_prediction.py)

合并 gate 和 up 投影时，两条操作数转换链共享一次主计算。编译器将临时分配的起止位置映射到合并后的发射序号，按同时存活的工作区求峰值。转换缓存只在整次编译成功后发布。通信编码逐项检查梯度桶，存储格式或通信规格冲突时返回 `PENDING(mixed_bucket_precision)`。[转换与峰值](costmodel/model/precision.py) · [联合投影](costmodel/model/placement.py) · [梯度桶](costmodel/planning/symbol_precision.py)

跨段共享的候选索引来自外部输入。需要发送时，在来源段暂存一份，保留至本地读取和发送结束。目的段没有本地读者时，在传输协议完成后释放接收缓冲。压缩 KV 和索引键参与 CP 聚合时，本地片或跨段接收包供聚合读取。聚合后的完整结果按实际精度和形状分配，保留至本段原始计算和重算中的末次读取。

查询分片为整个压缩 KV 库生成局部梯度贡献。若多个流水段读取同一来源，远端将各项贡献完整打包送回来源段。来源段在 `GradSum` 汇总本地和远端的全部贡献。CP 大于 1 时，每个来源库只执行一次 `ReduceScatter`，再把本地片交给逆变换。全量贡献和分散后的本地片分别占用显存。

显式展开副本时，集合原语按物理参与组和调用轮次联合启动。每卡仍需完成本地提交和输入等待，所有端点满足启动条件后共同传输。最后一个端点结束后，组内结果才能发布。代表卡模式用同构副本近似段内集合，跨段全局规约仍保留联合等待。[调度组](costmodel/planning/schedule.py) · [事件推进](costmodel/simulation/simulator.py)

## 调度规划

`SchedulePlanner` 为基础计划建立调度域。必要依赖始终生效。可选等待 `gates` 只能从声明或资源规则允许的边中选择，例如让取回推迟到接近首次使用的位置，减少缓冲占用。

调度器将相互连接的同流约束合并为一组，检查是否有满足整组要求的流。首解同时考虑每个 rank 的合法线程、流占用要求和锁定的优先级。[调度约束](costmodel/planning/schedule.py)

首解和 CP-SAT 提案共用顺序判定。规划器把联合启动组视为一个调度单元。若主机提交约束与设备依赖允许同一拓扑序，就按这个顺序安排提交和流内执行，避免给同一条流排出相反的先后关系。遇到 `wait_device`、组内提交逆序或合并后成环时，规划器分别安排提交与执行。例如一个跨流消费者可以先提交，在设备上等稍后提交的生产者。完整绑定和回放还需检查流序、提交槽位与信号等待。

每个 rank 有独立的提交槽位上限，多条主机队列共享这一上限。硬件表的本地线程号由 `MachineSpec.thread_ids` 转为全局队列号。同一 NUMA 节点的多个 rank 可共享线程，不同节点的同号线程具有独立的队列。合法线程集合先按输入逐项校验，再按 rank 取交集并排序，策略的输入次序不改变搜索恢复键。单队列的所有发射共用同一个合法线程，重绑时从完整队列还原实际归属并校验。多队列首解按选中次序投影，比较各合法线程的预计可用时刻，再按线程 ID 排序。每次累计该项的提交服务与跨流同步开销。共享线程的各 rank 使用同一可用时刻。实际提交时刻由仿真决定。

多队列窗口内，CP-SAT 对每次发射从合法线程中选择一条，提交服务在该线程内互斥，提交至设备准入的区间共同占用本 rank 的槽位。窗口外保留原线程、相对次序与流。若首案因抢占提交槽死锁，下一窗口尝试在受阻 rank 及窗口内单槽设备上用同一合法线程依序提交，多个锁定线程冲突时保持多线程选择。该尝试照常消耗求解与评价名额，后续窗口恢复全部合法线程。主机线程、每条提交队列的顺序与各设备流的顺序共同参与锁身份。

`locks.queues` 固定发射所属的主机线程。`locks.submit` 约束两条指令的提交先后。主机提交先后和跨流的设备完成先后分别校验。给定完整顺序或 `fixed_submit` 时，回放按锁定的队列逐条取指。仅给定流序的旧锁继承原配置的 `fixed_submit`。提交顺序可变时，允许跨流绕过受阻队首，每条流内部仍按顺序提交。模拟器会检查当前占槽指令及其前驱，确认联合启动组能同时取得槽位。显式提交边等待前驱提交，联合调用的游标在启动时推进，`wait_device` 等待设备发布指定信号。回放遇到死锁时会返回等待环和资源限制。[主机队列回归](tests/test_progress.py)

提前到达更新边界时，每个线程在前一更新的最后一次提交后就能进入下一更新。设备可以继续执行前一更新尚未完成的工作。其他线程的读者可能较晚注册，更新退休时才清理完成信号，并保留各流最后一条指令的完成信号供下一次提交使用。

1. **确定性首解**。规划器优先选剩余关键路径更长的就绪指令。路径等长时，依次优先选能释放更多字节、所需同步更少的指令，最后按结构标识打破平局。若累计分配需求超过单卡预算，首解还会跟踪常驻量和临时值的剩余读者。当前存活量加上本次新增量和预留的一次并发发射空间可能越界时，优先从该卡就绪指令中选择预计净占用较低的一项。每条指令优先选择预计可最早开始的合法流。联合启动组同时申请，再归还末读完成的对象。

   规划器按归属设备计算基础计划中静态对象从申请到末读的存活区间。若预计峰值超出预算，且主机提交与设备依赖可共用同一顺序，规划器尝试优先排入大对象的读者及其前置依赖，同大小先处理较早分配的对象。复用空间时优先选预计可等到前序读者结束的合法流。调整后的顺序须满足所有设备预算和流数、优先级、分组、提交及释放门等约束，否则沿用原提案。主机需逆序提交或等待设备信号时，保留独立的主机队列生成过程。绑定时的提前取回和额外保留读者可能延长存活区间，实际峰值和可行性由仿真判定。[首解与约束](costmodel/planning/schedule.py)
2. **局部提案**。规划器根据引起阻塞的资源持有者、峰值分配与排队时间选择至多 64 条指令。窗口外的顺序固定，跨边界依赖限制窗口内指令可插入的位置。CP-SAT 约束流、顺序和联合启动，用累积约束限制 SM、计算与传输槽位、缓冲用量。它先优化窗口的预计完成时间。若取得最优代理值且预算足够，再固定该值减少同步。[局部求解](costmodel/planning/cp_sat.py)
3. **完整绑定**。首解和每份提案都以 `Schedule.v2` 保存基础计划指纹、设备、策略、优先级、提交顺序 `order`、流分配 `lanes` 与可选等待。`StreamBinder.bind` 校验覆盖、合法流、提交和设备顺序、同步及联合约束，拒绝环和非法等待，生成 `ExecutablePlan.v2`。[绑定与校验](costmodel/planning/executable.py)

   新提案按流选取设备、指令和部分锁共同允许的最小等级。校验完整锁时逐指令核对所选等级，投影提交队列和流顺序时保留该等级。等级参与候选指纹，列式计划物化和实际发射沿用同一选择。

一个两流反例说明了可选等待的影响。独立的计算耗时 6 ns，复制耗时 3 ns。若复制等待计算，整段耗时 9 ns。取消该等待后，两者并发，仿真得到 6 ns。反向添加未经声明的等待会在绑定时得到 `gate` 错误。该测试同时核对了同步数和实际完成时间。[可选等待测试](tests/test_progress.py)

## 离散事件仿真器与性能评估器

![同一时钟推进队列、资源仲裁和设备与主机内存池，记录时间戳、占用与等待原因。](figures/simulator.png)

*图 3　设备指令的事件推进过程。每条回放序列中的所有 rank 共用一条时间轴。完成信号解除等待，资源与内存决定下一条指令何时能启动。*

`Simulator.run` 将单条序列交给 `run_many`。Python 校验绑定、准备服务和停止条件，通过 pybind11 向 C++ 提交一批序列。每条序列有独立的队列、时钟、信号、内存池与动态绑定状态。执行器在释放 GIL 后按同一套规则处理主机提交、依赖解除、资源与容量准入、分阶段服务和信号发布。自定义停止条件可在边界取回 GIL。[回放入口](costmodel/evaluation/replay.py) · [批量接口](costmodel/simulation/native_run.py) · [执行循环](native/simulation/execution.cpp)

批次共用可执行计划的校验结果。Python 按输入顺序组织各序列，将单条负载的准备错误转成对应的失败记录，其余有效序列继续执行。输出和输入按位置一一对应。[批量入口](costmodel/simulation/native_run.py) · [原生执行](native/bindings/simulation.cpp)

记录粒度和存储位置由运行选项决定。`compact` 保留旧调用的记录约定。C++ 在推进时生成事件、更新统计并构建索引。完整记录采用二进制分页，可以驻留内存或通过只读映射按需读取。摘要保留规定的计数、指纹、耗时、峰值和等待信息。Python 通过 `RunRecord` 查询结果，读取明细时才将对应事件转成 Python 对象。显式遍历全部事件或导出完整快照会产生相应的解码成本。[记录写入](native/records/records.cpp) · [分页与映射寿命](native/records/result_blocks.cpp) · [只读视图](costmodel/simulation/native_records.py)

紧凑回放（`runtime.compact`）在事件推进中和结束时检查本次运行的 1,800 秒与进程 RSS 8 GiB 限额。任一超限会返回 `PENDING(simulation_budget)`。进程峰值在本次运行中首次越界或再创新高会触发内存限制。若启动时进程已留下超限的历史峰值，且峰值未再增长，则在每个检查点核对当前进程的绝对 RSS。读取失败时按原峰值判定。规模冷测另从读包到输出全程计峰。

事件内核先按上一时间段的速率结算工作，再处理同一时刻的完成、释放与启动。离散资源决定能否准入，连续资源的可用份额决定推进速度。暂停或取消时只结算到当前时刻。暂停后从剩余工作量继续，保存和恢复开销单独计时。[事件时钟](native/simulation/clock.hpp) · [资源仲裁](native/simulation/arbiter.cpp) · [精确速率](native/simulation/rates.cpp) · [暂停与取消](native/simulation/physics.cpp)

- 一张虚拟卡有 8 个可用 SM。其他资源充足时，分别需要 6 和 2 个 SM 的任务可以同时启动。后者改为 3 个 SM 后，其中一个任务必须等待。
- 两次相同权重的传输同时共享 10 B/ns 带宽，分别搬运 20 B 和 40 B。前 4 ns 各得 5 B/ns，第一项完成。第二项用满带宽再运行 2 ns，在第 6 ns 完成。[传输竞争测试](tests/test_traffic.py)

### 如何计时

一次更新以最后一个必需的完成信号为终点。排空模式计至必需工作全部完成。稳态模式默认要求连续 3 个周期的归一化边界状态一致，周期平均步时的极差不超过其中位数的 1%，随后再计时 3 个周期。失稳时重新寻找窗口，默认最多观察 30 个周期。[计时窗口](costmodel/evaluation/steady.py)

压力序列参与容量检查。速度指标仅使用计时序列，按序列权重分别累加分子、分母后相除。有效 token 和有效 FLOP 只计入未溢出的更新。

- `step_ns` = 窗口总时长（ns）÷ 尝试更新次数，计入发生溢出的尝试。
- `tgs` = 有效 token 总数 ÷ 窗口总秒数 ÷ 设备数。
- `mfu` = 有效 FLOP ÷（窗口总时长（ns）× 各设备参考精度峰值之和（FLOP/ns））。缺少参考峰值时该值为空。

计算与通信的重叠按单卡计时窗口内的活动区间统计。同一事件兼有计算和通信时计入融合时长。不同事件中的计算与通信同时活跃时计入重叠时长。通信区间并集扣除重叠后得到未被计算遮蔽的通信时间。若只有整段汇总，稳态窗口又只覆盖其中一段，评价器保留步时，省略缺少区间明细的重叠量。[区间统计](costmodel/evaluation/exposure.py) · [窗口选择](costmodel/evaluation/evaluation.py)

### 如何判定容量

容量和传输量用 B，带宽用 B/ns。设备可用预算等于物理容量减去预留量。仿真器记录分配器保留的空间，分别检查设备、主机和锁页内存等资源。原始峰值超预算可以排除候选。峰值在预算内时，评价器还要确认每条预期序列都恰有一份成功记录，并检查同版本的误差修正。任一设备峰值未知时，计数型报告的 `peak_memory_bytes` 为空。[容量判定](costmodel/evaluation/capacity.py) · [物理报告](costmodel/report.py)

原生内存池按设备、存储域和池名管理块与段。成组申请需要同时满足容量与池策略，释放时需核对分配代次和未完成的访问。快照中的 `delayed` 列出已失去所有者、仍在等待释放的块。只读快照保留原始池名与键类型，可按分配标识查询具体的块，再通过事件定位峰值时仍持有它的读者。[分配与释放](native/simulation/memory.cpp) · [Python 快照类型](costmodel/simulation/memory.py) · [报告字段](costmodel/report.py)

### 记录的读取与寿命

执行时，C++ 在写入事件的同时更新计数、等待和内存峰值。记录按 `D08.v1` 语义保留执行标识与信号标识。明细采用分块二进制布局，查询单条指令只需定位索引和相应数据块。Python 的 `RunRecord` 持有记录句柄，评价与报告可以直接使用原生统计。需要逐事件分析时再读取明细。[原生统计](native/records/records.cpp) · [结果查询](native/records/result.cpp) · [评价](costmodel/evaluation/evaluation.py)

文件模式下，读取者共享已封存的临时文件，各自持有只读映射窗口。映射前按系统页大小核算预算，首次访问期间跟踪已承诺的空间。切换窗口后，仍被借用的页由最后一个引用负责释放。存档时，单次评价可以导出规范快照，持续搜索则将评分与记录页分开保存。[映射与释放](native/records/result_blocks.cpp) · [结果存档](costmodel/evaluation/archive.py) · [搜索历史](costmodel/search/history.py)

正式扩展只编译 [native](native/) 的实现。源码测试通过[独立测试模块](tests/native.py)访问原生内存池、记录页等内部接口。测试进程在临时目录中构建探针，运行包只依赖正式扩展。[构建配置](setup.py) · [测试命令](USAGE.md#源码测试)

## 配置搜索器

![外层搜索器扩展部分配置，检查下界与可行性，并将完整配置交给规划和评估。](figures/search.png)

*图 4　外层配置搜索。步时下界限制一个分支可能达到的最快速度，只有满足资格要求的可行解才能用于速度剪枝。*

`SearchSession` 外层选择并行切分和放置。对每个配置，编译器返回待选项时，搜索器优先尝试偏离默认选择较少的组合，剔除冲突项并合并等价的基础计划。内层先尝试各计划的首解，再根据当前较优的锁和最近一次仿真反馈提出局部调整。绑定失败的候选保留诊断，重复锁按指纹去重。[搜索循环](costmodel/search/search.py) · [下界](costmodel/search/bounds.py)

默认每个配置最多尝试 32 个实现组合，保留 4 份不同的基础计划，进行 8 次完整评价和 16 次求解调用。每次调用使用 OR-Tools 9.15.6755、单工作线程、随机种子 42，确定性时间上限为 0.2。一次提案最多调用两次求解器。预算中 `candidates` 另行限制整个搜索的候选数量。[调度预算与回放](USAGE.md#调度预算与回放)

`proxy_ns` 和 `proxy_lower_ns` 只描述局部窗口的目标与下界。`SearchResult.best_key` 从有步时、无回放故障、可行或可估算的候选中，依次按仿真步时、最高单卡峰值、调度锁指纹升序取首项。`best_schedule` 给出对应的锁。正式排名 `ranking` 另需满足资格条件。[排名判定](costmodel/search/selection.py)

每次检查实现组合都占用预算，冲突也计入 `combinations`。`coverage.implementations` 按配置记录已检查的选项、训练指纹和首个失败原因，也保留尚待展开的路径前缀。

编译后的容量下界可排除必然超限的候选。显式指定训练配置时仍执行仿真，保留实际分配与容量诊断。[搜索分支](costmodel/search/search.py) · [容量剪枝回归](tests/test_offline.py)

检查覆盖范围时，同时看 `coverage` 里的 `combinations`、`splits`、`proposals`、`evaluated`、`solves`、`windows`、`truncated` 和结果的 `stopped`。即使待展开队列与在途任务都为空，局部求解或组合预算仍可能截断搜索。此时只能说明已评估集合中的最优结果。

### 故障恢复

单份计划内按一个时钟串行执行。`ResultStore.run(workers=...)` 可并发评估多份独立计划，按提交顺序消费反馈。派发前检查进程驻留量、尚未触及的承诺页、构建增量和在途结果，容量不足时缩小批次。搜索历史将评分和记录页分开存取，恢复时按需读取计划和明细。[准入控制](costmodel/search/admission.py) · [历史记录](costmodel/search/history.py) · [主机预算](native/common/host_budget.hpp)

`SearchSession.snapshot` 保存待展开队列、在途工作、计划、结果和预算进度。设置 `wall_ns` 时，直接恢复快照会延续已用时间。`restore` 从发放记录核对候选分支、计划、锁和评价，按相同的评分规则重建结果，并检查撤销状态和资格区间。缺失评价或排名与证据冲突时，恢复失败。[快照与恢复](costmodel/search/search.py) · [中断恢复测试](tests/test_offline.py)

跨进程恢复使用 `ResultStore` 的事务日志。它独立记录计时和暂停状态，按发放顺序提交结果，提前返回的评价先进入缓冲。处理冲突结果时保留用户已提交的撤销和暂停操作。[搜索事务](costmodel/search/transactions.py)

生成评估报告时，在途任务、被预算截断的配置及候选结果各自按键排序。这样即使快照恢复改变了字典插入顺序，步时相同的多个待判定候选在 `assessment.unresolved` 中也能保持相同次序。

- 进程中断或租约到期后，按重试策略处理未提交工作。过期租约返回 `STALE`。
- 同一租约重复提交相同摘要时返回 `DUPLICATE`。不同摘要触发 `CONFLICT`，已经提交的冲突结果会被撤销。
- 事务提交前写入失败时，从上次已提交状态恢复。恢复旧任务需要匹配任务、策略和预算版本。

## 固定配置、搜索与独立比较

| 入口 | 调用方式 | 输出 |
| --- | --- | --- |
| 固定训练配置 | `CostModel.predict(bundle, candidate, environment, policy)` 准备任务，将一份训练配置交给搜索器。可在该配置内比较多个调度。 | `Prediction`，含被选计划、评价与覆盖信息 |
| 配置搜索 | `CostModel.optimize(prepared, constraints, budget)` 按给定约束探索候选。 | `SearchResult`，可按候选键查计划与评价 |
| 完整锁回放 | `CostModel.replay(prepared, base, schedule)` 校验任务与注册表，重新绑定给定锁并运行。 | `Evaluation`，含记录、指标与诊断 |

三个入口共用绑定、`CandidateRunner`、`Simulator.run_many` 与 `Evaluator`。在 `predict` 或 `optimize` 中指定完整的 `schedule` 时，仍需得到与锁匹配的基础计划，求解调用数为零。若同一回放序列的更新改变了执行拓扑，已有锁无法覆盖，返回 `PENDING / topology_change`。[统一入口](costmodel/prediction.py) · [回放校验](costmodel/evaluation/replay.py) · [入口一致性测试](tests/test_offline.py)

### 快照与锁的兼容性

| 对象 | 格式 |
| --- | --- |
| 原始请求、预测输出 | `Predict.v1`、`Prediction.v1` |
| 模型包、训练图 | `ModelBundle.v2`、`D02.v1` |
| 准备好的任务 `PreparedTask`、机器描述 `MachineSpec` | `D03.v2`、`D03.v1` |
| 基础计划、调度锁、可执行计划 | `D05.v1`、`Schedule.v2`、`ExecutablePlan.v2` |
| 单条序列记录、候选评价 | `D08.v1`、`D09.v1` |
| 搜索快照 `SearchState` 和结果 `SearchResult` | 均为 `D10.v2`，恢复时传入 `SearchState` |
| `ResultStore` 日志身份 | `D11.v1` |

`prepare` 根据模型包中的符号和端口关系绑定每次更新。普通图保留 `row_axes`，分别标识输入行和监督行。局部工作量按对应的符号表达式计算。准备好的旧任务缺少来源信息，须从原模型和输入重新执行 `prepare`。已有兼容模型包可直接在无 Torch 环境重新绑定。[来源绑定](costmodel/model/model.py) · [任务版本检查](costmodel/task/prepare.py)

`D05.v1` 是基础计划的记录格式。编译缓存和搜索恢复按准备快照的任务放置区分。`training.row_block` 采用 `D05.v8` 和 `D10.v2-policy9`，其余采用 `D05.v7` 和 `D10.v2-policy8`。行块先保留全部绑定字段，按原 `D05.v7` 核完整锁签名。迁移后重新执行，旧行块评价、游标与日志均失效。核对更早的锁时，再移除绑定图中新增的 `tile_axes` 重建先前的 `D05.v7` 身份，再按原字段投影各次尝试的 `row_inputs` 和 `invocation_ports`，重建 `D05.v6` 身份。若新捕获证明所有参数均独占完整紧密存储，还可按旧包结构投影参数信息，核对更早的同版签名。再按各版元数据重建 `D05.v5` 和 `D05.v4` 键。重建 `D05.v2`、`D05.v3` 键时，从图身份中移除后续版本派生的行信息。每次都校验重编译后的整份物理计划，新增部分和通信、布局、服务或工作量的变化会使旧锁失效。[锁身份检查](costmodel/planning/ir.py)

迁移旧 `D06.v1` 流序时，程序同时识别当前指纹和 D05 原始记录摘要。旧版摘要只省略值为 `None` 的新增字段 `packed`，其余字段按 D01 原序编码。基础计划必须为非固定原生图，旧锁须完整声明主机队列和流序且 `order`、`lanes`、`gates` 均为空。升级后仍执行当前绑定校验。`delay_dw` 必须关闭，流水策略须为 `free`。遇到 `recompile` 或 `legacy_schedule`，应从任务和当前资源约束重新编译，保存新锁。[快照编解码](costmodel/common/contracts.py) · [锁迁移条件](costmodel/planning/executable.py)

### 比较两次预测

`gain(before, after)` 比较两份独立预测的 `tgs`，增幅为 `tgs_after / tgs_before − 1`。有效工作量和设备数相同时，可化简为 `T_before / T_after − 1`。开头的例子若覆盖整步，步时从 4 ms 降至 3 ms，减少 25%，吞吐提高约 33.3%。实际流水中还应核对阻塞和资源竞争，局部重叠增加时，整步仍可能变慢。[流水与预取测试](tests/test_prediction.py)

## 哪些结果可以用于决策

单项服务来自硬件峰值、声明的效率或独立原语测量。服务查询核对硬件、形状、精度、布局与实现版本。测量点还需提供计时条件、预热、重复观测和稳定性证据。缺少必要服务时保留诊断。整步或阶段训练耗时仅用于预测后的独立比较。[服务模型](costmodel/hardware/performance.py) · [校准逻辑](costmodel/hardware/calibration.py)

- **可估算**。`Evaluation.status` 为 `PENDING`、已算出步时且原因仅限 `synthetic`、`qualification` 或 `missing_correction` 时，`estimated=True`。预测层以 `ESTIMATED` 展示，可用于筛选后续实测方案。
- **容量超限**。原始峰值超预算或物理容量不足时，预测层以 `OOM` 展示。定位时核对资源域、峰值时刻和仍在使用的分配。
- **正式可行**。`Evaluation.formal` 要求来源为非合成且状态为 `FEASIBLE`。资格检查覆盖局部服务（Q1）、参考片段（Q2）、盲测误差（Q3）、候选域（Q4）和版本适用范围（Q5）。未提供证据时五项均为 `NOT_RUN`。[评价逻辑](costmodel/evaluation/evaluation.py) · [证据检查](costmodel/validation/evidence.py)

### 大图验收示例

衡量单个候选时，从读取输入到结果可用记录总耗时，并分项记录建图与编译、调度生成与绑定、输入准备、物理仿真、结果转换、评价和持久化。需要恢复时另记读取、校验和首次查询耗时。单个候选端到端超过 300 秒时，优先定位最耗时的阶段，再继续规模回归。该值是性能排查阈值。执行预算、仿真精度、日志完整性与峰值内存分别验收。

R4.2 的 CPU 合成验收使用 [64 层投影模型](tests/fixtures/models/synthetic-projection-64/v1/model.yaml)，256 个逻辑 rank，流水并行度 2，数据并行度 8，CP 与专家并行度均为 16。每次更新含 4 波微批，序列长 262,144，按 1,024 行分块，采用全重算。各层的 128×128 独立投影权重采用 FP32，层 0 和 32 将行块按 `(cp 坐标 + 本地行块编号) % 16` 路由到 16 个专家。优化器为动量 0.9、学习率 0.001 的 SGD。每份计划的前向、重算、输入梯度与权重梯度共需 2,097,152 次投影发射。

复核时在同一台 Apple M5、24 GiB 内存的参考机上分别冷启动两个 CPU 单进程，固定同一输入、服务表、调度种子和单个求解线程。先限制为两个候选，再按默认八个名额运行。总耗时从读包计到完整计划、摘要和可回放锁落盘，记录进程峰值 RSS、实际求解与完整评价次数、按类别统计的事件数及锁指纹。两份不同计划均需完成评价，合计耗时要求不超过 1,800 秒，峰值 RSS 不超过 8 GiB。默认预算另报资源消耗，并核对相同候选的锁与评价。合成服务用于验证执行规模和复现性，正式排名还需独立的服务与容量证据。
