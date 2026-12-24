# 训练 Cost Model 使用说明

[简介与快速开始](README.md) · [架构与源码导航](DESIGN.md)

从仓库根目录进入工具目录。以下命令使用 Python 3.9+ 标准库，分析结果以 JSON 写到标准输出。

```bash
cd tools/costmodel
```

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
| `constraints`、`budget` | 顶层 `constraints` 控制训练与调度选择，`budget.candidates` 限制评估数量。默认只评估一个。设备预留量另填在 `task.constraints.reserve_bytes`。 |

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
- `--records` 指定含 `study.json`、`errors.json`、`blind.json` 的独立测量记录目录。工具会核验适用范围、误差与盲测记录。[证据检查逻辑](costmodel/validation/evidence.py)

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
