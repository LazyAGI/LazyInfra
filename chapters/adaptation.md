# 第 23 章 · 新模型接入方法论与验收标准

用户问 `1+1?`。两套模型都答 `2`。把回答遮住，停在模型即将写下第一个字的那一刻，看看它给 `2` 的概率。

**参考模型给了约 90%，新接的模型只给了约 51%。**

这两个概率来自一个手算例子。假设只有两个候选，另一个的得分固定为 0。参考模型给 `2` 打了 2.20 分，新模型给了 0.04 分。把分数 $s$ 代入 $1/(1+e^{-s})$，就得到上面的两个近似值。两次都是 `2` 胜出，第二次却只比另一个候选高了一点。

实际要接的模型是 Qwen4，后面会用它的公开代码重现漏掉一步计算的情形。Transformers 已经能运行它，为什么还要再接一次？团队想用自己的问答数据做[监督微调](finetuning.md#181-监督目标)，还要沿用现有的多卡训练程序。两边读同一份 [Qwen/Qwen4-35B-A3B 公开权重](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)。我们用 Transformers 作参考，目标端由 ms-swift 处理样本，ModelScope Mcore-Bridge（下文简称 Bridge）建层、装权重，Megatron Core 执行训练。

这次要交付的是**纯文本训练**。训练时，给标准答案的概率越低，算出的损失就越大。带着两份不同的分数开始学，第一步就可能把权重改出两个版本。我们会追到第二层，选里面一份应当参与训练的权重，看它怎样影响这次回答，再看这次回答怎样改变它。

## 23.1 计算图差异分析与并行选型

### 同一句回答有两处要计分

<span id="topic-23-1-从发布目录到第一个监督位置"></span>

先把答案也写进样本。这样两边都得给同一个答案打分。哪怕其中一边想答别的，仍能逐个位置对照。

```python
messages = [
    {"role": "user", "content": "1+1?"},
    {"role": "assistant", "content": "2"},
]
```

如果一边刚读完问号，另一边已经读到了 `2`，两个分数就没法比。要知道答案从哪里开始，得看程序把这两条消息写成了什么。用[发布版编码器](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py#L255-L351)的 `render_tokens_and_labels` 处理消息，设 `reasoning_effort="off"`。助手消息已经在里面，设 `add_generation_prompt=False`。模板补了一段系统说明，还在 `2` 前面放了一对空标记。下面用 `\n` 表示换行。

```text
<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n
<|im_start|>user\n1+1?<|im_end|>\n
<|im_start|>assistant\n<think></think>2<|im_end|>\n
```

按[同一版本的分词规则](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README-tokenizer.md)把文本切成[词元](foundations.md#从输入文本到预测标签)，每个词元换成一个编号。这条样本共 30 个词元。从 0 数起，最后五格是下面这样。

```text
位置       25        26        27     28           29
词元       <think>   </think>  2      <|im_end|>   \n
编号       248068    248069    17     248046       198
```

**要看模型准备怎么答，取第 26 行。** 这一行能读到 `</think>`，还读不到下一格的 `2`。模型给词表里每个候选各打一个分，这一行原始分数叫 `logits[26]`。取其中编号 17 的分数，就找到了章首要比的数。再往下一行，模型已经读到 `2`，我们还要考它会不会在这里结束。

在两端计分的地方打印输入编号、位置和目标。单条样本不填充，先逐项比完整前缀和可见范围，再核对下面两行。表中参考端按发布编码结果填写，目标端列出接好后应看到的配对。

| 预测行与可见位置 | 最后读入 | 参考端取下一格 | 目标端取本行 |
|---|---|---|---|
| 26，能看 0–26 | 248069 | 第 27 格的 17 | 17（`2`） |
| 27，能看 0–27 | 17 | 第 28 格的 248046 | 248046（结束符） |

为什么一边取下一格，一边取本行？编码时，每个位置都配一个**标签**。要考的词元填自己的编号，其余位置填 `-100`，表示忽略。第 26 到 29 格的标签是 `[-100, 17, 248046, -100]`。

[Transformers 的损失函数](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/loss/loss_utils.py#L53-L74)在计分时才把标签跟[前一行预测配对](architectures.md#预测行与标签对齐)。[Swift 送入 Core 之前](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/trainers/utils.py#L20-L31)就把标签左移了，末四格变成 `[17, 248046, -100, -100]`，最后一格来自第 0 格的 `-100`。两边各做一次[移位](finetuning.md#标签移位与忽略索引)，最终的配对应当相同。

若还打印出 `(28, 198)`，这边连结束符后面的换行也考了。保留输入里的换行，把它在移位前的标签改成 `-100`，重新计分。此时两边都应只剩下两对「预测行、目标编号」，即 `[(26, 17), (27, 248046)]`。换行在第 26 行的可见范围之外，若这一行的原始分数仍不同，就得去查生成这行分数的计算。

### 沿着第 26 行找到第二层的另一份输入

<span id="topic-23-1-计算图与六份接入契约"></span>

每层都会给这 30 个位置各算出一行新值。让两边从同一份输入出发，逐层保存第 26 行。遇到第一对不同的输出，就退回这一层的入口，在它内部多取几个点。下面是章首教学故障中，相邻两次取值的结果。为了能手算，我们把一行简化成一个数，第二处往后的运算直接把它当作 `2` 的得分。

| 在哪里取值 | 参考端 | 目标端 |
|---|---:|---:|
| 第一层刚算完 | 0.04 | 0.04 |
| 第二层即将进入注意力计算 | 2.20 | 0.04 |

只测第一层，两边一模一样。到第二处，目标端还停在原值。现在能圈出的范围只有这两处之间。是参考端多做了一步，还是两边都做了，目标端算出了零？

打开 [Transformers 的 Qwen4 文本层](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1525-L1554)，从 `forward` 收到上一层输出的地方往下读。真实模型的一行是一串数，也就是向量。把上一层输出的所有向量记作 `h`。在进入注意力之前，这段代码还取了一份原始词元编号 `ids`，结合 `h` 算出一份增量，逐项加回 `h`。做这件事的模块名叫 `ple`，即逐层嵌入（PLE）。

再看一眼 [Qwen3.5 文本层的同一段](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L937-L993)。那里保存好原来的向量，就开始做归一化，没这次加法。假如只沿用了这段写法，即使上一层的向量传对了，也不会拿这些编号去算增量。这里只比较这几行，假定其余差异都已处理。

回到目标端，把第二层的子模块名打印出来，再列出源权重里没找到去处的名字。假设我们故意漏建了这个模块，检查结果就会是这样。

```text
第二层子模块中找不到 ple
未装入的权重中有 model.language_model.layers.1.ple.key_proj.weight
```

这就能区分刚才的两种猜测了。连模块都没建，根本没算过那份增量。只有加载器还允许跳过未匹配的权重，程序才可能一路跑到答出 `2`。下文所引的公开实现已经支持这条分支。我们对照它补回演示里漏掉的代码，跟踪的就是上面这份投影权重。

:::fold 选读 · 在目标端分开追查样本、模块和权重
样本带来编号，配置决定建哪些模块，权重文件提供模块里的数。三路在 Megatron Core 前向时汇合。

每一步读了什么、结果送到哪里，连起来就是计算图。只要样本能走通，哪怕中间少建一个分支，也可能得到形状正确的输出。验收时把检查点放在两条输入刚刚汇合的地方，能直接看到那条分支有没有起作用。
:::

### 从显存瓶颈选择并行方案
<!-- fold -->

能在一台设备上做小实验，就先别拆。放不下时，把一次送入的样本数降到 1，先用短输入，再只增加长度。记录装载、前向、反向、更新各自的[显存峰值](foundations.md#13-显存账本按张量存活时间计算峰值)，从最早超限的地方选分支。训练除了存权重，还要存每个参数的变化率（梯度），以及负责更新权重的优化器留下的历史。

- **短输入也装不下。** 若权重、梯度和优化器历史常驻占得多，先用 [ZeRO 或全分片数据并行（FSDP）](data-parallel.md#72-zero-与-fsdp-的状态切分)让处理不同样本的设备分摊状态。如果聚合一个大矩阵就超限，要用支持该矩阵布局的张量并行（TP）拆开计算。单层放得下、层数太多时，再用流水线并行（PP）分放层段。
- **主要是专家层占满。** [混合专家模型（MoE）](moe.md#31-从-dense-到-moe共享专家top-k-与活跃参数)为每个词元选择部分子网络。用[专家并行（EP）](expert-parallel.md#91-ep-与-etp-的切分逻辑)分放专家。单个专家仍太大，再考虑切分它内部的矩阵。分走专家不会自动分走 PLE 表。
- **只有长输入在反向时超限。** 先少存中间结果，反向时重算。仍超限再考虑上下文并行（CP），分段处理长序列。除了注意力能读到的历史，还要查跨段时 PLE 能否拿到前段末尾的编号和卷积所需的历史。

每次只改一种切分，记下[各进程和通信组](communication.md#61-集群中的-gpu进程与通信组)，重新核对一次完整更新。[第 8 章](model-parallel.md)展开这些切分方式。

:::fold 两张 8 GB 卡上试全参数更新的预算
这是 Qwen3-0.6B 的独立算例。当前布局是两份数据副本、TP=1，检查常驻状态和完整更新。先看这个版本的发布目录，参数都在一个文件里。

[![Qwen3-0.6B 的配置、权重与分词文件](../figures/ch23-qwen3-release.svg)](../figures/ch23-qwen3-release.svg)

按[配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json)计算，词嵌入和输出层共享权重，只计一次，共 596,049,920 个参数。假设按十进制计，每卡 8 GB，预留 2.4 GB 给激活、通信、临时空间和余量，常驻预算为 5.6 GB。每个参数存 BF16 权重和梯度各 2 字节，另存 FP32 主权重和 Adam 的两份历史，共 12 字节。

| 布局 | 每卡摊到的字节数 / 参数 | 每卡常驻 |
|---|---|---:|
| 普通数据并行 | `2 + 2 + 12` | 9.54 GB |
| ZeRO-1 分优化器状态 | `2 + 2 + 12/2` | 5.96 GB |
| ZeRO-2 再分梯度 | `2 + 2/2 + 12/2` | 5.36 GB |

只有最后一项低于预算，余约 0.24 GB。先试两卡 ZeRO-2，实测含更新的整步峰值，确认[梯度分片精度](#check-ch23-gradient-bytes)。两卡都保留完整投影，按全局坐标还原的是梯度等分片状态。这里不使用 TP=2 的本地第 384 行映射。
:::

### 问：第 15 格标签填了 -100，为什么训练时还要用第 15 行预测答案？

这道题提前用[第 23.3 节](adaptation.md#233-三种训练栈的职责划分与接入案例)的 Qwen3-0.6B 编码。第 15 格是答案前的换行，答案和结束符在第 16、17 格。换回本节 Qwen4，相应的三个位置是 26、27、28。

**第 15 格的 `-100` 略过了第 14 行对换行的预测。** 第 15 行要预测的是下一格的答案。把未移位的标签往前对齐一行，就能看到哪两行要计分。

| 分数行 | 下一格的标签 | 计分对象 |
| ---: | --- | --- |
| 14 | `labels[15] = -100` | 忽略换行 |
| 15 | `labels[16] = 17` | 答案 `2` |
| 16 | `labels[17] = 151645` | 结束符 |

现在只把 `labels[16]` 也改成 `-100`。少掉的正是第 15 行对答案的预测，分母从 2 降到 1。若程序还在给答案计分，先查交叉熵取的是哪一行分数。

### 问：两卡 ZeRO-2 还剩 0.24 GB，把梯度分片换成 FP32 够用吗？

<span id="check-ch23-gradient-bytes"></span>

这里用组合 C 的 Qwen3-0.6B 全量训练预算。每卡 8 GB，预留 2.4 GB，常驻状态预算 5.6 GB。两卡 ZeRO-2、TP=1，BF16 梯度分片时每卡常驻 5.36 GB。

**不够。每卡要多留约 0.60 GB。** 只替换常驻的梯度分片，权重和优化器状态都不动。BF16 梯度每个参数占 2 字节，两卡分摊后每卡占 1 字节。换成 FP32，每卡就要占 2 字节。

把多出的 1 字节乘上 596,049,920 个参数，就能算出这笔差额。权重占 2 字节，优化器状态占 12 字节并由两卡分摊，每卡每个参数占 $2+4/2+12/2=10$ 字节，常驻约 5.96 GB，超过 5.6 GB 的预算约 0.36 GB。

如果实现只在跨卡汇总（归约）时临时转成 FP32，先看那一刻还有哪些张量存活。此时要重算的是峰值，表里的常驻梯度仍按它实际保存的精度记。

## 23.2 权重转换、算子对齐与数值验收 SOP

### 顺着权重名找到要改的三处代码

<span id="topic-23-1-注册表把模型名带到实际执行的代码"></span>

先找目标端用的是哪个加载器。拿模型名去查 [Swift 注册表](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/model/models/qwen.py#L2244-L2266)，会看到 `Qwen4MoeLoader`。我们要改的是给 Megatron Core 建层的代码，还得拿 [`config.json`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) 顶层的 `model_type=qwen4_moe` 去查 [Bridge 注册表](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/mm_gpts/qwen4_exp.py#L10-L32)。默认打开 `USE_MCORE_GDN` 时，这个名字指向 `qwen4_exp.py` 里的 `Qwen4ExpMMLoader`。只找名叫 `qwen4_moe.py` 的文件就会错过它。

<span id="topic-23-2-第二层要同时收到向量和编号"></span>

**按全局层号建模块。** 配置里的 `text_config.ple_layer_ids` 是 `[2]`，未装入的权重名却写着 `layers.1`。看[建层条件](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/gpts/qwen4_exp.py#L61-L81)，这里用的是从 1 开始的全局层号。权重名用的是从 0 开始的下标。它们指向同一层，打印建好的前两层，应当只有第二层有 `ple`。

**再把那份权重装进去。** 打开[权重索引](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json)，在 `weight_map` 搜全名，找到保存它的文件。

```text
model.language_model.layers.1.ple.key_proj.weight
→ model-00032-of-00033.safetensors
```

[文件头](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model-00032-of-00033.safetensors)给出的矩阵是 [BF16](precision.md#141-bf16fp8fp4-的数据表示量化尺度与累加精度)，8192 行、2048 列。[装载代码](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/gpts/qwen4_exp.py#L596-L634)里的 `_set_layer_state` 去掉截至 `layers.1.` 的前缀，`_set_layer_ple` 再把 `ple.key_proj.weight` 写到本层 `ple` 模块里的 `key_proj.weight`。装完后，按原来的行列顺序读回矩阵，和源文件逐项比。它对上了，只能说明这一份装对了。还要核对整张参数清单，查漏装、重复装入和没有来源的参数。

**最后让模块拿到编号。** [参考端的调用](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1525-L1554)给出了加法的位置。顺着目标端往回找，[模型入口](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/gpt_model.py#L332-L349)把原始 `input_ids` 放进 `extra_block_kwargs`，让[第二层](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/gpts/qwen4_exp.py#L82-L102)在注意力之前还能取到它。下面的伪代码只保留和这次修补有关的几行，`attention_path` 代表原有的后续计算。

```python
# 改前，第二层直接往下算
def old_forward(h):
    return attention_path(h)

# 改后，建层时按全局层号选择分支
def build(layer, number, config):
    layer.ple = PLE(config) if number in config.ple_layer_ids else None

# 装载时，拿第二层的这份投影举例
def load_projection(layer, index):
    key = "model.language_model.layers.1.ple.key_proj.weight"
    load_into(layer.ple.key_proj.weight, read(index[key], key))

# 入口保留 ids，每层都传入原始编号
def forward(layer, h, ids):
    if layer.ple is not None:
        delta = layer.ple(h, ids)
        h = h + delta
    return attention_path(h)
```

<span id="topic-23-2-把第一次差异缩小到一次加法"></span>

重跑 `1+1?`，在第二层记录这次调用。没有调用，先看模块是否建好，再看前向有没有走到它。进了分支却没传编号，这版 Bridge 会直接报错。若 `h`、编号和装入的参数都相同，算出的 `delta` 仍不同，才把其中的单个运算（算子）拆出来测。遇到框架缺少的算子，先用参考写法补齐这一步。替换成训练用的实现时，还得做下文的局部对照。

回到开头的两个候选。现在第二层在第 26 行算出增量 2.16，加回去得到 **0.04 + 2.16 = 2.20**。另一个候选仍是 0，`2` 的概率回到了约 90%。前后两次都能答对，只有第二次补上了漏掉的计算。

:::fold 选读 · 在 CPU 上关掉一次分支，再把它接回去
在装有 PyTorch 和 `transformers==5.27.0` 的环境中，从仓库根目录运行 [`python labs/adaptation_ple.py`](../labs/adaptation_ple.py)，无需下载整模。脚本保留上面的 30 个编号，用随机权重和缩小的两层 Qwen4 文本模型。只留第一层会绕过要测的分支，这也是[按差异选测试层](https://swift.readthedocs.io/zh-cn/v4.3/Megatron-SWIFT/Custom-Model.html)的理由。

先让两层照常计算，保存第一层输出、PLE 收到的编号、返回的增量和加法后的向量。第二次临时设 `second.ple = None`，第三次恢复原模块。CPU 实测第一层输出相同，关掉分支时第二层加法处的第 26 行不同，恢复后逐项相同。这里比较的是向量，脚本没有算出章首的两个概率。
:::

### 同一份权重还要能学到东西

<span id="topic-23-2-前向相同的两条路也可能传回不同梯度"></span>

刚装进第二层的 `key_proj.weight` 已经用来算答案了。现在让两套程序各学一遍这条问答。按约定，这份权重应该参与训练。假如参考端确实改了它，目标端却原封不动地把它存了回去，刚才的答题测试能发现吗？

答题发生在更新之前，看不出来。把检查点放在程序改权重之前，看看两边有没有算出相同的调整依据，也就是这份权重的[梯度](foundations.md#11-数据流全景前向反向与优化器更新)。它告诉我们，轻微改变权重里的某个数，会让这次损失怎么变。

:::fold 选读 · 一行代码让分数照旧，权重却收不到梯度
把 `h + delta` 写成 `h + delta.detach()`。[两层 CPU 脚本](../labs/adaptation_ple.py)的这次对照用同样的输入，给两个位置的输出分别传回 1 和 2。前向值逐项相同，`h` 的梯度变了，这条路径上的 `key_proj.weight` 梯度变成 `None`。

先确认参数没有被冻结。清空旧梯度后，`None` 表示本次没有拿到梯度张量，有张量但全是零则说明这次算出的各项为零。若两边梯度相同且参考端确有更新，再看负责修改参数的优化器里有没有这份权重，学习率和历史状态是否一致。

脚本最后接一个随机输出层，用 FP32 让模型学一次 `1+1? → 2`。先看 `scored rows` 是否为 `[(26, 17), (27, 248046)]`，再看 `key_proj` 的最大变化量是否大于零。这里验证的是小模型中这份权重确实能更新。
:::

### 从一次局部对照到整批损失

<span id="topic-23-2-一条回答的两次预测要分开比"></span>

**第一次对照，只测补上的运算。** 从参考端取同一份 `h`、编号和权重，分别交给两种实现。先比 `delta`，再给两份输出传回同样的数，模拟后续计算传来的梯度。若 `h` 的梯度和投影权重的梯度也都对得上，说明在这组输入和上游梯度下，两边的算法给出了相同结果。刚才传回去的数是我们给的，训练程序自己算出来的还没比。

**第二次对照，让两边各自从消息开始算。** 先按相同词表顺序比第 26、27 行的全部原始分数。目标端若[传了标签只返回损失](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/gpt_model.py#L589-L594)，就在计分前保存分数。取正确目标的概率 $p$，这一次预测的[损失](architectures.md#23-损失函数与反向梯度的起点标签移位与单卡交叉熵手算)是 $-\ln p$。把 `2` 和结束符的损失分开比，再比两项之和与有效目标数。只看总和，前一项多算、后一项少算，恰好抵消也看不出来。

编号、位置和计数要完全相同。分数、损失和梯度是浮点数，比较前用同精度重复运行和更高精度的小样本估计[舍入与累加误差](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)，分别约定绝对和相对容差。按计算顺序记下首个超差的层、位置、分量和两边的值。若逐项都对，只有整批的平均损失不对，下一步就查分母。

<span id="topic-23-2-同一批样本拆开算-更新应该保持一致"></span>

把刚才有两个目标的样本记作 A。为试出分母有没有算错，再放进一条有三个目标的 B。约定每个目标等权。为了手算方便，这里另取一组损失值。

| 样本 | 每条有几个目标 | 每条的损失和 | 每条的平均损失 |
|---|---:|---:|---:|
| A | 2 | 4 | 2 |
| B | 3 | 9 | 3 |

一批放 A、A、A、B。两边都算出了表里的每个数，参考端报 `21/9`，目标端却报 `9/4`。顺着后一个数往回算，正好是 `(2 + 2 + 2 + 3) / 4`。它给每条样本相同的权重。这样一来，B 的三个目标加起来只和 A 的两个一样重。

只把 B 换成 A，两种算法都得到 2。这样的测试会放过错误。把 B 放回去，改成[分别累计损失和有效目标数](https://unsloth.ai/blog/gradient)，到整批再除一次。复测时，无论整批送入还是拆开送入，都应看到损失和 `4 + 4 + 4 + 9 = 21`，计数 `2 + 2 + 2 + 3 = 9`，平均损失 `21/9`。

最后检查反向计算实际用的缩放是否等效于除以 9，再从相同权重和优化器状态走一步，对照 `key_proj.weight` 的梯度和更新前后的差值。

### 权重分片实例：先确定坐标，再确定存储顺序
<!-- fold -->

换一个例子，专门练习发现「形状对、行序错」。这一段用第 23.3 节组合 C 的 Qwen3-0.6B，假设要为它另接一个按头分组的 TP=2 后端。检查对象是**每个进程的本地投影**。第 23.1 节选读中的两卡 ZeRO-2 预算用 TP=1，那里两卡各有完整投影。

[注意力](architectures.md#单行查询的-kv-读取与汇总)把输入投影成查询 Q、键 K、值 V。[分组查询](model-parallel.md#分组查询注意力的按头切分)让几个查询头共用 K、V。先缩成 4 个 Q 头和 2 组 K/V，每头一行，输入取 1，输出就等于权重。Q 依次是 10、11、12、13，K 是 20、21，V 是 30、31。约定每组按两个 Q、一个 K、一个 V 放置，进程 rank 0 应拿 `Q0,Q1,K0,V0`，rank 1 拿 `Q2,Q3,K1,V1`。

看图中框出的最后一格。按组切分得到 V0 的 30，把全部 Q、K、V 直接拼起来对半切却得到 Q3 的 13。后者按原顺序拼回去也能还原源矩阵，所以得绕过转换器，按全局头号从源权重独立取行。

在[实际发布权重](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/model.safetensors)里，首层 `model.layers.0.self_attn` 下面的 Q 矩阵按输出行、输入列存成 `[2048, 1024]`，K、V 各是 `[1024, 1024]`。配置指定每头 128 行，不能用隐藏宽度 1024 除以 16 个查询头猜成 64。每组 `256 + 128 + 128 = 512` 行。8 组对半分，两个进程各拿 2048 行。

以本地下标 384 为例。rank 0 先放 Q0、Q1 共 256 行，再放 K0 的 128 行，接下来是 V0 首行，首值约 `0.012146`。若直接对半切，会拿到 Q 的第 384 行，首值约 `-0.011230`。[换到 rank 1 再查一次](#check-ch23-qkv-row)。

在已有该版本权重的目录中，可用 PyTorch 和 safetensors 在 CPU 上模拟两份分片。

```python
import torch
from safetensors import safe_open

prefix = "model.layers.0.self_attn."
with safe_open("model.safetensors", framework="pt", device="cpu") as f:
    q, k, v = [f.get_tensor(prefix + p + "_proj.weight") for p in "qkv"]

groups = torch.cat([q.reshape(8, 256, 1024),
                    k.reshape(8, 128, 1024),
                    v.reshape(8, 128, 1024)], dim=1)
shards = groups.reshape(4096, 1024).chunk(2, dim=0)
for rank, shard in enumerate(shards):
    for j in range(4):
        g = 4 * rank + j
        start = 512 * j
        assert torch.equal(shard[start:start+256], q[256*g:256*(g+1)])
        assert torch.equal(shard[start+256:start+384], k[128*g:128*(g+1)])
        assert torch.equal(shard[start+384:start+512], v[128*g:128*(g+1)])
print("rank 0", shards[0][384, 0].item())
print("rank 1", shards[1][384, 0].item())
print("直接对半切的 rank 0", q[384, 0].item())
```

两张卡的预期首值并排看，**rank 0 约为 `0.012146`，rank 1 约为 `0.034180`**。第三行是错误切法，约为 `-0.011230`。

若投影相同、注意力仍不同，检查 Q、K 各自按头归一化的权重和 `rms_norm_eps=1e-6`，再核对[旋转位置编码](architectures.md#rope)的顺序和位置。V 不走这两步。[参考前向](https://github.com/huggingface/transformers/blob/1fe05da6d47fbdaf044c2eb33a1c86f3980eea9e/src/transformers/models/qwen3/modeling_qwen3.py#L208-L249) · [第 24 章的分片算例](24-training-onboarding.md#权重分片与本地行号)

若换成[低精度格式](precision.md#从一个点积理解-fp8-的缩放与误差)，还要检查每片的缩放范围、舍入和累加精度，记录反向实际读取的值。上面的数只针对这里的 BF16 权重。

### 所有组合都按同一顺序验收
<!-- fold -->

第一次扩到多卡，保持整批样本不变。先按全局坐标还原分片，再比各位置的分数、[整步的目标数](#check-ch23-global-loss)、梯度和更新。只在[拼接样本](finetuning.md#184-序列打包packing)时出错，就固定后一条、改前一条，查后一条能否读到前一条的内容。用缩小的配置验证过的更新，还要在有足够容量的设备上用完整模型复验。[第 24 章的逐级验收](24-training-onboarding.md#逐级验收与容差校准)给出了具体操作。

第一次[保存训练进度](pretraining.md#172-检查点保存与训练恢复)时，留一条连续运行的路径作对照。两路都完成第一步，保存模型、优化器、学习率调度器、随机状态、精度状态和下一批数据的位置。图中上路连续运行，下路从存档重启。

先确认两路读到同一批数据，再比第二步的损失、学习率和更新后的权重。若只在更新后出现差异，可以试着单独丢掉优化器积累的[动量](#check-ch23-resume)，看能不能复现。

下面是[第 24 章恢复实验](24-training-onboarding.md#连续运行与断点恢复)中的两层 Qwen3 CPU 算例，使用独立的 Qwen3 环境。[恢复脚本](../labs/onboarding_qwen3_resume.py)会导入同目录的 [onboarding_qwen3.py](../labs/onboarding_qwen3.py)。装好 `uv` 后，在仓库根目录运行下面的命令。

```bash
uv run --python 3.12 --with transformers==4.57.3 --with torch==2.9.1 python labs/onboarding_qwen3_resume.py
```

本次 CPU 运行中，`resume` 行的批次、损失、学习率、权重都一致。`no momentum` 行的前三项仍一致，最大权重误差却是 `2.546e-02`。

比较速度时，固定设备、批量、精度和序列长度分布，先确认没有少算目标。预热后记录完整一步的时间和峰值显存，分开报处理的非填充词元数和参与计分的目标数。结合[第 21 章的时间线](performance.md#211-训练调优的基本流程与关键路径)定位等待，每次只改一项，按[第 22 章](optimization.md#224-组合优化稳态交付与回退)复验。

### 问：两份 QKV 分片形状相同，本地第 384 行分别对应哪个头？

<span id="check-ch23-qkv-row"></span>

**rank 0 取 V0，rank 1 取 V4。** 这里只看 Qwen3-0.6B 的 TP=2 分组投影。沿用每组 512 行、每个 rank 放 4 组的排法。下标从 0 开始，前 256 行放两个 Q 头，接着 128 行放 K。两个 rank 的第 384 行都落在本地第一组 V 的开头，区别在于本地第一组的全局编号。

- **rank 0 从第 0 组开始。** 本地第 384 行是 V0 的首行，对应 `v_proj.weight` 的第 0 行，首值约为 `0.012146`。
- **rank 1 从第 4 组开始。** 本地第 384 行是 V4 的首行。前面已经排了 4 个 V 头，每头 128 行，所以要取源矩阵的第 $4\times128=512$ 行，首值约为 `0.034180`。

取首分量为 1、其余全为 0 的输入，两个本地投影输出的第 384 项保留六位小数后，就该分别得到这两个数。如果两份分片都读出第一个数，先查计算源行号时有没有加上前四组的偏移。

只查这两个数，能证明其余通道都排对了吗？可以用[附录 A.1 的实验二](labs.md#实验二融合权重的切分与通道配对)试一试。在仓库根目录运行 [`python3 labs/fused_shard_probe.py`](../labs/fused_shard_probe.py)。这次切的是前馈层的门控和上投影。两种切法都能拼回原矩阵，再看 `divergent feature IDs`。第一次输入只暴露通道 0、2 的错误，换一个输入才发现通道 1、3 也错了。

### 问：Q0 和 V0 的梯度接反了，为什么用全 1 的上游梯度查不出来？

**两个相同的数交换位置，结果不会变。** 用 TP=2 小例子里 rank 0 的四行投影，按 Q0、Q1、K0、V0 排，权重取 10、11、20、30，输入取 1。若给每个输出都传回 1，交换 Q0 和 V0 的上游梯度，输入梯度中这两项的贡献仍是 $10+30=40$，对应的权重梯度也都是 1。

把 K0 和 Q1 的上游梯度都改成 0。第一轮让 V0 的梯度是 Q0 的两倍，第二轮调换这两个数。

- 上游梯度为 `[1,0,0,2]` 时，输入梯度应为 $10+2\times30=70$。
- 换成 `[2,0,0,1]`，输入梯度应为 $2\times10+30=50$。

如果两路接反，第一轮会得到 50，第二轮反而得到 70。

两轮都记录四行权重的梯度。输入取 1 时，它们应当和这一轮的上游梯度逐项相同。若第一轮权重梯度是 `[2,0,0,1]`，就能把问题定位到第 0 行和第 3 行。

### 问：断点恢复后第二步的前向和梯度都对，为什么更新后的权重却变了？

<span id="check-ch23-resume"></span>

**梯度只告诉我们这一步往哪边走，更新量还取决于此前积累的动量。** 试着只把存档里的动量拿掉。把两行输出分别乘 1 和 2，再相加，得到测试目标 $L=x(w_Q+2w_V)$。带动量的 SGD 每一步都把上步动量的一部分加到本步梯度上，再按学习率从权重里减去相应的量。

$$
m_t=\mu m_{t-1}+g_t,\qquad w_t=w_{t-1}-\eta m_t.
$$

- 按 Q0、V0 的顺序记两行权重，初值为 $w_0=(10,30)$。$w_t$ 表示第 $t$ 次更新后的权重。
- $g_t$ 是本步对两行权重的梯度。输入 $x$ 依次取 1、2，梯度分别为 $(1,2)$、$(2,4)$。
- $m_t$ 是本步动量，初值 $m_0=(0,0)$。动量系数 $\mu=0.5$，每步保留上次的一半。
- $\eta=0.1$ 是学习率，决定从权重里减去多少倍动量。

第一步更新后，存档里有权重 $w_1=(9.9,29.8)$ 和动量 $m_1=(1,2)$。即使只恢复权重，第二步的损失仍是 $2(9.9+2\times29.8)=139$，梯度也相同。差异出在更新时。

- 连续运行或完整恢复，第二步动量为 $0.5(1,2)+(2,4)=(2.5,5)$，权重到 (9.65, 29.3)。
- 漏掉动量，第二步只减去本步梯度的 0.1 倍，权重到 (9.7, 29.4)。

两路的损失都是 139，更新后两行权重却分别相差 0.05 和 0.1。遇到梯度一致、更新不同，优先对照步数、学习率和优化器里保存的历史。

装有 PyTorch 时，可以从仓库根目录运行 [`python labs/onboarding_resume.py`](../labs/onboarding_resume.py)，看第 24 章的 AdamW 实验。先比 `none` 和 `step` 两行。只把优化器步数清零，两行的损失仍相同，`step` 行却显示 `first=delta`，说明最先出现差异的是参数增量。再看读错批次的 `cursor` 行，第一处差异就提前到了 `batch`。

## 23.3 三种训练栈的职责划分与接入案例

### 三套训练栈的职责对照

换一个模型，第 26 行和第二层都得重新找。先看这次保留了哪些程序，哪些步骤换了实现。把处理样本、建模、装载和训练的程序放在一起，叫作训练栈。下面三种组合各挑一处交接来检查。

| 职责 | A · Qwen3-Next | B · Qwen3.5-9B | C · Qwen3-0.6B |
|---|---|---|---|
| 输入 | Swift 模板和数据加载器 | Swift 编码，自写适配器交给 TorchTitan | 发布分词器和 TRL 训练模板 |
| 建模 | Bridge 选层，Megatron Core 执行 | TorchTitan 建文本模型，用 FSDP2 分摊状态 | Transformers 建模，按需用 PEFT 加适配器 |
| 装载 | Bridge 转换、切分发布参数 | TorchTitan 权重适配器映射参数 | Transformers 加载基座，PEFT 可另载适配器 |
| 损失 | Core 算逐词损失，Swift 汇总并返回计数 | TorchTitan 用对齐的标签算交叉熵，训练器汇总目标数 | TRL 的 SFTTrainer 组织标签和损失计算，DeepSpeed 负责分布式反向与更新 |

### 组合 A：Qwen3-Next 接入 Swift、Bridge 与 Megatron Core

沿用章首的训练程序，把模型换成 Qwen3-Next-80B-A3B-Instruct。把前四层平分给两段流水线。假如第二段打印出来的两个模块都是[门控增量网络（GDN）](qwen.md#qwen3-next-的-gated-deltanet-状态更新与分块手算)，该回去看哪条建层规则？

[配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json)写着 `full_attention_interval=4`，每四层的最后一层用全注意力。第二段的本地第 2 层已经是**全局第 4 层**。在 [Bridge 选层处](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/gpts/qwen3_next_gdn.py#L123-L154)打印全局层号，再看[加载器](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/gpts/qwen3_next_gdn.py#L28-L81)找的权重前缀。这一段应先找 `linear_attn.`，再找 `self_attn.`。只跑第一段，哪怕代码每段都从 1 重新数，也发现不了。

### 组合 B：Swift 数据与 TorchTitan/FSDP2 接入 Qwen3.5-9B

这次保留 Swift 处理问答的代码，换成 [TorchTitan 的 Qwen3.5 文本模型](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/state_dict_adapter.py#L46-L69)训练，用 FSDP2 分摊训练状态。把 [Swift 编码出口](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/template/base.py#L1259-L1285)的标签原样交过去，目标数还是 2，却会让模型读到 `2` 才考它 `2`。

沿用同一条问答，用新分词器重新编码。用 `P` 代表答案前的最后一个词元，`E` 代表结束符，表里的 `2` 也代表词元而非编号。保留尾换行但不计分。

| 输入末段 | Swift 标签 | 交给 TorchTitan |
|---|---:|---:|
| `P` | -100 | `2` |
| `2` | `2` | `E` |
| `E` | `E` | -100 |
| 换行 | -100 | -100 |

[TorchTitan 的交叉熵](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/loss.py#L54-L89)直接取本行标签。因此在[数据适配器](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/dataset.py#L42-L65)里，对每条未移位的 Python 列表做一次 `target = labels[1:] + [-100]`。在[组批后](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/collators.py#L65-L106)核对 `P` 这行配到了 `2`，`2` 这行配到了 `E`，[有效目标数](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/types.py#L20-L36)为 2。只检查计数，漏移一格也会得到 2。

### 组合 C：Transformers、TRL、PEFT 与 DeepSpeed 接入 Qwen3-0.6B

现在用 Transformers 装载 Qwen3-0.6B，给 TRL 的 `SFTTrainer` 设 `assistant_only_loss=True`。还是那条问答，按助手区间一数，却有三个目标。把模板给助手圈出的部分打印出来，多出的就是最后那个换行。

用 [Qwen3-0.6B 分词器](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json)和 [TRL 的 Qwen3 训练模板](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/trl/chat_templates/qwen3_training.jinja#L53-L81)，设 `enable_thinking=False`、`add_generation_prompt=False`，得到下面的末段。

| 位置 | 词元 | 模板选中 | 本次要学 |
|---:|---|---|---|
| 15 | `\n\n` | 否 | 否 |
| 16 | `2` | 是 | 是 |
| 17 | 结束符 | 是 | 是 |
| 18 | `\n` | 是 | 否 |

在助手区间里找到结束符，把它后面的换行标签改成 `-100`，再交给负责移位的损失函数。复查实际取分的行，只剩第 15 行预测 `2`、第 16 行预测结束符。按结束符找边界，回答变长了也能用。

:::fold 选读 · 三种组合的启动与交付边界
A 中，[所引版本的 Core](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.0/megatron/core/transformer/moe/moe_layer.py#L620-L624) 在 MoE 训练使用多路注意力 TP 时要求启用[序列并行](model-parallel.md#序列并行的激活布局与通信量)。原生存档续训用 `--mcore_model` 指定存档，设 `--finetune false`，复核第一批样本。详见[第 24 章的调用入口](24-training-onboarding.md#训练栈职责与调用入口)。

B 中，两边靠自写的数据适配器衔接。[训练器](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/trainer.py#L359-L407)汇总本步有效目标数。上例假设每个目标等权。若样本还有逐词权重，须随标签一起移位并另行约定分母。

C 中，若用 PEFT 只训练[低秩适配器](finetuning.md#186-lora-与-qlora)，重载时用同一份基座。若通过 DeepSpeed 训练全量权重，另按实际布局核算显存。两种做法都要复核模板选中的范围。
:::

<span id="topic-23-3-从发布目录到恢复训练"></span>

[第 24 章](24-training-onboarding.md#241-训练入口与样本契约)接着把训练跑起来，检查扩卡和恢复。[第 25 章](rl-onboarding.md#251-训练端与生成端的数值对齐)还要把同一行分数拿去和生成端比，确认[更新后的权重](rl-onboarding.md#252-两轮训练与权重发布闭环)真的用上了。

下次拿到一个陌生模型，从配置里找出第一处不同的层，对照参考端的 `forward` 和权重索引，挑一条会走到新代码的样本。只验答案，漏了加法也能答对。只数目标，移错一格也能数对。留下这条测试之前，问自己一句。

> 如果我刚补的这段代码根本没执行，眼前这项测试还会通过吗？

### 问：同一条对话在两套训练栈里都只算两个目标，怎样看出标签多移了一次？

**把每个目标 ID 和实际取分的行号一起打印出来。** 先找答案 `2`。组合 C 用 Qwen3-0.6B 的分词器，整理数据时把答案的编号 17 放在 `labels[16]`，交给负责移位的损失函数。组合 B 换了模型和分词器，适配器把答案的编号移到与前缀末位 `P` 对齐的那一格，交叉熵直接比较同一行。两条路径都应由读完前缀时得到的那行分数去预测 `2`。

回到组合 C 的编码。若先在适配器里移一次，再在损失函数里移一次，计分的就从第 15、16 行变成了第 14、15 行。答案和结束符都还在，分母也仍是 2。最先暴露问题的是答案的编号 17 配到了第 14 行。

### 问：Qwen3-Next 的前四层分到两段流水线上，第二段为什么容易建错层？

**第二段的本地第 2 层，已经是全局第 4 层。** 从第 1 层开始数，前三层是 GDN，第 4 层是带输出门的全注意力。先把这个四层算例从中间切开，每段各放两层。

- **第一段**放全局第 1、2 层，两层都用 GDN。
- **第二段**放全局第 3、4 层，先用一层 GDN，再用一层带输出门的全注意力。

若每段都从 1 重新数，第二段的第 2 层也会建成 GDN。查这段最后一层时，先确认建层和装权重用的都是全局层号 4。这里应当查找 `self_attn.` 下的权重，若加载器还在找 `linear_attn.`，先核对层号偏移和层型映射。

### 问：两张卡都累积两个微批，为什么直接平均四个微批的损失会算错？

<span id="check-ch23-global-loss"></span>

**微批等权时，短回答里的每个目标占比更大。** 把答案 `2` 和结束符记作对话 A 的两个目标。对话 B 的答案 `4。` 多一个句号，共三个目标。若希望每个目标占同样的权重，就要按[第 7 章的全局归一化方法](data-parallel.md#微批累积与有效-token-归一化)分别累加整步的损失和目标数。

数据并行（DP）组中，rank 0 送 A、A，本地计数 $2+2=4$。rank 1 送 A、B，计数 $2+3=5$。训练器在 DP 组内求和，整步分母为 $4+5=9$。

这次要区分两种错法。若 A、B 的损失总和分别为 4、9，先平均每个微批再平均四批，得到 $9/4$。若各卡先用本地目标数平均，再平均两卡，得到 $(8/4+13/5)/2=2.3$。两者都偏离 $21/9$。先看每个进程交给反向计算的分母，再看汇总梯度用了求和还是平均。

若分母大于 9，先查提问有没有混进计数。两卡各用全局分母 9 归一化本地损失后，梯度贡献应当求和。若框架默认求平均，检查是否有补偿，避免再除一次卡数。 [Trainer 的计数归约](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/trainer.py#L359-L407) · [交叉熵使用全局分母](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/loss.py#L377-L411)
