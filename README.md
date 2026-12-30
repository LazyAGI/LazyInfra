# Infra宝典 · 大模型基础设施教程

**[在线阅读](https://lazyagi.github.io/LazyInfra/) · [全书目录](contents.md) · [知识速查](https://lazyagi.github.io/LazyInfra/quick.html#quick) · [知识问答](https://lazyagi.github.io/LazyInfra/faq.html)**

模型学过一次「天气很好」后，为什么更有把握猜出「天气」后面的「很」？

这本中文教程从[第 1 章的手算示例](https://lazyagi.github.io/LazyInfra/foundations.html)讲起，带你了解大模型基础设施（AI Infra）。先算清一次训练怎样改变模型，再看多张 GPU 怎样分担计算和存储。到了推理阶段，跟踪一条请求，看看从用户提问到收到回答，时间都花在哪里。

## 课程架构

全书共 **7 篇、25 章**，第 5 章另有 **6 个模型家族案例**。沿箭头看各篇怎样衔接。读完基础篇后，可按需选读第 2–4 篇，再结合推理或训练任务，学习怎样定位瓶颈、验证优化效果。

[![课程架构图。第 1 篇打基础，第 2 至 4 篇分别讲模型架构、分布式和算子，第 5、6 篇讲推理服务与训练范式，第 7 篇将这些方法用于系统调优和新模型接入。](figures/course-map.svg)](https://lazyagi.github.io/LazyInfra/#course-map)

[交互式课程图](https://lazyagi.github.io/LazyInfra/#course-map) · [SVG 原图](figures/course-map.svg)

在交互图中，点篇名展开每章要点，点章名进入正文。选择「专家并行」「推理缓存」或「在线采样」，可以高亮下表对应的跨篇连线。

### 按问题选读

| 想弄清的问题 | 先看 | 再看 |
| --- | --- | --- |
| 模型选中了专家，数据该发到哪张卡？ | [§3.1 怎样选择专家](https://lazyagi.github.io/LazyInfra/moe.html#topic-3-1) | [§9.2 怎样跨卡派发与回传](https://lazyagi.github.io/LazyInfra/expert-parallel.html#topic-9-2) |
| 生成下一段文字时，哪些历史计算可以复用？ | [§4.1 怎样共享与压缩缓存](https://lazyagi.github.io/LazyInfra/attention-variants.html#topic-4-1) | [§15.2 缓存怎样生成、复用与交接](https://lazyagi.github.io/LazyInfra/generation.html#topic-15-2) |
| 一次对话怎样变成训练数据？ | [§15.1 一条请求怎样生成回答](https://lazyagi.github.io/LazyInfra/generation.html#topic-15-1) | [§20.1 怎样采集多轮交互轨迹](https://lazyagi.github.io/LazyInfra/agent-rollout.html#topic-20-1) |

在网页版，左侧「篇章目录」用来换章节，右侧「本页目录」用来定位小节。按 `/` 搜索知识点，点击插图后可拖动或用滚轮缩放。右上角的月亮和太阳图标可切换明暗主题。

### 带着原文向 AI 提问

在章节里选中一段话，点浮出的「向 AI 提问」。例如在第 8 章选中「张量并行」，选「举例说明」，补充「为什么列并行可以直接拼接，行并行却要相加？」。你可以编辑摘录、取消「附带上下文」，再展开「预览完整提问」核对内容。

还没想好问什么时，在「可以这样问」里选一道题。章首会列出本章不同小节的问题，在正文中提问则优先看所在小节。点「换一组」继续浏览，点「可以这样问」收起列表。选题后会切到「自由提问」，你可以继续编辑，也可以换题，已经写下的补充说明会保留。选题本身不会发送内容。

把鼠标移到小节标题、独立公式、代码块或插图上，就能看到对应的 AI 按钮。也可以按 Tab 聚焦按钮，或在触屏上直接点星光图标。公式会带上原始 LaTeX，代码保留缩进，插图只附图注和链接。章首的「向 AI 提问」始终可见，适合用导读和提纲做复习自测。

| 想用的应用 | 怎样把问题带过去 |
| --- | --- |
| Kimi | 点「前往提问」，在 Kimi 输入框里核对后发送。 |
| 千问（Qwen 国内版）、百度文心助手 | 点「打开并发送」，目标网页会直接发起对话。请先在书里核对提问。 |
| DeepSeek、Z.ai（GLM 国际版） | 建议先登录再点「前往提问」。DeepSeek 尝试预填，Z.ai 可能直接发送。若登录后输入框为空，可回到本页点「复制提问」。 |
| ChatGPT、Claude、Perplexity、Grok 网页版 | 点「前往提问」，目标网页可能直接发送。 |
| Claude Desktop、Claude Code 桌面版或 CLI、Claude Cowork | 点「前往提问」唤起已安装并注册协议的应用。如果没有响应，点「复制提问」后手动粘贴。 |
| 智谱清言（GLM 国内版）、豆包、腾讯元宝、Qwen 国际版、Gemini 网页版 | 点「复制并打开」，在新页面粘贴。 |
| ChatGPT 桌面版、WorkBuddy、DeepSeek Harness 等本地应用 | 点「复制提问」，切换到自己的应用粘贴。 |
| 自定义网页 | 填写 HTTPS 地址，默认复制后打开。若对方支持查询参数，可填入形如 `https://example.com/chat?q={prompt}` 的地址。 |

选择应用后立即记住这次选择。在同一浏览器、同一站点下，刷新、换章、从目录返回或重新打开提问框都会沿用。只保存应用选项，不保存摘录、问题或自定义网址。浏览器限制本地存储时，会尝试在当前标签页里记住选择。

提问在浏览器中生成，无需配置 API Key。直传链接包含完整提问，可能留在浏览历史中。链接过长时会改为「复制并打开」，保留完整内容。若浏览器不允许自动复制，面板会选中完整提问，方便手动复制。

## 跑一次参数更新

在仓库根目录运行[第 1 章的示例](labs/first_update.py)。只用 Python 标准库，普通电脑就能跑。

```bash
python labs/first_update.py
```

给定「天气」，模型要在「很」和「冷」中二选一。这条样本的正确答案是「很」。观察输出中的权重 `w` 和模型选「很」的概率 `P(很)`。

| 步骤 | 权重 | 观察结果 |
| --- | --- | --- |
| 第一次预测 | 0 | 两个词的概率各为 50% |
| 求出梯度 | 0 | 梯度为 −0.5，权重还没变 |
| 更新后再预测 | 0.1 | 「很」的概率升到 52.5%，损失从 0.6931 降到 0.6444 |

**求梯度和改权重是两个步骤。** 对照[第 1 章的推导](chapters/01-foundations.md)，用学习率 0.2 手算一次，就能核对 `0 − 0.2 × (−0.5) = 0.1`。接下来可以用[附录 A 的对照实验](chapters/a-labs.md)检验同一批样本分到两张卡后，更新结果是否一致。

## 本地阅读与构建

要离线阅读当前版本或预览自己的修改，在仓库根目录运行以下命令。建议使用与自动构建一致的 Python 3.12 和 Node.js 22。

```bash
python -m pip install -r requirements.txt
npm ci
python build.py
```

构建后双击 **`dist/index.html`** 即可阅读，公式、搜索和速查都能离线使用。修改章节后重新运行 `python build.py`，再刷新页面。复制站点时请保留整个 `dist/` 目录，Git 会忽略这个目录。

构建还会生成 `dist/llms.txt` 章节索引、`dist/llms-full.txt` 全文和按源文件命名的 Markdown。已发布的阅读页地址和旧版 Markdown 地址仍可使用。GitHub Pages 上的提问引用当前站点的章节和 Markdown。本地预览时使用公开教程链接，避免把本机文件路径带进提问。

**开发预览包**对应各次构建的 `dev` 分支，内容和功能可能落后于 `main`。需要查看开发版时，登录 GitHub，在 [dev 预览工作流](https://github.com/LazyAGI/LazyInfra/actions/workflows/pages-preview.yml)中选择一次仍有附件的成功构建，下载并解压 `lazyinfra-dev-preview`，打开其中的 `index.html`。

## 维护指南

章节文件以两位章号开头，如 [01-foundations.md](chapters/01-foundations.md)。模型案例按完整小节号命名，如 [05-02-01-deepseek.md](chapters/05-02-01-deepseek.md) 对应 §5.2.1。附录用 `a-` 和 `r-`。改名时请同步更新目录、正文和术语表中的链接，以及 `content/questions/` 下的同名题库。

| 要修改的内容 | 对应文件 |
| --- | --- |
| 课程简介、篇章顺序、案例归属 | [contents.md](contents.md)，封面和全书目录共用 |
| 章节、模型案例与附录 | [chapters/](chapters/)，每页一份 Markdown，含[附录 A](chapters/a-labs.md) 和[附录 R](chapters/r-reference.md) |
| 术语和算子计算量 | [术语表](content/glossary.md) · [算子计算量表](content/operator-reference.md) |
| 插图、图注与许可 | [figures/](figures/) 存放直接引用的插图，[illustrations/](illustrations/) 存放插图资源和配置 |
| 实验脚本与数据 | [labs/](labs/) |
| 训练成本估算 | [Cost Model](tools/costmodel/README.md) 在 CPU 上模拟训练步时与显存峰值，回放跨卡依赖并估算优化收益。 |
| 课程架构与跨篇连线 | [封面交互图](lazyinfra/cover.py) · [README 架构图](figures/course-map.svg) |
| 构建、公式渲染与旧书签 | [构建入口](build.py) · [构建模块](lazyinfra/) · [旧链接映射](web/legacy-links.json) |
| 页面布局、样式与交互 | [页面模板](web/templates/) · [样式与脚本](web/assets/) |
| 向 AI 提问 | [应用与跳转方式](web/assets/ask-ai-providers.js) · [原文与上下文](web/assets/ask-ai-context.js) · [提问模板与交互](web/assets/ask-ai.js) |
| 预置问题 | [按文章单独维护](content/questions)，例如[第 11 章](content/questions/11-hardware.json)。文件与章节 Markdown 同名，以小节号分组。`text` 是可编辑的问题，`sources` 记录启发这道题的 PR 评审链接。根据正文补写的问题可省略 `sources`。构建时只将当前文章的问题和小节信息写入阅读页。 |
| 构建与发布 | [main 发布正式站点](.github/workflows/pages.yml) · [dev 生成预览包](.github/workflows/pages-preview.yml) |

<details>
<summary>如何在正文指定位置插入带编号的图？</summary>

以[第 17 章](chapters/17-pretraining.md)为例，将图片放到 `figures/`，在章节的目标段落后引用一次。

```markdown
[![预训练与持续预训练的流程](../figures/training-workflow.svg)](../figures/training-workflow.svg)
```

在[对应的插图配置](illustrations/pretraining.json)中填写章节、文件名、图注、来源和锚点，设置 `"placement": "markdown"` 和 `"directory": "figures"`。构建时会在引用位置生成编号插图。引用图片的来源与许可汇总在 [illustration-notices.txt](https://lazyagi.github.io/LazyInfra/illustration-notices.txt)。

[§5.1](chapters/05-model-variants.md) 的配图保留在 `illustrations/assets/`，Markdown 引用路径为 `../illustrations/assets/name.svg`（或 `.png`）。对应配置同样使用 `"placement": "markdown"`，资源目录采用默认值 `illustrations/assets`；图注、来源、图片锚点和编号仍由插图配置生成。

</details>
