# 事实清单：相同查询上限下的 LLM Wiki 与 RAG

本文列出这个项目的全部数字及其出处，供核对和引用。数字后面的〔〕注明出处：

- **S**：`results/summary.json` 中的字段，可以用 `python3 results/recompute.py` 从逐题记录重新计算。
- **A**：`results/aggregates.json` 中的字段，由没有公开的运行日志汇总而来，外部无法重新计算。
- **码**：源代码中的设定。**文**：论文或网页，链接见「相关工作」一节。

一个〔〕对应它前面紧邻的几个数，顺序相同。字段之间的除号和减号表示由字段现算。

## 术语

- **RAG**：先从资料中检索相关原文，再由大模型据此作答。
- **智能体（agent）**：能够自行决定下一步检索什么、打开什么以及何时停止的程序。
- **LLM Wiki**：先由大模型将全部资料编译为互相链接的词条页面，每条事实注明出处，之后在这些页面中查询。
- **依据**：数据集标注的、回答一道题所需的两段原文。
- **两跳题**：需要先得到一个中间答案，才能查到最终答案的题，例如「某部电影的导演出生在哪里」。
- **F1、EM**：F1 衡量答案与标准答案词语的重合程度，满分为 1；EM 是答案与标准答案完全一致的比例。
- **重排**：初步检索得到一批结果后，再用专门的模型按相关程度排序。
- **95% 区间**：反复重抽题目得到的差值范围；区间包含 0，表示不能确定哪一种方法更优。

## 前提

- 个人研究项目，实验于 2026 年 12 月 18 日运行〔A musique_runs.wiki.started_utc〕。使用公开题集 MuSiQue，代码和逐题记录都在本仓库中。
- 本项目没有提出新方法，而是独立复现一篇论文的简化版，补充查询上限相同的对照，并分解费用。

## 问题背景

- 场景：对一批资料进行问答。答案位于一份资料中时，检索一次即可；答案需要综合多份资料时，检索一次往往不足。
- 在 MuSiQue 的 500 题中〔S integrity.questions〕，仅检索一次即可获得两段依据的占 51.0%〔S main.rag.all_found〕。
- 2026 年的一篇论文主张先编译 LLM Wiki，再由智能体查询。论文（arXiv:2605.25480）报告它在 MuSiQue 上的 F1 为 0.739，单次检索的 RAG 为 0.611〔文 2605.25480 表 1〕。
- 编译 Wiki 需要一次性费用：7,029 段原文编译为 7,342 页，编译费用 5.70 元，页面向量 0.80 元〔A wiki_build.passages；wiki_build.pages；wiki_build.yuan；wiki_build.page_vectors_yuan〕；直接为原文建立向量仅需 0.41 元〔A wiki_build.passage_vectors_yuan〕。资料更新后需要重新编译，流程也需要维护，这两项没有测量。
- 待回答的问题：应当先编译 Wiki，还是先使现有的 RAG 支持多次查询。论文的主要比较不能回答这一问题，因为其中的 Wiki 最多可以调用 15 次工具，RAG 仅检索一次〔文 2605.25480 §4.4〕，两个因素没有分离。
- 本项目的回答：在两跳题上，应当先使 RAG 支持多次查询，不编译 Wiki 即可获得大部分增益。MuSiQue 的段落较短；原文更长时二者的费用关系可能改变，现有数据不能回答这一问题。

## 实验内容

共用部分：

- 答题模型为 qwen3.8-flash，温度 0，关闭思考；编译 Wiki 使用同一个模型〔码 llm.py〕。
- 检索方法：关键词检索（BM25）和向量检索（text-embedding-v4）各取 50 个结果，按名次合并后取前 30 个，再用 qwen3.7-text-rerank 重排〔码 search.py〕。检索原文和检索 Wiki 页面使用同一套程序。

四种方法：

1. **闭卷**：仅提供问题，调用一次模型，用以衡量模型自身的知识。
2. **单次 RAG**：用原问题检索一次原文，取 8 段，每段最多 2,000 字〔A musique_runs.rag.options.k；musique_runs.rag.options.snippet_chars〕，与问题一起交给模型，作答一次。
3. **同预算 RAG**（预算指查询上限）：智能体有两个工具。「搜索」每次返回 5 段，每段先给出 240 字的摘录〔A musique_runs.agentic_rag.options.k；musique_runs.agentic_rag.options.snippet_chars〕；「打开段落」给出全文。检索什么、打开哪一段以及何时停止均由智能体决定。
4. **Wiki agent**：先编译，再查询。它有三个工具：「搜页面」每次最多返回 8 页，每页只有一句预览；「打开页面」显示该页的事实、出处和链接；「打开原文」用于核对出处〔码 arms/wiki.py〕。

- 后两种方法使用同一段循环程序，最多 12 轮、15 次工具调用〔码 agent.py〕，先达到任一项即停止查询并立即作答。模型在一轮中可以同时调用多个工具。
- Wiki 分三步编译〔码 wiki/compile.py〕：
  1. 由模型分批抽取页面、事实、出处和链接，再补充遗漏的段落。
  2. 合并同名或同别名的页面，标出互相矛盾的事实，不改动事实的原文。
  3. 为多次被链接却没有页面的名称单独建页，再补充双向链接。
- 每条事实都要注明出处段落的编号，编号不符的予以删除，最后得到 39,389 条事实、21,856 个链接〔A wiki_build.facts；wiki_build.links〕。
- 每次调用均记录 token、费用和耗时，智能体每一步的查询内容也全部记录。文中的得分和费用由这些记录重新计算。

## 主要发现

### 1. 论文主要比较中的差距包含两个因素

- 问题：Wiki agent 比单次 RAG 高 0.181〔S pairs.wiki-rag.f1_diff〕，但资料形式和查询次数同时变化，无法判断增益来自哪一项。
- 方法：增加一组可以多次查询原文的智能体，循环程序和上限与 Wiki agent 相同。
- 结果：
  - 单次 RAG 为 0.539，同预算 RAG 为 0.689，Wiki agent 为 0.720〔S main.rag.f1；main.agentic_rag.f1；main.wiki.f1〕。
  - 仅靠多次查询即提高 0.151〔S pairs.agentic_rag-rag.f1_diff〕。Wiki 在此基础上再提高 0.030〔S pairs.wiki-agentic_rag.f1_diff〕，95% 区间为 −0.002 到 0.063〔S pairs.wiki-agentic_rag.ci95〕，包含 0。
  - Wiki agent 相对单次 RAG 的增益中，约 83% 无需编译 Wiki 即可获得，区间为 64% 到 101%〔S share_of_gain.share；share_of_gain.ci95〕。

### 2. 多数题达到查询上限，不能排除其影响结论

- 问题：调用模型次数的中位数，同预算 RAG 为 13 次，Wiki agent 为 12 次〔S main.agentic_rag.chat_calls.p50；main.wiki.chat_calls.p50〕，均接近上限，而题目全部为两跳题。
- 方法：将每题归入「自行作答」或「达到上限后作答」，分别计算得分。该分析在获知结果之后增加。
- 结果：
  - 达到上限的题，同预算 RAG 有 337 题，占 67.4%〔S budget.agentic_rag.forced.n；budget.agentic_rag.forced.share〕；Wiki agent 有 319 题，占 63.8%〔S budget.wiki.forced.n；budget.wiki.forced.share〕。
  - 先达到的多为轮数上限：同预算 RAG 有 288 题先达到 12 轮，49 题先达到 15 次调用〔S budget.agentic_rag.turn_limit.n；12；budget.agentic_rag.call_limit.n；15〕；Wiki agent 相应为 233 题和 86 题〔S budget.wiki.turn_limit.n；budget.wiki.call_limit.n〕。
  - 自行作答的题 F1 明显更高：同预算 RAG 为 0.906 对 0.590〔S budget.agentic_rag.answered.f1；budget.agentic_rag.forced.f1〕，Wiki agent 为 0.890 对 0.623〔S budget.wiki.answered.f1；budget.wiki.forced.f1〕。较难的题本身更容易达到上限，因此不能认为得分较低由上限造成。
  - 两种智能体方法均未达到上限的有 126 题〔S budget.subsets.neither.n〕，Wiki agent 仅高 0.005，区间为 −0.017 到 0.028〔S budget.subsets.neither.pairs.wiki-agentic_rag.f1_diff；budget.subsets.neither.pairs.wiki-agentic_rag.ci95〕，包含 0。
  - 至少一方达到上限的有 374 题〔S budget.subsets.either.n〕，Wiki agent 高 0.039，区间为 −0.004 到 0.082〔S budget.subsets.either.pairs.wiki-agentic_rag.f1_diff；budget.subsets.either.pairs.wiki-agentic_rag.ci95〕，同样包含 0。
- 是否达到上限在运行之后才能确定，按此分组不能代替放宽上限的实验；放宽上限后的结果没有测量。

### 3. 依据多在前几次调用中出现，智能体没有及时停止

- 问题：每题的费用多产生于后几轮，需要判断这些查询是否必要。
- 方法：借助标注的依据回溯，确定两段依据在第几次调用时均已出现。运行时未保存同预算 RAG 每次检索到的段落，仅保存了返回结果的字数，因此由字数反推每一步新出现的段落。该项为获知结果之后增加的探索性分析。
- 结果：
  - 同预算 RAG 有 472 题的两段依据均曾在检索结果中出现〔S evidence.agentic_rag.complete〕，其中 442 题能够推出准确次数〔S evidence.agentic_rag.exact_step〕，其余仅能给出范围。
  - 获得全部依据的中位数为第 2 次调用〔S evidence.agentic_rag.lo.step.p50〕。此后平均继续调用 7.2 到 7.3 次，这些题 80% 到 82% 的费用产生于依据齐全之后〔S evidence.agentic_rag.hi.calls_after.mean；evidence.agentic_rag.lo.calls_after.mean；evidence.agentic_rag.hi.share_spent_after；evidence.agentic_rag.lo.share_spent_after〕。
  - Wiki agent 有 341 题获得全部依据，中位数为第 4 次〔S evidence.wiki.complete；evidence.wiki.lo.step.p50〕，此后平均继续调用 5.8 次，62% 到 65% 的费用产生于依据齐全之后〔S evidence.wiki.lo.calls_after.mean；evidence.wiki.hi.share_spent_after；evidence.wiki.lo.share_spent_after〕。
  - 同预算 RAG 达到上限的 337 题中，有 320 题在达到上限之前已获得两段依据〔S budget.agentic_rag.forced.n；budget.agentic_rag.forced.had_all_evidence〕。
  - 假设获得全部依据后立即停止并作答，同预算 RAG 平均每题至少需要 0.0090 到 0.0096 元〔S evidence.agentic_rag.lo.floor_yuan_all；evidence.agentic_rag.hi.floor_yuan_all〕，实际为 0.0399 元〔S main.agentic_rag.yuan.mean〕。
- 解读：该数值仅为可节省费用的上限，没有实现。智能体在运行时并不知道依据已经齐全，提前停止也可能改变答案。检索结果仅显示每段的前 240 个字〔A musique_runs.agentic_rag.options.snippet_chars〕；若以读到全文为准，则仅有 180 题获得全部依据，全部题目合计最多节省 27%〔S evidence.agentic_rag_full_text.complete；evidence.agentic_rag_full_text.lo.saving_upper_bound_all〕。

### 4. 每增加一步查询，均须重新发送此前的内容

- 问题：两种智能体方法每题的费用为 0.0399 元和 0.0422 元，单次 RAG 仅为 0.0033 元〔S main.agentic_rag.yuan.mean；main.wiki.yuan.mean；main.rag.yuan.mean〕，分别为后者的 12 倍和 13 倍〔S main.agentic_rag.yuan.mean / main.rag.yuan.mean；main.wiki.yuan.mean / main.rag.yuan.mean〕。需要确定费用的构成。
- 方法：按每次调用记录的 token 分项计算。
- 结果：
  - 同预算 RAG 平均每题调用模型 9.66 次，累计输入 27,033 个 token，而最后一次仅有 4,123 个〔S cost.agentic_rag.chat_calls；cost.agentic_rag.chat_in_tokens；cost.agentic_rag.last_in_tokens〕，即 85% 的输入为重新发送的内容〔S cost.agentic_rag.resent_share〕。Wiki agent 平均调用 9.63 次，重新发送的内容同样占 85%〔S cost.wiki.chat_calls；cost.wiki.resent_share〕。
  - 另一项主要费用为重排，每次检索均须执行一次。同预算 RAG 的费用中，模型输入占 54%，重排占 43%，模型输出占 2%〔S cost.agentic_rag.share.chat_in；cost.agentic_rag.share.rerank；cost.agentic_rag.share.chat_out〕；Wiki agent 相应为 49%、48% 和 2%〔S cost.wiki.share.chat_in；cost.wiki.share.rerank；cost.wiki.share.chat_out〕。
  - 平均每题检索 8.09 次和 6.24 次〔S cost.agentic_rag.searches；cost.wiki.searches〕。
  - 输入中有 57% 和 58% 命中平台的缓存〔S cost.agentic_rag.cached_share；cost.wiki.cached_share〕。命中部分按标价的 20% 估算，每题降至 0.0302 元和 0.0325 元〔S cost.agentic_rag.yuan_if_cached；cost.wiki.yuan_if_cached〕。该数值为估算，不是账单。

### 5. 调参题会高估差异

- 方法：开发集第 501 到 550 题仅用于调参；前 500 题〔码 data.py〕在各方法确定之后仅运行一次。
- 结果：在 50 道调参题上，Wiki agent 的 EM 比同预算 RAG 高 6 个百分点（0.80 对 0.74）〔S tune.wiki.n；tune.wiki.em * 100 - tune.agentic_rag.em * 100；tune.wiki.em；tune.agentic_rag.em〕；在 500 道正式题上仅高 1.6 个百分点（0.606 对 0.590）〔S main.wiki.n；main.wiki.em * 100 - main.agentic_rag.em * 100；main.wiki.em；main.agentic_rag.em〕。

### 6. 复核最初的报告，修正四处表述

- 方法：另行编写一个仅使用标准库的脚本，从逐题记录重新计算；再从公开来源重建题目，重新评分。
- 结果：最初报告的 119 个数〔S first_report.compared〕全部一致；另有 6 个重抽样得到的区间端点因随机数不同，最多相差 0.0010〔S first_report.resampled_endpoints；first_report.resampled_largest_gap〕。
- 数值没有错误，需要修正的是表述：
  1. 原文称论文缺少上限相同的对照。实际上，论文的消融实验中有一组接近的对照。
  2. 原文没有说明约三分之二的题达到了上限，也没有说明先达到的多为 12 轮，而不是 15 次调用。
  3. 原文按题重抽，区间为 0.136 到 0.226〔S pairs.wiki-rag.ci95_by_question〕。许多题共用依据，按 232 组重抽后，区间为 0.129 到 0.235〔S integrity.groups；pairs.wiki-rag.ci95〕。
  4. 原文写作「高 0.031」，是两次四舍五入的结果，准确值取三位为 0.030〔S pairs.wiki-agentic_rag.f1_diff〕。

## 评测数据

条件：

- 题目：MuSiQue-Ans 1.0 版开发集，按文件顺序取前 500 题，全部是跳数为 2 的两跳题〔S integrity.by_hops.2hop；2〕。资料是这些题自带段落的并集，共 7,029 段〔A wiki_build.passages〕。
- 评分：EM 和 F1，按 SQuAD 的方法规范化（转为小写、去除标点和冠词）。
- 比较：在同一批题上成对比较。共用依据的题归为一组，共 232 组，整组重抽 10,000 次得到 95% 区间〔S integrity.groups；resamples；0.95〕。EM 使用 McNemar 精确检验。
- 事先确定的内容：题目的划分、四种方法、EM 和 F1、成对检验、正式题仅运行一次。复核时增加的内容：按组重抽、按是否达到上限分组、获得全部依据之后的分析。

四种方法的得分与费用：

| 方法 | EM | F1 | 每题费用（元） | 出处 |
|---|---:|---:|---:|---|
| 闭卷 | 0.202 | 0.310 | 0.0003 | 〔S main.closed.em；main.closed.f1；main.closed.yuan.mean〕 |
| 单次 RAG | 0.438 | 0.539 | 0.0033 | 〔S main.rag.em；main.rag.f1；main.rag.yuan.mean〕 |
| 同预算 RAG | 0.590 | 0.689 | 0.0399 | 〔S main.agentic_rag.em；main.agentic_rag.f1；main.agentic_rag.yuan.mean〕 |
| Wiki agent | 0.606 | 0.720 | 0.0422 | 〔S main.wiki.em；main.wiki.f1；main.wiki.yuan.mean〕 |

成对比较（左减右，各 500 题）：

| 比较 | F1 差 | 95% 区间 | 更高 / 更低 / 相同 | 更低的比例 | EM 胜 / 负 | p | 出处 |
|---|---:|---:|---:|---:|---:|---:|---|
| Wiki agent − 单次 RAG | 0.181 | 0.129 到 0.235 | 163 / 61 / 276 | 12.2% | 127 / 43 | < 0.001 | 〔S pairs.wiki-rag.f1_diff；pairs.wiki-rag.ci95；pairs.wiki-rag.f1_better；pairs.wiki-rag.f1_worse；pairs.wiki-rag.f1_same；pairs.wiki-rag.worse_share；pairs.wiki-rag.em_wins；pairs.wiki-rag.em_losses；pairs.wiki-rag.mcnemar_p〕 |
| 同预算 RAG − 单次 RAG | 0.151 | 0.095 到 0.207 | 144 / 62 / 294 | 12.4% | 113 / 37 | < 0.001 | 〔S pairs.agentic_rag-rag.f1_diff；pairs.agentic_rag-rag.ci95；pairs.agentic_rag-rag.f1_better；pairs.agentic_rag-rag.f1_worse；pairs.agentic_rag-rag.f1_same；pairs.agentic_rag-rag.worse_share；pairs.agentic_rag-rag.em_wins；pairs.agentic_rag-rag.em_losses；pairs.agentic_rag-rag.mcnemar_p〕 |
| Wiki agent − 同预算 RAG | 0.030 | −0.002 到 0.063 | 65 / 50 / 385 | 10.0% | 43 / 35 | 0.43 | 〔S pairs.wiki-agentic_rag.f1_diff；pairs.wiki-agentic_rag.ci95；pairs.wiki-agentic_rag.f1_better；pairs.wiki-agentic_rag.f1_worse；pairs.wiki-agentic_rag.f1_same；pairs.wiki-agentic_rag.worse_share；pairs.wiki-agentic_rag.em_wins；pairs.wiki-agentic_rag.em_losses；pairs.wiki-agentic_rag.mcnemar_p〕 |

- 差值由未取整的得分计算，因此 0.030 与 0.720 − 0.689 相差 0.001。
- 500 题能够可靠检出的最小差异约为 0.047〔S pairs.wiki-agentic_rag.smallest_visible_diff〕。因此最后一行只能表述为「未观察到可靠的差别」，不能说明二者等效。
- 采用其他处理方式时，结论不变：
  - 平台的内容审核拦截了同预算 RAG 的 2 题，按 0 分计算〔S main.agentic_rag.errors；0〕。剔除这 2 题后，差值为 0.029，区间为 −0.004 到 0.062〔S sensitivity.without_errors.f1_diff；sensitivity.without_errors.ci95〕；将其视为全部正确，差值为 0.026，区间为 −0.006 到 0.060〔S sensitivity.errors_counted_right.f1_diff；sensitivity.errors_counted_right.ci95〕。
  - 单次 RAG 的输出上限较低，有 19 题未写到答案行〔S sensitivity.no_answer_line.rag〕。剔除这些题后，Wiki agent 比单次 RAG 高 0.172，同预算 RAG 比单次 RAG 高 0.140〔S sensitivity.without_cut_off_rag.wiki-rag.f1_diff；sensitivity.without_cut_off_rag.agentic_rag-rag.f1_diff〕。

## 可以延伸的工作

以下内容均未进行：

- 为自有资料选择方案：依次运行单次 RAG 和同预算 RAG，最后再编译 Wiki，观察第二步已经弥补多少差距。按相同格式准备段落和题目，即可使用同一套代码。
- 为智能体增加停止判断。依据多在较早的调用中出现，但可节省的费用仅有上限估计，没有实测。
- 比较其他智能体方法：为双方设定相同的上限，报告达到上限的题数，再按共用依据的题组重抽。该比较方法不依赖 Wiki。
- 改用 3 跳和 4 跳的题，检验 Wiki 的链接是否更有价值；改用更长的原文，检验二者的费用关系。

## 相关工作

- 原论文 [arXiv:2605.25480](https://arxiv.org/abs/2605.25480) 在实现细节中说明了预算不同，原句为「LLM-Wiki uses a larger query-time tool-call budget」。
- 其消融实验中已有一组接近的对照：「w/o Wiki Structure」移除编译后的 Wiki，保留同一个智能体框架和答题模型，改为检索原文切块。MuSiQue 上的 F1 由 0.739 降至 0.669，即 Wiki 的作用为 0.070〔文 2605.25480 表 3〕。方向与本项目一致，但大于本项目的 0.030，也略高于本项目区间的上限 0.063〔S pairs.wiki-agentic_rag.f1_diff；pairs.wiki-agentic_rag.ci95.1〕。二者的答题模型（论文使用 GLM-5.1）、Wiki 的编译方法和检索原文的工具均不相同，差异的具体来源没有逐一检验。论文没有给出区间。
- 仅编译而不多次查询，在论文中没有带来提升：F1 由 0.739 降至 0.601〔文 2605.25480 表 3〕，不高于单次检索的 0.611〔文 2605.25480 表 1〕。
- [arXiv:2612.35420](https://arxiv.org/abs/2612.35420) 发布于 2026 年 12 月 21 日，比本项目的实验晚 3 天。该研究让同一个智能体仅更换资料，在 62 道多跳题上未观察到二者的召回率存在统计差异，方向与本项目一致。检索 Wiki 所用的 token 约少一半，但编译费用的增长快于资料规模〔文 2612.35420 摘要〕。
- [arXiv:2605.18490](https://arxiv.org/abs/2605.18490) 使用 13 个问题和 24 篇论文。使 RAG 先拆分问题再检索，可以弥补与 Wiki 之间约 94% 的差距；仅计主评审时为 88%〔文 2605.18490 引言〕。
- [arXiv:2612.02851](https://arxiv.org/abs/2612.02851) 使用一门课程的 100 个问题，双方均限 15,000 个 token。在跨主题的问题上，Wiki 高 0.47 分（10 分制），区间为 0.24 到 0.73；在单一主题的问题上，未观察到差别〔文 2612.02851 表 2〕。
- [LangChain 的测试](https://www.langchain.com/blog/building-agent-memory-openwiki-graphs)方向相反：在 111 份互相引用的合成保险文档上，对于需要沿引用查找的 50 题，Wiki 使正确率由 0.10 提高到 0.52〔文 LangChain 博客〕。该测试的对照使用关键词检索。

## 局限

- 仅包含两跳题，因为开发集的前 500 题恰好均为两跳题。
- 仅使用一个答题模型，每题仅运行一次，没有测量重复运行的波动。
- 两种智能体方法的工具、提示词和摘录长度均不相同，比较对象为两套完整的方法，差异不能归因于单一组件。
- 本项目的 Wiki 为简化版，没有论文中的 Error Book（记录并修复编译错误）和目录索引。
- MuSiQue 的段落较短，没有原文更长时的费用数据。
- 费用按标价计算，未扣除缓存折扣。
- 四种方法运行时的平均并行题数不同（8.1、6.0、7.9、11.8 题）〔A musique_runs.closed.average_parallel_questions；musique_runs.rag.average_parallel_questions；musique_runs.agentic_rag.average_parallel_questions；musique_runs.wiki.average_parallel_questions〕，耗时不能相互比较。
- 两种智能体方法判断依据是否齐全的算法不同：同预算 RAG 依据检索结果中出现过的段落，Wiki agent 依据打开过的页面所引用的段落，二者的数字不能横向比较。
- 编译时有 3 段原文被内容审核跳过〔A wiki_build.skipped_passages〕。
- 公开仓库中的代码经过整理，整理之后未再付费运行，仅以模拟的模型核对发出的请求与原代码逐字相同。

## 复现命令

```bash
python3 results/recompute.py   # 从逐题记录重新计算全部表格，半分钟以内，不需要密钥
python3 -m unittest            # 测试，几秒
```

## 图

![四种方法的 F1，以及三组差值和 95% 区间。只有 Wiki agent 减同预算 RAG 的区间包含 0](figure.png)

矢量版为 [figure.svg](figure.svg)，由 [make_figure.py](make_figure.py) 根据 `results/summary.json` 绘制。

## 引用时请注意

- Wiki agent 比同预算 RAG 高 0.030〔S pairs.wiki-agentic_rag.f1_diff〕，但区间包含 0。请表述为「未观察到可靠的差别」，不宜表述为「效果相同」，因为这批题无法检出更小的差异。
- 请勿引申为「Wiki 没有价值」。本项目的结果仅说明在两跳题上，大部分增益不依赖 Wiki。
- 论文的消融实验中已有一组接近的对照，即移除 Wiki、保留同一个智能体框架。引用本项目的结果时，请一并说明。
- 可节省的费用为上限估计，没有实现。
- 上限有两条，12 轮和 15 次工具调用〔码 agent.py〕，以先达到的为准；达到上限的题多为先达到 12 轮。
