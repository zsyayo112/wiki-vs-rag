# README 中数字的出处

本文列出两份 README 中全部数字的出处。〔〕中的标记含义如下：**S** 为 `results/summary.json` 的字段，可以从逐题记录重新计算；**A** 为 `results/aggregates.json` 的字段，由未公开的记录汇总而来；**码** 为源代码中的设定；**文** 为论文或网页。一个〔〕对应其前面紧邻的若干个数，顺序相同。`tests/test_docs.py` 逐一核对 S 和 A。

## 主结果

| 数字 | 含义 |
|---|---|
| 500〔S integrity.questions〕 | 正式题数 |
| 0.181〔S pairs.wiki-rag.f1_diff〕，0.129 到 0.235〔S pairs.wiki-rag.ci95〕 | Wiki agent 减单次 RAG 的 F1，95% 区间 |
| 0.151〔S pairs.agentic_rag-rag.f1_diff〕，0.095 到 0.207〔S pairs.agentic_rag-rag.ci95〕 | 同预算 RAG 减单次 RAG |
| 0.030〔S pairs.wiki-agentic_rag.f1_diff〕，−0.002 到 0.063〔S pairs.wiki-agentic_rag.ci95〕 | Wiki agent 减同预算 RAG |
| 83%，64% 到 101%〔S share_of_gain.share；share_of_gain.ci95〕 | Wiki agent 的增益中，同预算 RAG 已取得的比例 |
| 163 / 61 / 276〔S pairs.wiki-rag.f1_better；pairs.wiki-rag.f1_worse；pairs.wiki-rag.f1_same〕 | Wiki agent 与单次 RAG 相比，更高 / 更低 / 相同的题数 |
| 144 / 62 / 294〔S pairs.agentic_rag-rag.f1_better；pairs.agentic_rag-rag.f1_worse；pairs.agentic_rag-rag.f1_same〕 | 同预算 RAG 与单次 RAG 相比 |
| 65 / 50 / 385〔S pairs.wiki-agentic_rag.f1_better；pairs.wiki-agentic_rag.f1_worse；pairs.wiki-agentic_rag.f1_same〕 | Wiki agent 与同预算 RAG 相比 |
| 43，35，p = 0.43〔S pairs.wiki-agentic_rag.em_wins；pairs.wiki-agentic_rag.em_losses；pairs.wiki-agentic_rag.mcnemar_p〕 | 同上，以 EM 计：仅 Wiki agent 答对、仅同预算 RAG 答对的题数，精确检验的 p 值 |
| 0.202，0.310，0.0003〔S main.closed.em；main.closed.f1；main.closed.yuan.mean〕 | 闭卷的 EM、F1、每题费用（元） |
| 0.438，0.539，0.0033〔S main.rag.em；main.rag.f1；main.rag.yuan.mean〕 | 单次 RAG |
| 0.590，0.689，0.0399〔S main.agentic_rag.em；main.agentic_rag.f1；main.agentic_rag.yuan.mean〕 | 同预算 RAG |
| 0.606，0.720，0.0422〔S main.wiki.em；main.wiki.f1；main.wiki.yuan.mean〕 | Wiki agent |
| 0.04，0.04〔S main.agentic_rag.yuan.mean；main.wiki.yuan.mean〕 | 两种智能体方法的每题费用，取两位小数 |
| 12，13〔S main.agentic_rag.yuan.mean / main.rag.yuan.mean；main.wiki.yuan.mean / main.rag.yuan.mean〕 | 两种智能体方法的费用与单次 RAG 之比 |
| 232，10,000，95%〔S integrity.groups；resamples；0.95〕 | 共用依据的题组数，重抽次数，区间的置信水平 |
| 0.047〔S pairs.wiki-agentic_rag.smallest_visible_diff〕 | 500 题能够可靠检出的最小差异 |

0.001 为 0.720 − 0.689 与 0.030 之间的取整误差。

## 分项结果

| 数字 | 含义 |
|---|---|
| 337，67.4%〔S budget.agentic_rag.forced.n；budget.agentic_rag.forced.share〕 | 同预算 RAG 达到上限的题数和占比 |
| 319，63.8%〔S budget.wiki.forced.n；budget.wiki.forced.share〕 | Wiki agent 达到上限的题数和占比 |
| 126〔S budget.subsets.neither.n〕，0.005〔S budget.subsets.neither.pairs.wiki-agentic_rag.f1_diff〕，−0.017 到 0.028〔S budget.subsets.neither.pairs.wiki-agentic_rag.ci95〕 | 双方均未达到上限的题数，Wiki agent 减同预算 RAG 的差值和区间 |
| 374〔S budget.subsets.either.n〕，0.039〔S budget.subsets.either.pairs.wiki-agentic_rag.f1_diff〕，−0.004 到 0.082〔S budget.subsets.either.pairs.wiki-agentic_rag.ci95〕 | 至少一方达到上限的题数，差值和区间同上 |
| 472，第 2 次〔S evidence.agentic_rag.complete；evidence.agentic_rag.lo.step.p50〕 | 同预算 RAG 获得全部依据的题数，对应的工具调用次数（中位数） |
| 7.2 到 7.3，80% 到 82%〔S evidence.agentic_rag.hi.calls_after.mean；evidence.agentic_rag.lo.calls_after.mean；evidence.agentic_rag.hi.share_spent_after；evidence.agentic_rag.lo.share_spent_after〕 | 此后平均继续调用的次数，此后的费用占比 |
| 341，第 4 次，62% 到 65%〔S evidence.wiki.complete；evidence.wiki.lo.step.p50；evidence.wiki.hi.share_spent_after；evidence.wiki.lo.share_spent_after〕 | Wiki agent 的相应数值 |
| 240〔A musique_runs.agentic_rag.options.snippet_chars〕 | 检索结果每段显示的字数 |
| 180，27%〔S evidence.agentic_rag_full_text.complete；evidence.agentic_rag_full_text.lo.saving_upper_bound_all〕 | 以读到全文为准，获得全部依据的题数，可节省费用的上限 |
| 9.66，85%〔S cost.agentic_rag.chat_calls；cost.agentic_rag.resent_share〕 | 同预算 RAG 平均每题调用模型的次数，输入中重新发送的比例 |
| 54%，43%〔S cost.agentic_rag.share.chat_in；cost.agentic_rag.share.rerank〕 | 同预算 RAG 的费用构成：模型输入，重排 |
| 49%，48%〔S cost.wiki.share.chat_in；cost.wiki.share.rerank〕 | Wiki agent 的费用构成：模型输入，重排 |
| 2，0.029〔S main.agentic_rag.errors；sensitivity.without_errors.f1_diff〕 | 被内容审核拦截的题数，剔除后的差值 |
| 19，0.172〔S sensitivity.no_answer_line.rag；sensitivity.without_cut_off_rag.wiki-rag.f1_diff〕 | 单次 RAG 未写到答案行的题数，剔除后 Wiki agent 与它的差值 |
| 119，6，0.001〔S first_report.compared；first_report.resampled_endpoints；first_report.resampled_largest_gap〕 | 与最初报告比对的结果：一致的数值个数，重抽样的区间端点个数，端点的最大差距 |

## 编译

| 数字 | 含义 |
|---|---|
| 7,029，7,342〔A wiki_build.passages；wiki_build.pages〕 | 原文段数，Wiki 页数 |
| 5.70，0.80，0.41〔A wiki_build.yuan；wiki_build.page_vectors_yuan；wiki_build.passage_vectors_yuan〕 | 编译、页面向量、原文向量的费用（元） |
| 3〔A wiki_build.skipped_passages〕 | 编译时跳过的段落 |

## 设定

| 数字 | 含义 |
|---|---|
| 12，15〔码 agent.py〕 | 两种智能体方法的上限：轮数，工具调用次数 |
| 8〔A musique_runs.rag.options.k〕 | 单次 RAG 取用的段数 |
| 300〔码 arms/rag.py〕 | 单次 RAG 的输出上限（token） |
| 2〔S integrity.by_hops〕 | 全部为两跳题，每题两段依据 |
| 0，1 | F1 的最低分和满分；差值为 0 表示没有差别；报错的题按 0 分计算 |
| 30〔码 data.py〕 | 下载的原始文件大小（MB） |
| 50〔A musique_runs；wiki_build〕 | 重新运行一次的标价：四种方法的总费用加编译和向量（元）；README 中的 60 为留有余量的上限，5 为代码中的默认值 |

## 引自其他来源

| 数字 | 出处 |
|---|---|
| 15 | 〔文 2605.25480 §4.4〕，Wiki agent 的工具调用上限 |
| 0.611，0.739 | 〔文 2605.25480 表 1〕，MuSiQue 上的 F1 |
| 0.669，0.601 | 〔文 2605.25480 表 3〕，分别为去掉 Wiki 结构和去掉多次查询。0.070 为 0.739 − 0.669 |
| 3，62 | 〔文 2612.35420 首页和摘要〕，2026-12-21 发布，比 2026-12-18 晚 3 天；多跳题数 |
| 13，24，94% | 〔文 2605.18490 摘要和引言〕 |
| 100，15,000，0.47，10 | 〔文 2612.02851 表 2〕，10 为满分 |
| 111，0.10，0.52 | 〔文 LangChain 博客〕 |
| 95% | 〔文 2606.21553 引言〕 |
