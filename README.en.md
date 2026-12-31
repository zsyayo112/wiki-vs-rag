# wiki-vs-rag: LLM Wiki and RAG compared under equal query limits

[![Report (Chinese)](https://img.shields.io/badge/Report-ModelScope-624aff?logo=modelscope)](https://modelscope.cn/posts/442655) [![Dataset](https://img.shields.io/badge/Dataset-ModelScope-624aff?logo=modelscope)](https://modelscope.cn/datasets/syzHal/wiki-vs-rag-runs) [![Notebook](https://img.shields.io/badge/Notebook-Jupyter-F37626?logo=jupyter&logoColor=white)](notebooks/wiki-vs-rag.ipynb)

**This repository compares an LLM Wiki with RAG over the original passages on 500 two-hop questions, giving both agents the same query limits, in order to separate the gain from compiling the documents from the gain from querying repeatedly.** It contains the code, per-question records and a script that recomputes every table offline and free of charge.

[中文（完整版）](README.md) · [Fact sheet (Chinese)](docs/facts.zh-CN.md) · [Source of each number (Chinese)](docs/claims.md)

## Summary

Retrieval-augmented generation (RAG) retrieves relevant passages and lets a model answer from them. An LLM Wiki first has a model compile the whole collection into linked pages, which an agent then browses. Compilation costs money up front and again whenever the documents change, so it matters where the benefit comes from. In [arXiv:2605.25480](https://arxiv.org/abs/2605.25480) the wiki clearly outperforms RAG on MuSiQue, but the wiki agent may call tools up to 15 times while RAG retrieves once; the two factors are not separated.

This project independently reproduces a simplified version with a different answer model and adds an agent that searches the original passages under the same limits ("same-budget RAG"). On the first 500 questions of the MuSiQue dev set, the wiki agent scores 0.181 F1 above one-shot RAG, and same-budget RAG already obtains about 83% of that gain. With equal limits the wiki agent is only 0.030 higher, with a 95% interval that includes zero. Both agents cost 12 to 13 times as much per question as one-shot RAG.

## Results

**Table 1. Scores and cost** (first 500 questions of the MuSiQue dev set, all 2-hop)

| Method | EM | F1 | Cost per question |
|---|---:|---:|---:|
| Closed book: no documents | 0.202 | 0.310 | ¥0.0003 |
| One-shot RAG: one search, 8 passages | 0.438 | 0.539 | ¥0.0033 |
| Same-budget RAG: agent over original passages | 0.590 | 0.689 | ¥0.0399 |
| Wiki agent: agent over compiled pages | 0.606 | 0.720 | ¥0.0422 |

Costs use list prices and cover queries only; they exclude the ¥5.70 for compiling the wiki, ¥0.80 for its page vectors and ¥0.41 for the passage vectors.

**Table 2. Paired differences in F1**

| Comparison | Difference | 95% interval | Higher / lower / equal |
|---|---:|---:|---:|
| Wiki agent − one-shot RAG | 0.181 | 0.129 to 0.235 | 163 / 61 / 276 |
| Same-budget RAG − one-shot RAG | 0.151 | 0.095 to 0.207 | 144 / 62 / 294 |
| Wiki agent − same-budget RAG | 0.030 | −0.002 to 0.063 | 65 / 50 / 385 |

![Top: F1 of the four methods, closed book 0.310, one-shot RAG 0.539, same-budget RAG agent 0.689, wiki agent 0.720. Bottom: three differences with 95% intervals; only wiki agent minus same-budget RAG includes zero](docs/figure.en.png)

**Figure 1. F1 of the four methods and the three paired differences with 95% intervals.** Differences are computed from unrounded scores; intervals resample 232 groups of questions that share evidence.

- **Most of the gain comes from querying repeatedly.** Same-budget RAG gains 0.151 over one-shot RAG, about 83% of the wiki agent's gain (interval 64% to 101%).
- **With equal limits there is no reliable difference.** 500 questions can only resolve differences above about 0.047, so this does not show that the two are equivalent.
- **Repeated querying is expensive.** Both agents cost about ¥0.04 per question.

## Method

All four methods share the answer model (qwen3.8-flash, temperature 0), and the three that retrieve share the search stack. Both agents share one loop with the same limits, 12 turns and 15 tool calls; when either is reached the agent must answer at once. The analyses below were added after seeing the main results.

- **Query limits.** Same-budget RAG used up its limit on 337 questions and the wiki agent on 319, usually the 12 turns. On the 126 questions where neither did, the wiki agent is ahead by 0.005 (interval −0.017 to 0.028); on the other 374 it is ahead by 0.039 (−0.004 to 0.082). This split is post hoc and does not replace a run with a higher limit, which was not done.
- **When the evidence appears.** For same-budget RAG, both gold passages had appeared in search results on 472 questions, by the 2nd call at the median; 80% to 82% of the cost of those questions was spent afterwards. This looks back with the gold labels, so it is an upper bound on possible savings. If a passage counts only once its full text was shown, at most 27% could be saved.

## Related work

This is a replication with an added control, not a new method. The paper states that the wiki had "a larger query-time tool-call budget", and its ablation "w/o Wiki Structure" is already a close control: the same agent framework over plain chunks scores 0.669 on MuSiQue, against 0.739 with the wiki. That gap, 0.070, points the same way as ours but lies slightly above our interval. The answer model, the wiki and the tools all differ, and we did not test which of these matters.

[arXiv:2612.35420](https://arxiv.org/abs/2612.35420) changed only the documents under one agent and found no significant difference in recall on 62 multi-hop questions. [LangChain](https://www.langchain.com/blog/building-agent-memory-openwiki-graphs) reports the opposite on 111 cross-referencing documents, where a wiki raised accuracy from 0.10 to 0.52. The [Chinese README](README.md#相关工作) covers more.

## Limitations

- **Internal validity.** The two agents differ in tools, prompts and excerpt length, so the comparison is between two complete systems.
- **External validity.** Only 2-hop questions and one answer model were tested, and the wiki is a simplified version without the paper's Error Book. MuSiQue passages are short; with longer documents the cost of the two agents may compare differently, which these data cannot show.
- **Construct validity.** Costs use list prices without cache discounts.
- **Statistical validity.** Each question was run once, so variation between runs was not measured.

## Reproduction

```bash
python3 results/recompute.py   # every table from per-question records, under half a minute
python3 -m unittest            # tests, a few seconds
```

Both use only the standard library, with no network access or keys; one test is skipped without numpy. The records hold question ids, model outputs, scores, costs and passage ids, but no MuSiQue questions or passages. To rebuild those from the public source and check the scoring as well:

```bash
PYTHONPATH=src python3 -m wiki_vs_rag.data
python3 results/recompute.py --data lab/data/musique
```

`python3 results/flat_tables.py OUTDIR` splits the records into four CSV files with one row per answer, tool call, API call and tuning question. The Chinese README explains how to rerun the four methods, which costs money.

## Licence

Code and documents: [Apache-2.0](LICENSE). MuSiQue: CC BY 4.0; no questions or passages are included. See [DATA_LICENSES.md](DATA_LICENSES.md). All figures are computed from the records by script.
