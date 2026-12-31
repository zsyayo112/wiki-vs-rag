# 数据来源和许可证

## MuSiQue

- 论文：Trivedi、Balasubramanian、Khot、Sabharwal，*MuSiQue: Multihop Questions via Single-hop Question Composition*，TACL 10:539–554，2022。<https://aclanthology.org/2022.tacl-1.31/>
- 官方仓库：<https://github.com/StonyBrookNLP/musique>，许可证 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- 使用的文件：`musique_ans_v1.0_dev.jsonl`，从 Hugging Face 上的镜像 [voidful/MuSiQue](https://huggingface.co/datasets/voidful/MuSiQue) 下载，固定在提交 `a7d9f9adf6191604fc67cde318ee1a86fcf7babc`。镜像页面未注明许可证，以官方仓库为准。
- 原始文件的 SHA-256：`15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b`

仓库不包含 MuSiQue 的题目、标准答案和段落。`results/records/` 中来自该数据集的内容仅有题目编号；模型的回答和检索词可能带有人名、地名等短语。输出中与原文或题目连续重复 12 个词以上的部分，不影响判分的 7 处已替换为 `[omitted: repeats source text]`；另外 14 处为判分所需的回答，最长重复 13 个词，保留原样。

处理方式：`src/wiki_vs_rag/data.py` 取开发集第 1 到 500 题和第 501 到 550 题，对其自带的段落去重，按标题排序后重新编号，例如 `W0012#0`。重建后的文件应具有以下 SHA-256：

| 文件 | SHA-256 |
|---|---|
| `test/corpus.jsonl` | `e876dbd41faa3b49c419f5fc66a043f3d49a9ad6a6239aa22f65b8163a94bfbe` |
| `test/questions.jsonl` | `226e701db3831a9e8884780cce99914f19fe4585d6e3f79c4afb306dd48772fe` |
| `tune/corpus.jsonl` | `ba0b214b65656f825be21a26e9c280706fbd8590adf75db8942c2adf76c318e2` |
| `tune/questions.jsonl` | `3f37a338943a5eeed2ad8dda3143d9ff52a79bd5d315e0b88d45f74e77a67257` |

## 本项目的记录

`results/` 中的得分、费用、步骤和模型输出由本项目产生，与代码同样采用 Apache-2.0 许可。引用时请同时注明 MuSiQue。
