"""单次 RAG：用原问题检索一次，取 8 段，答一次。"""
from __future__ import annotations

from pathlib import Path

from ..answer import SHORT_RULES
from ..passages import Passages, load

SYSTEM = ('Answer the question using the numbered passages. Combine evidence across passages when needed. '
          'Prefer the exact wording from the evidence. Output only the ANSWER line.') + '\n' + SHORT_RULES


class Rag:
    def __init__(self, passages: Passages):
        self.passages = passages

    def answer(self, question: str, ctx) -> dict:
        refs = self.passages.search(question, ctx)
        msg = ctx.chat([{'role': 'system', 'content': SYSTEM},
                        {'role': 'user', 'content': f'{self.passages.numbered(refs)}\n\nQuestion: {question}'}],
                       max_tokens=300)
        return {'text': msg.get('content') or '', 'seen': refs}


def make(data_dir: Path, options: dict) -> Rag:
    return Rag(load(data_dir, options, default_k=8, default_snippet=2000))
