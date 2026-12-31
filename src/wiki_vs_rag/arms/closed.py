"""闭卷：不给资料，直接问。看模型本来就记得多少。"""
from __future__ import annotations

from pathlib import Path

from ..answer import SHORT_RULES

SYSTEM = 'You answer questions from your own knowledge. ' + SHORT_RULES


class Closed:
    def answer(self, question: str, ctx) -> dict:
        msg = ctx.chat([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': question}], max_tokens=300)
        return {'text': msg.get('content') or '', 'seen': []}


def make(data_dir: Path, options: dict) -> Closed:
    return Closed()
