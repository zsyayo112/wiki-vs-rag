"""四种方法共用的答案格式：最后一行写 "ANSWER: <短答案>"。"""
from __future__ import annotations

import re

SHORT_RULES = (
    'When you give your final answer, end with one line of the form "ANSWER: <answer>", where <answer> is as '
    'short as possible: just the entity, name, date, number or short phrase asked for, with no explanation, no '
    'citation marks and no full sentence. If the documents do not let you work it out, still give your best guess '
    'on the ANSWER line.'
)

_LINE = re.compile(r'^\s*\**\s*ANSWER\s*\**\s*[:：]\s*(.+?)\s*$', re.IGNORECASE | re.MULTILINE)


def has_answer_line(text: str | None) -> bool:
    return bool(_LINE.search(text or ''))


def final_answer(text: str | None) -> str:
    """取最后一个 ANSWER 行。没有的话，取最后一个非空行。"""
    text = text or ''
    found = _LINE.findall(text)
    if found:
        answer = found[-1]
    else:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        answer = lines[-1] if lines else ''
    answer = re.sub(r'\[\d+(?:\s*,\s*\d+)*\]', '', answer)
    return answer.strip().strip('*').strip().rstrip('.').strip()
