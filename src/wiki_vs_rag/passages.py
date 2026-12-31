"""原文段落的检索和显示，单次 RAG 和同预算 RAG 共用。

选项：k 是每次取几段（1 到 30），snippet_chars 是每段最多显示几个字，0 表示全文。
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from .search import Index

_build_lock = threading.Lock()


@cache
def _index(data_dir: Path) -> Index:
    texts = {}
    with (data_dir / 'corpus.jsonl').open(encoding='utf-8') as f:
        for line in f:
            p = json.loads(line)
            if p['ref'] in texts:
                raise ValueError(f"段落编号重复：{p['ref']}")
            texts[p['ref']] = p['title'] + '\n' + p['text']
    return Index(f'{data_dir.parent.name}/{data_dir.name}/passages', list(texts), list(texts.values()))


@dataclass(frozen=True)
class Passages:
    index: Index
    k: int
    snippet_chars: int

    def search(self, query: str, ctx) -> list[str]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Expected a non-empty query')
        return self.index.search(query, ctx, k=self.k)

    def get(self, ref: str) -> str:
        """标题加全文。"""
        if not isinstance(ref, str) or ref not in self.index.position:
            raise ValueError('Use a doc#chunk id from the search results.')
        return self.index.texts[self.index.position[ref]]

    def numbered(self, refs: list[str]) -> str:
        entries = []
        for i, ref in enumerate(refs, 1):
            title, _, body = self.get(ref).partition('\n')
            if self.snippet_chars and len(body) > self.snippet_chars:
                body = body[:self.snippet_chars] + '…'
            entries.append(f'[{i}] {ref} {title}\n{body}')
        return '\n\n'.join(entries)


def load(data_dir: Path, options: dict, *, default_k: int, default_snippet: int) -> Passages:
    k, snippet = options.get('k', default_k), options.get('snippet_chars', default_snippet)
    if type(k) is not int or not 1 <= k <= 30:  # 重排只看 30 个候选
        raise ValueError('k 要是 1 到 30 的整数')
    if type(snippet) is not int or snippet < 0:
        raise ValueError('snippet_chars 要是非负整数')
    with _build_lock:  # 只靠缓存的话，几个线程同时来会把同一批向量重复买几遍
        index = _index(data_dir.resolve())
    return Passages(index, k, snippet)
