"""所有方法共用的一套检索：BM25 和向量各找一遍，按名次融合，再重排。

RAG 用它搜段落，Wiki 用它搜页面，这样谁也不会因为搜索引擎更好而占便宜。
向量存在 HOME/index/<名字>/，文字变了会自动重算。要用 numpy。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from . import llm

try:
    import numpy as np
except ImportError:  # 只有真正建索引、搜索时才需要
    np = None

_WORD = re.compile(r'[a-z0-9]+')
_CJK = re.compile(r'[㐀-鿿]+')
STOP = set('a an the of in on at to for and or is are was were be by with from as that this which who whom whose '
           'what when where how did does do it its his her their they he she has have had not'.split())


def tokens(text: str) -> list[str]:
    text = text.lower()
    out = [w for w in _WORD.findall(text) if w not in STOP]
    for run in _CJK.findall(text):
        out.extend(run)
        out.extend(run[i:i + 2] for i in range(len(run) - 1))
    return out


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths = []
        for i, text in enumerate(texts):
            counts = Counter(tokens(text))
            self.lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((i, tf))
        self.n = len(texts)
        self.avg = (sum(self.lengths) / self.n) if self.n else 1.0

    def search(self, query: str, top: int) -> list[int]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokens(query)):
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = math.log(1 + (self.n - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, tf in posting:
                norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                scores[i] += idf * tf * (self.k1 + 1) / norm
        return [i for i, _ in sorted(scores.items(), key=lambda x: -x[1])[:top]]


class Index:
    def __init__(self, name: str, ids: list[str], texts: list[str], *, workers: int = 8, rerank_chars: int = 1500):
        if len(ids) != len(texts):
            raise ValueError('ids 和 texts 不一样长')
        self.name, self.ids, self.texts, self.rerank_chars = name, ids, texts, rerank_chars
        self.position = {x: i for i, x in enumerate(ids)}
        self.bm25 = BM25(texts)
        self.vectors = self._vectors(workers)

    def _vectors(self, workers: int):
        folder = llm.HOME / 'index' / self.name
        digest = hashlib.sha256('\x1e'.join(f'{i}\x1f{t}' for i, t in zip(self.ids, self.texts)).encode()).hexdigest()
        meta, store = folder / 'meta.json', folder / 'vectors.npy'
        if meta.exists() and store.exists() and json.loads(meta.read_text(encoding='utf-8')).get('digest') == digest:
            return np.load(store)
        folder.mkdir(parents=True, exist_ok=True)
        parts = [self.texts[i:i + 10] for i in range(0, len(self.texts), 10)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            done = list(pool.map(lambda part: llm.embed([t[:6000] for t in part], run=f'index:{self.name}'), parts))
        matrix = np.array([v for part in done for v in part], dtype=np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9
        np.save(store, matrix)
        meta.write_text(json.dumps({'digest': digest, 'count': len(self.ids), 'model': llm.EMBED_MODEL,
                                    'dimensions': llm.EMBED_DIM}), encoding='utf-8')
        return matrix

    def search(self, query: str, ctx, *, k: int = 5, candidates: int = 30, fuse_top: int = 50) -> list[str]:
        """返回最相关的 k 个编号。"""
        q = np.array(ctx.embed([query])[0], dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-9
        dense = np.argsort(-(self.vectors @ q))[:fuse_top]
        fused: dict[int, float] = defaultdict(float)
        for ranking in (self.bm25.search(query, fuse_top), dense):
            for rank, i in enumerate(ranking):
                fused[int(i)] += 1 / (60 + rank)
        order = [i for i, _ in sorted(fused.items(), key=lambda x: -x[1])[:candidates]]
        ranked = ctx.rerank(query, [self.texts[i][:self.rerank_chars] for i in order])
        return [self.ids[order[j]] for j, _ in ranked[:k]]
