"""用一种方法答一批题，每题写一条记录。会花钱。

    python -m wiki_vs_rag.run --arm rag --run my-rag [--dataset musique/test] [--limit 20] [--option k=8]

记录写到 HOME/runs/<run>/<arm>.jsonl，格式和 results/records/ 一样，只是还没有得分；
补得分用 python results/recompute.py --score。中断后重跑同一条命令会接着做，只补没有记录或报错的题。
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import llm
from .answer import final_answer, has_answer_line
from .wiki.store import read_jsonl

ARMS = ('closed', 'rag', 'agentic_rag', 'wiki')


class Ctx:
    """一道题的全部模型调用都从这里走，用量才数得全。"""

    def __init__(self, run: str):
        self.run, self.usage = run, []

    def chat(self, messages, **kw):
        return llm.chat(messages, usage=self.usage, run=self.run, **kw)

    def embed(self, texts):
        return llm.embed(texts, usage=self.usage, run=self.run)

    def rerank(self, query, documents):
        return llm.rerank(query, documents, usage=self.usage, run=self.run)


def answer_one(arm, question: dict, run: str) -> dict:
    """只把问题文字交给方法，标准答案不传进去。一道题出错只记在它自己头上。"""
    ctx, started, error, got = Ctx(run), time.time(), None, {}
    try:
        got = arm.answer(question['question'], ctx)
    except llm.BudgetExceeded:
        raise
    except llm.ContentBlocked:
        error = 'content_inspection'
    except Exception as e:
        error = f'{type(e).__name__}: {e}'[:300]
    text = got.get('text', '')
    record = {'id': question['id'], 'prediction': final_answer(text), 'answer_line': has_answer_line(text), 'error': error,
              'yuan': round(sum(llm.price(u['model'], u['input'], u['output']) for u in ctx.usage), 7),
              'ms': int((time.time() - started) * 1000), 'seen': got.get('seen', [])}
    if 'steps' in got:
        record['steps'] = got['steps']
    record['calls'] = [[u['purpose'], u['input'], u['output'], u['cached'], u['ms']] for u in ctx.usage]
    return record


def parse_options(pairs: list[str]) -> dict:
    options = {}
    for pair in pairs:
        key, _, value = pair.partition('=')
        try:
            options[key] = json.loads(value)
        except ValueError:
            options[key] = value
    return options


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arm', required=True, choices=ARMS)
    p.add_argument('--run', required=True)
    p.add_argument('--dataset', default='musique/test')
    p.add_argument('--limit', type=int)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--option', action='append', default=[], help='key=value')
    a = p.parse_args()

    data_dir = llm.HOME / 'data' / a.dataset
    questions = read_jsonl(data_dir / 'questions.jsonl')[:a.limit]
    out = llm.HOME / 'runs' / a.run / f'{a.arm}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = [r for r in (read_jsonl(out) if out.exists() else []) if not r['error']]
    out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in kept), encoding='utf-8')
    done = {r['id'] for r in kept}
    todo = [q for q in questions if q['id'] not in done]
    arm = importlib.import_module(f'wiki_vs_rag.arms.{a.arm}').make(data_dir, parse_options(a.option))
    lock = threading.Lock()

    def one(question):
        record = answer_one(arm, question, a.run)
        with lock, out.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
        return record

    print(f'{a.run}：{len(todo)} 题待答，已有 {len(done)} 题；账本 {llm.spent():.2f} / {llm.BUDGET:.0f} 元', flush=True)
    yuan = errors = 0
    try:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for future in [pool.submit(one, q) for q in todo]:
                record = future.result()
                yuan, errors = yuan + record['yuan'], errors + (record['error'] is not None)
    except llm.BudgetExceeded as e:
        sys.exit(f'停下了：{e}')
    print(f'{a.run}：答了 {len(todo)} 题，{errors} 题报错，按标价 {yuan:.3f} 元', flush=True)


if __name__ == '__main__':
    main()
