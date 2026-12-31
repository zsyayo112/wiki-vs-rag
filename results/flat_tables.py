#!/usr/bin/env python3
"""把 records/ 里的逐题记录拆成四张平铺的 CSV，方便用表格工具看，也是魔搭数据集里的那几张表。

    python results/flat_tables.py 输出目录

只用标准库。只换格式，不改内容。字段说明见数据集的 README。
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from recompute import AGENTS, ARMS, cost, is_chat, stop_reason  # noqa: E402

ANSWERS = ['arm', 'id', 'group', 'prediction', 'answer_line', 'error', 'em', 'f1', 'recall', 'yuan', 'ms', 'stop',
           'tool_calls', 'chat_calls', 'evidence_first', 'evidence_last', 'evidence_full_first', 'evidence_full_last', 'seen']
STEPS = ['arm', 'id', 'step', 'tool', 'input', 'chars', 'refs', 'skipped']
CALLS = ['arm', 'id', 'call', 'kind', 'input_tokens', 'output_tokens', 'cached_tokens', 'ms', 'yuan']
TUNE = ['arm', 'id', 'prediction', 'error', 'em', 'f1', 'yuan', 'forced']


def flag(value):
    return int(bool(value))


def tool_input(args):
    """每个工具都只有一个参数：搜索词、页名或段落编号。模型写错参数时原样留下 JSON。"""
    if isinstance(args, dict) and len(args) == 1:
        return str(next(iter(args.values())))
    return json.dumps(args, ensure_ascii=False)


def tables(records):
    answers, steps, calls = [], [], []
    for arm in ARMS:
        for line in (records / f'{arm}.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            first, last = r.get('evidence') or ('', '')
            full_first, full_last = r.get('evidence_full') or ('', '')
            answers.append([arm, r['id'], r['group'], r['prediction'], flag(r['answer_line']), r['error'] or '', r['em'], r['f1'],
                            r['recall'], r['yuan'], r['ms'], stop_reason(r) if arm in AGENTS else '',
                            len(r.get('steps', [])), sum(map(is_chat, r['calls'])), first, last, full_first, full_last,
                            ' '.join(r['seen'])])
            for i, s in enumerate(r.get('steps', []), 1):
                steps.append([arm, r['id'], i, s['tool'], tool_input(s['args']), s['chars'], ' '.join(s.get('refs', [])),
                              flag(s.get('skipped'))])
            for i, c in enumerate(r['calls'], 1):
                calls.append([arm, r['id'], i, *c, round(cost(c), 9)])
    tune = []
    for line in (records / 'tune.jsonl').read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        tune.append([r['arm'], r['id'], r['prediction'], r['error'] or '', r['em'], r['f1'], r['yuan'], flag(r['forced'])])
    return {'answers': (ANSWERS, answers), 'steps': (STEPS, steps), 'calls': (CALLS, calls), 'tune': (TUNE, tune)}


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, (head, rows) in tables(HERE / 'records').items():
        with open(out / f'{name}.csv', 'w', encoding='utf-8', newline='') as f:
            csv.writer(f, lineterminator='\n').writerows([head, *rows])
        print(f'{name}.csv  {len(rows)} 行')
