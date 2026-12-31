"""从公开来源重建题目和段落。只用标准库，下载约 30 MB，下载后核对 SHA-256。

    python -m wiki_vs_rag.data            # 写到 HOME/data/musique/{test,tune}/

MuSiQue-Ans v1.0 开发集按文件顺序，前 500 题是正式题，第 501 到 550 题是调参题。
段落是这些题自带段落的并集，编号形如 W0012#0：标题排序后的序号，加同标题下的第几段。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

from . import llm

URL = ('https://huggingface.co/datasets/voidful/MuSiQue/resolve/'
       'a7d9f9adf6191604fc67cde318ee1a86fcf7babc/musique_ans_v1.0_dev.jsonl')
RAW_SHA256 = '15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b'
SPLITS = {'test': (0, 500), 'tune': (500, 550)}
# 重建结果应有的 SHA-256
EXPECTED = {
    'test/corpus': 'e876dbd41faa3b49c419f5fc66a043f3d49a9ad6a6239aa22f65b8163a94bfbe',
    'test/questions': '226e701db3831a9e8884780cce99914f19fe4585d6e3f79c4afb306dd48772fe',
    'tune/corpus': 'ba0b214b65656f825be21a26e9c280706fbd8590adf75db8942c2adf76c318e2',
    'tune/questions': '3f37a338943a5eeed2ad8dda3143d9ff52a79bd5d315e0b88d45f74e77a67257',
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(path: Path) -> bytes:
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=120) as response:
            data = response.read()
    if sha256(data) != RAW_SHA256:
        raise ValueError(f'原始文件的 SHA-256 不对：{sha256(data)}')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def build(items: list[dict]) -> tuple[list[dict], list[dict]]:
    """返回（段落，题目）。同标题同文字的段落只留一份。"""
    texts, questions = defaultdict(set), []
    for item in items:
        if not item['answerable']:
            raise ValueError(f"{item['id']} 没有答案")
        support = []
        for p in item['paragraphs']:
            pair = (p['title'], p['paragraph_text'])
            texts[pair[0]].add(pair[1])
            if p['is_supporting'] and pair not in support:
                support.append(pair)
        questions.append({'id': item['id'], 'question': item['question'],
                          'answers': list(dict.fromkeys([item['answer'], *item['answer_aliases']])), 'supporting': support})
    refs, corpus = {}, []
    for i, title in enumerate(sorted(texts), 1):  # 按标题排，不透露哪些段落来自同一题
        for chunk, text in enumerate(sorted(texts[title])):
            refs[title, text] = f'W{i:04d}#{chunk}'
            corpus.append({'ref': refs[title, text], 'title': title, 'text': text})
    for q in questions:
        q['supporting'] = [refs[pair] for pair in q['supporting']]
    return corpus, questions


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--raw', type=Path, help='已经下载好的原始文件；不给就自己下载')
    args = parser.parse_args()
    folder = llm.HOME / 'data' / 'musique'
    items = [json.loads(x) for x in download(args.raw or folder / 'raw' / URL.rsplit('/', 1)[-1]).splitlines()]
    bad = False
    for split, (start, stop) in SPLITS.items():
        for name, rows in zip(('corpus', 'questions'), build(items[start:stop])):
            path = folder / split / f'{name}.jsonl'
            data = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode('utf-8')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            same = sha256(data) == EXPECTED.get(f'{split}/{name}')
            bad |= not same
            print(f"{path}：{len(rows)} 行，SHA-256 {'一致' if same else '不一致 ' + sha256(data)}")
    if bad:
        sys.exit(1)


if __name__ == '__main__':
    main()
