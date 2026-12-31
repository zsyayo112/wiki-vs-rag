"""Wiki 的存取、出处核对和模型输出的检查。"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

from .. import llm


def dump(data) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(',', ':'))


def digest(data) -> str:
    return hashlib.sha256(dump(data).encode()).hexdigest()


def write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def load(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize(title: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', title).casefold().replace('_', ' ').split())


def corpus(data_dir: Path) -> dict[str, dict]:
    """{段落编号: {'title', 'text'}}"""
    rows = {}
    for row in read_jsonl(data_dir / 'corpus.jsonl'):
        if row['ref'] in rows:
            raise ValueError(f"段落编号重复：{row['ref']}")
        rows[row['ref']] = {'title': row['title'], 'text': row['text']}
    if not rows:
        raise ValueError(f'{data_dir} 里没有段落')
    return rows


def doc_of(ref: str) -> str:
    return ref.rsplit('#', 1)[0]


def ask(system, content, validate, *, run, purpose, usage, max_tokens=16384):
    """要 JSON。格式不对就补一句提醒再问一次，还不对就报错。网络错误直接往外抛。"""
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}]
    for attempt in range(2):
        msg = llm.chat(messages, max_tokens=max_tokens, purpose=purpose, run=run, usage=usage,
                       extra={'response_format': {'type': 'json_object'}})
        try:
            return validate(json.loads(msg.get('content') or ''))
        except (ValueError, KeyError, TypeError) as e:
            if attempt:
                raise ValueError(f'{purpose}: 两次都不是合格的 JSON：{e}') from e
            messages[0]['content'] += '\nReturn strictly valid JSON with every required field. No markdown.'


def line(s: str) -> str:
    if not isinstance(s, str) or not s.strip():
        raise ValueError('expected nonempty string')
    return ' '.join(s.split()).replace('[[', '').replace(']]', '')


def strings(values) -> list[str]:
    if not isinstance(values, list):
        raise ValueError('expected array')
    return list(dict.fromkeys(line(s) for s in values))


def clean_pages(data, allowed) -> list[dict]:
    """只留出处确实在这一批里的事实。没有合格事实的页不要。"""
    pages = []
    if not isinstance(data['pages'], list) or not data['pages']:
        raise ValueError('expected pages')
    for p in data['pages']:
        title, kind = line(p['title']), p['kind']
        if kind not in ('entity', 'topic') or not isinstance(p['facts'], list):
            raise ValueError('invalid kind or facts')
        aliases, links = strings(p['aliases']), strings(p['links'])
        facts = []
        for f in p['facts']:
            text = re.sub(r'\[[^\[\]]+#\d+\]', '', line(f['text'])).strip()
            refs = [r for r in strings(f['sources']) if r in allowed]
            if refs and text:
                facts.append({'text': text, 'sources': refs})
        if facts:
            pages.append(dict(title=title, kind=kind, aliases=aliases, facts=facts, links=links))
    if not pages:
        raise ValueError('no grounded notes')
    return pages


def numbered(title, facts, titles):
    """合并一页时给模型看的内容：页名、涉及哪些文档、编了号的事实。"""
    docs = sorted({doc_of(r) for f in facts for r in f['sources']})
    lines = [title, 'Source documents: ' + dump({doc: {'title': titles[doc]} for doc in docs if doc in titles})]
    lines.extend(f'{i} {dump(f)}' for i, f in enumerate(facts))
    return '\n'.join(lines)


def body(page: dict) -> str:
    lines = [f"# {page['title']}", '']
    for i, fact in enumerate(page['facts']):
        prefix = page.get('flags', {}).get(str(i), '')
        lines.append('- ' + prefix + fact['text'] + ' ' + ' '.join(f'[{r}]' for r in fact['sources']))
    if page['links']:
        lines.extend(['', 'See also: ' + ' · '.join(f'[[{t}]]' for t in page['links'])])
    return '\n'.join(lines) + '\n'


def summary(page: dict, score=None) -> str:
    facts = page['facts']
    text = (max(facts, key=score) if score else facts[0])['text']
    return text if len(text) <= 240 else text[:239].rstrip() + '…'


def markdown(page: dict) -> str:
    front = ''.join(f'{k}: {dump(page[k])}\n' for k in ('title', 'aliases', 'kind', 'sources'))
    return f'---\n{front}---\n\n' + body(page)


def pairs(data, n: int) -> list[dict]:
    """模型报出来的矛盾，检查编号是否有效，去重。"""
    result, seen = [], set()
    if not isinstance(data['conflicts'], list):
        raise ValueError('expected conflicts array')
    for conflict in data['conflicts']:
        a, b = conflict['a'], conflict['b']
        if not all(type(i) is int and 0 <= i < n for i in (a, b)) or a == b:
            raise ValueError('invalid conflict indices')
        key = tuple(sorted((a, b)))
        if key not in seen:
            seen.add(key)
            difference = line(conflict['difference'])
            if len(difference) > 500:
                raise ValueError('expected a concise difference')
            result.append(dict(a=a, b=b, difference=difference))
    return result
