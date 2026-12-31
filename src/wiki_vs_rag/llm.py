"""阿里云百炼的三个接口：聊天（可带工具）、向量化、重排。只用标准库。

会花钱。密钥只从环境变量 DASHSCOPE_API_KEY 读，不读任何文件，也不打印。
每次调用按标价记进 HOME/ledger/，总额到了 WIKI_VS_RAG_BUDGET_YUAN（默认 5 元）就拒绝再调。
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

HOME = Path(os.environ.get('WIKI_VS_RAG_HOME', 'lab'))  # 数据、向量、Wiki、运行记录、账本都放这里
BUDGET = float(os.environ.get('WIKI_VS_RAG_BUDGET_YUAN', '5'))

BASE = 'https://dashscope.aliyuncs.com'
CHAT_URL = BASE + '/compatible-mode/v1/chat/completions'
EMBED_URL = BASE + '/compatible-mode/v1/embeddings'
RERANK_URL = BASE + '/api/v1/services/rerank/text-rerank/text-rerank'

ANSWER_MODEL = 'qwen3.8-flash'  # 四种方法都用它答题，编译 Wiki 也用它
EMBED_MODEL, EMBED_DIM = 'text-embedding-v4', 768
RERANK_MODEL = 'qwen3.7-text-rerank'
# 2026 年 12 月的标价，元 / 百万 token（输入，输出）
PRICES = {ANSWER_MODEL: (0.8, 2.7), RERANK_MODEL: (0.5, 0.0), EMBED_MODEL: (0.5, 0.0)}


class BudgetExceeded(RuntimeError):
    pass


class ModelError(RuntimeError):
    pass


class ContentBlocked(ModelError):
    """平台的内容审核拒绝了这次请求。"""


_lock = threading.Lock()
_ledger_name = f'{os.getpid()}-{uuid.uuid4().hex[:8]}.jsonl'  # 每个进程一个文件，互不干扰
_spent: dict = {'yuan': None, 'at': 0.0}


def price(model: str, input_tokens: int, output_tokens: int) -> float:
    per_in, per_out = PRICES[model]
    return (input_tokens * per_in + output_tokens * per_out) / 1e6


def spent(refresh: float = 20.0) -> float:
    """账本总额（所有进程），最多每 refresh 秒重读一次。"""
    with _lock:
        if _spent['yuan'] is None or time.time() - _spent['at'] > refresh:
            total = 0.0
            for path in (HOME / 'ledger').glob('*.jsonl'):
                for line in path.read_text(encoding='utf-8').splitlines():
                    try:
                        total += json.loads(line)['yuan']
                    except ValueError:  # 别的进程正写到一半
                        pass
            _spent.update(yuan=total, at=time.time())
        return _spent['yuan']


def check_budget() -> None:
    if spent() >= BUDGET:
        raise BudgetExceeded(f'已花 {spent():.2f} 元，到了上限 {BUDGET:.2f} 元；要继续就调高 WIKI_VS_RAG_BUDGET_YUAN')


def _record(usage: list | None, run: str | None, purpose: str, model: str, inp: int, out: int, cached: int,
            started: float) -> None:
    yuan = price(model, inp, out)
    entry = {'ts': round(time.time(), 3), 'run': run, 'purpose': purpose, 'model': model, 'input': inp, 'output': out,
             'cached': cached, 'yuan': round(yuan, 7)}
    with _lock:
        folder = HOME / 'ledger'
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / _ledger_name).open('a', encoding='utf-8') as f:
            f.write(json.dumps(entry) + '\n')
        if _spent['yuan'] is not None:
            _spent['yuan'] += yuan
    if usage is not None:
        usage.append({'model': model, 'purpose': purpose, 'input': inp, 'output': out, 'cached': cached,
                      'ms': int((time.time() - started) * 1000)})


def _post(url: str, body: dict, timeout: float = 120, tries: int = 6) -> dict:
    key = os.environ.get('DASHSCOPE_API_KEY')
    if not key:
        raise ModelError('没有设置环境变量 DASHSCOPE_API_KEY')
    data = json.dumps(body, ensure_ascii=False).encode('utf-8')
    headers = {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}
    name, delay = url.rsplit('/', 1)[-1], 2.0
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers, method='POST'),
                                        timeout=timeout) as reply:
                return json.loads(reply.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            text = e.read().decode('utf-8', 'replace')[:400]
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                blocked = e.code == 400 and 'data_inspection_failed' in text
                raise (ContentBlocked if blocked else ModelError)(f'HTTP {e.code} from {name}: {text}') from None
        except OSError as e:  # 连不上、超时
            if attempt == tries - 1:
                raise ModelError(f'{type(e).__name__} from {name}: {e}') from None
        time.sleep(delay)
        delay = min(delay * 2, 60)
    raise ModelError('unreachable')


def chat(messages: list[dict], *, tools: list[dict] | None = None, max_tokens: int = 1024, purpose: str = 'answer',
         usage: list | None = None, run: str | None = None, extra: dict | None = None) -> dict:
    """一次聊天补全，温度 0，关闭思考。返回助手消息（content，可能有 tool_calls）。"""
    check_budget()
    body = {'model': ANSWER_MODEL, 'messages': messages, 'temperature': 0.0, 'max_tokens': max_tokens,
            'enable_thinking': False}
    if tools:
        body.update(tools=tools, tool_choice='auto', parallel_tool_calls=True)
    body.update(extra or {})
    started = time.time()
    data = _post(CHAT_URL, body)
    u = data.get('usage') or {}
    _record(usage, run, purpose, ANSWER_MODEL, u.get('prompt_tokens', 0), u.get('completion_tokens', 0),
            (u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0, started)
    return data['choices'][0]['message']


def embed(texts: list[str], *, usage: list | None = None, run: str | None = None, batch: int = 10) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        check_budget()
        part, started = texts[i:i + batch], time.time()
        data = _post(EMBED_URL, {'model': EMBED_MODEL, 'input': part, 'dimensions': EMBED_DIM, 'encoding_format': 'float'})
        vectors = [d['embedding'] for d in sorted(data['data'], key=lambda d: d['index'])]
        if len(vectors) != len(part):
            raise ModelError(f'{len(part)} 段文字只回来 {len(vectors)} 个向量')
        u = data.get('usage') or {}
        _record(usage, run, 'embed', EMBED_MODEL, u.get('prompt_tokens') or u.get('total_tokens') or 0, 0, 0, started)
        out.extend(vectors)
    return out


def rerank(query: str, documents: list[str], *, usage: list | None = None, run: str | None = None) -> list[tuple[int, float]]:
    """[(documents 里的下标, 相关度)]，最相关的在前。"""
    check_budget()
    started = time.time()
    data = _post(RERANK_URL, {'model': RERANK_MODEL, 'input': {'query': query, 'documents': documents},
                              'parameters': {'top_n': len(documents), 'return_documents': False}})
    results = (data.get('output') or {}).get('results') or []
    _record(usage, run, 'rerank', RERANK_MODEL, (data.get('usage') or {}).get('total_tokens') or 0, 0, 0, started)
    return sorted(((r['index'], r['relevance_score']) for r in results), key=lambda x: -x[1])
