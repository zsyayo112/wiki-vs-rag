"""两个 agent（查原文的和查 Wiki 的）共用的工具循环，所以它们只差在工具和提示词上。

    text, steps = run_agent(ctx, system, user, tools)

tools 把工具名对应到 (说明, 参数的 JSON schema, 函数)。函数返回 (给模型看的文字, 涉及的段落编号)。
模型一轮可以调好几次工具。总共用满 max_calls 次，或者用满 max_turns 轮，就要求它不再查、立刻作答。
注意两个上限同时起作用：正式跑的时候，用光上限的题多半是先用满了 12 轮，不是 15 次。
"""
from __future__ import annotations

import json
from typing import Callable

Tool = tuple[str, dict, Callable[..., tuple[str, list[str]]]]

OUT_OF_BUDGET = ('You have used your tool budget. Do not call tools. Give your final answer now from what you have '
                 'read, in the required format.')


def schemas(tools: dict[str, Tool]) -> list[dict]:
    return [{'type': 'function', 'function': {'name': name, 'description': desc, 'parameters': params}}
            for name, (desc, params, _) in tools.items()]


def _parsed(raw: str | None):
    try:
        return json.loads(raw or '{}')
    except ValueError:
        return raw


def run_agent(ctx, system: str, user: str, tools: dict[str, Tool], *, max_calls: int = 15, max_turns: int = 12,
              max_tokens: int = 800, result_chars: int = 6000) -> tuple[str, list[dict]]:
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
    spec, steps = schemas(tools), []
    for turn in range(1, max_turns + 1):
        msg = ctx.chat(messages, tools=spec, purpose='step', max_tokens=max_tokens)
        wanted = msg.get('tool_calls') or []
        if not wanted:
            return msg.get('content') or '', steps
        messages.append({'role': 'assistant', 'content': msg.get('content') or '', 'tool_calls': wanted})
        for call in wanted:
            name, raw, refs = call['function']['name'], call['function'].get('arguments'), []
            step = {'turn': turn, 'tool': name, 'args': _parsed(raw)}
            if len(steps) >= max_calls:
                text = 'Not run: the tool budget is used up.'
                step['skipped'] = True
            elif name not in tools:
                text = f'Unknown tool {name!r}. Tools: {", ".join(tools)}.'
            else:
                try:
                    text, refs = tools[name][2](**json.loads(raw or '{}'))
                except (ValueError, TypeError) as e:
                    text = f'Bad arguments for {name}: {e}'
            steps.append({**step, 'chars': len(text), 'refs': refs})
            messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': text[:result_chars]})
        if len(steps) >= max_calls:
            break
    messages.append({'role': 'user', 'content': OUT_OF_BUDGET})
    msg = ctx.chat(messages, purpose='answer', max_tokens=max_tokens)
    return msg.get('content') or '', steps
