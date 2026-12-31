"""假模型和假索引：按剧本回话，记下收到的请求。"""
import json


def call(name, raw=None, **args):
    return {'id': f'{name}-id', 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(args) if raw is None else raw}}


class FakeCtx:
    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def chat(self, messages, **kw):
        self.asked.append((json.loads(json.dumps(messages)), kw))
        return self.replies.pop(0)

    def tool_results(self):
        return [m['content'] for m in self.asked[-1][0] if m['role'] == 'tool']


class FakeIndex:
    """永远按给定顺序返回。"""

    def __init__(self, ids, texts=()):
        self.ids, self.texts = list(ids), list(texts)
        self.position = {x: i for i, x in enumerate(self.ids)}

    def search(self, query, ctx, *, k):
        return self.ids[:k]
