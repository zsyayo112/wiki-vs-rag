import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from wiki_vs_rag import llm, run, search

from . import ROOT

CHAT = {'choices': [{'message': {'content': 'ANSWER: x'}}],
        'usage': {'prompt_tokens': 1000, 'completion_tokens': 100, 'prompt_tokens_details': {'cached_tokens': 400}}}


def http_error(code, text):
    return urllib.error.HTTPError('https://example.invalid/completions', code, 'error', {}, io.BytesIO(text.encode()))


class ClientTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home, self.sent = Path(temp.name), []
        for patcher in (patch.object(llm, 'HOME', self.home), patch.dict(os.environ, {'DASHSCOPE_API_KEY': 'test'}),
                        patch.dict(llm._spent, {'yuan': None, 'at': 0.0}), patch('time.sleep')):
            patcher.start()
            self.addCleanup(patcher.stop)

    def serve(self, *replies):
        replies = list(replies)

        def urlopen(request, timeout):
            self.sent.append(json.loads(request.data))
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return io.BytesIO(json.dumps(reply).encode())
        patcher = patch('urllib.request.urlopen', urlopen)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_chat_is_deterministic_without_thinking_and_goes_into_the_ledger(self):
        self.serve(CHAT)
        usage = []
        llm.chat([{'role': 'user', 'content': 'hi'}], usage=usage, run='demo')
        self.assertEqual((self.sent[0]['temperature'], self.sent[0]['enable_thinking']), (0.0, False))
        self.assertNotIn('tools', self.sent[0])
        entry, = [json.loads(x) for p in (self.home / 'ledger').iterdir() for x in p.read_text().splitlines()]
        self.assertAlmostEqual(entry['yuan'], (1000 * 0.8 + 100 * 2.7) / 1e6)
        self.assertEqual((usage[0]['input'], usage[0]['output'], usage[0]['cached']), (1000, 100, 400))

    def test_busy_server_is_retried_but_moderation_is_not(self):
        self.serve(http_error(429, 'busy'), CHAT, http_error(400, 'data_inspection_failed'), http_error(400, 'bad request'))
        llm.chat([])
        self.assertEqual(len(self.sent), 2)
        with self.assertRaises(llm.ContentBlocked):
            llm.chat([])
        with self.assertRaises(llm.ModelError):
            llm.chat([])
        self.assertEqual(len(self.sent), 4)

    def test_nothing_is_sent_without_a_key_or_past_the_budget(self):
        self.serve()
        with patch.dict(os.environ):
            del os.environ['DASHSCOPE_API_KEY']
            with self.assertRaises(llm.ModelError):
                llm.chat([])
        with patch.object(llm, 'BUDGET', 0.0), self.assertRaises(llm.BudgetExceeded):
            llm.chat([])
        self.assertEqual(self.sent, [])


class Arm:
    def __init__(self, result):
        self.result, self.given = result, None

    def answer(self, question, ctx):
        self.given = question
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class RunnerTest(unittest.TestCase):
    question = {'id': '2hop__1_2', 'question': 'What?', 'answers': ['Song'], 'supporting': ['W0001#0']}

    def test_the_method_never_sees_the_gold_answer(self):
        arm = Arm({'text': 'ANSWER: Tune', 'seen': ['W0001#0'], 'steps': []})
        record = run.answer_one(arm, self.question, 'demo')
        self.assertEqual(arm.given, 'What?')
        self.assertEqual((record['prediction'], record['answer_line'], record['error']), ('Tune', True, None))
        with (ROOT / 'results/records/wiki.jsonl').open(encoding='utf-8') as f:
            published = json.loads(f.readline())
        self.assertEqual(record.keys(), published.keys() - {'group', 'em', 'f1', 'recall', 'evidence'})

    def test_one_failure_stays_with_its_question(self):
        self.assertEqual(run.answer_one(Arm(llm.ContentBlocked('no')), self.question, 'demo')['error'], 'content_inspection')
        self.assertEqual(run.answer_one(Arm(ValueError('odd')), self.question, 'demo')['error'], 'ValueError: odd')
        with self.assertRaises(llm.BudgetExceeded):
            run.answer_one(Arm(llm.BudgetExceeded('stop')), self.question, 'demo')

    def test_options(self):
        self.assertEqual(run.parse_options(['k=8', 'wiki=frozen']), {'k': 8, 'wiki': 'frozen'})


class SearchTest(unittest.TestCase):
    def test_bm25_prefers_the_rare_word(self):
        engine = search.BM25(['the red house', 'the red car', 'the blue car on the hill'])
        self.assertEqual(engine.search('blue car', 3)[0], 2)
        self.assertEqual(engine.search('the', 3), [])

    @unittest.skipIf(search.np is None, '没有装 numpy')
    def test_both_rankings_are_fused_then_reranked_and_vectors_are_reused(self):
        texts = ['amber resin', 'pine tree', 'stone bridge']
        with tempfile.TemporaryDirectory() as home, patch.object(llm, 'HOME', Path(home)), \
                patch.object(llm, 'embed', side_effect=lambda part, run: [[1.0, float(len(t))] for t in part]) as embed:
            for _ in range(2):
                index = search.Index('demo', ['a', 'b', 'c'], texts)
            self.assertEqual(embed.call_count, 1)

        class Ctx:
            def embed(self, queries):
                return [[1.0, 0.0]]

            def rerank(self, query, documents):
                self.documents = documents
                return [(documents.index('stone bridge'), 0.9), (documents.index('amber resin'), 0.2)]
        ctx = Ctx()
        self.assertEqual(index.search('amber', ctx, k=1), ['c'])
        self.assertEqual(sorted(ctx.documents), sorted(texts))


if __name__ == '__main__':
    unittest.main()
