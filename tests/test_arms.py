import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from wiki_vs_rag import llm
from wiki_vs_rag.arms import agentic_rag, closed, rag, wiki
from wiki_vs_rag.passages import Passages, load
from wiki_vs_rag.wiki.store import body, corpus, digest

from .helpers import FakeCtx, FakeIndex, call


class RawPassageTest(unittest.TestCase):
    def setUp(self):
        self.long = 'x' * 300
        self.index = FakeIndex(['W0001#2', 'W0002#0'], ['Amber\nA type of resin.', 'Long\n' + self.long])

    def test_closed_book_sends_only_the_question(self):
        ctx = FakeCtx({'content': 'ANSWER: resin'})
        self.assertEqual(closed.make(None, {}).answer('What is amber?', ctx), {'text': 'ANSWER: resin', 'seen': []})
        self.assertEqual([m['content'] for m in ctx.asked[0][0]], [closed.SYSTEM, 'What is amber?'])

    def test_one_shot_prompt(self):
        ctx = FakeCtx({'content': 'ANSWER: resin.'})
        got = rag.Rag(Passages(self.index, k=2, snippet_chars=10)).answer('What is amber?', ctx)
        (system, user), options = ctx.asked[0]
        self.assertEqual(system['content'], rag.SYSTEM)
        self.assertEqual(user['content'], '[1] W0001#2 Amber\nA type of …\n\n[2] W0002#0 Long\n' + 'x' * 10
                         + '…\n\nQuestion: What is amber?')
        self.assertEqual(options, {'max_tokens': 300})
        self.assertEqual(got, {'text': 'ANSWER: resin.', 'seen': ['W0001#2', 'W0002#0']})

    def test_agent_sees_excerpts_and_can_open_the_full_text(self):
        ctx = FakeCtx({'tool_calls': [call('search', query='amber')]}, {'tool_calls': [call('search', query='again')]},
                      {'tool_calls': [call('open_passage', ref='[W0002#0]')]},
                      {'tool_calls': [call('open_passage', ref='W9999#0')]}, {'content': 'ANSWER: resin'})
        got = agentic_rag.AgenticRag(Passages(self.index, k=2, snippet_chars=3)).answer('Which material?', ctx)
        first, again, opened, missing = ctx.tool_results()
        self.assertEqual(first, '[1] W0001#2 Amber\nA t…\n\n[2] W0002#0 Long\nxxx…')
        self.assertEqual(again, first + '\n\nPreviously seen passages: 2/2.')
        self.assertEqual(opened, 'W0002#0 Long\n' + self.long)
        self.assertEqual(missing, 'Bad arguments for open_passage: Use a doc#chunk id from the search results.')
        both = ['W0001#2', 'W0002#0']
        self.assertEqual(got['seen'], both)
        self.assertEqual([s['refs'] for s in got['steps']], [both, both, ['W0002#0'], []])

    def test_bad_options_fail_before_any_paid_call(self):
        for options in ({'k': 0}, {'k': 31}, {'k': '8'}, {'snippet_chars': -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                load(Path('nowhere'), options, default_k=8, default_snippet=2000)


class WikiArmTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name)
        self.data, self.folder = home / 'data/musique/tiny', home / 'wiki/musique/tiny/demo'
        for folder in (self.data, self.folder):
            folder.mkdir(parents=True)
        rows = [{'ref': 'W0001#0', 'title': 'Amber', 'text': 'Amber is fossil resin.'},
                {'ref': 'W0002#0', 'title': 'Resin', 'text': 'Resin comes from trees.'}]
        (self.data / 'corpus.jsonl').write_text('\n'.join(map(json.dumps, rows)), encoding='utf-8')
        self.pages = [{'title': r['title'], 'aliases': a, 'links': k, 'sources': [r['ref']],
                       'facts': [{'text': r['text'], 'sources': [r['ref']]}]}
                      for r, a, k in zip(rows, (['Fossil resin'], []), (['Resin'], ['Amber']))]
        (self.folder / 'pages.jsonl').write_text('\n'.join(map(json.dumps, self.pages)), encoding='utf-8')
        self.stats = {'corpus': digest(corpus(self.data)), 'pages': 2, 'build': 'demo', 'dataset': 'musique/tiny'}
        self.save_stats()
        for patcher in (patch.object(llm, 'HOME', home), patch.object(wiki, 'Index', lambda name, ids, texts: FakeIndex(ids, texts))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def save_stats(self):
        (self.folder / 'stats.json').write_text(json.dumps(self.stats), encoding='utf-8')

    def test_search_open_and_trace_back_to_the_source(self):
        ctx = FakeCtx({'tool_calls': [call('search_wiki', query='amber'), call('open_page', title='[[fossil  RESIN]]'),
                                      call('open_source', ref='[W0002#0]'), call('open_source', ref='W9999#0'),
                                      call('open_page', title='Nope')]}, {'content': 'ANSWER: trees'})
        got = wiki.make(self.data, {'wiki': 'demo'}).answer('Where from?', ctx)
        self.assertEqual(ctx.tool_results(), [
            '[[Amber]] — Amber is fossil resin.\n[[Resin]] — Resin comes from trees.', body(self.pages[0]),
            '[W0002#0] Resin \nResin comes from trees.', 'No such source.',
            'No such page. Use search_wiki to find the exact title.'])
        self.assertEqual(got['seen'], ['W0001#0', 'W0002#0'])
        self.assertEqual([s['refs'] for s in got['steps']], [[], ['W0001#0'], ['W0002#0'], [], []])

    def test_wiki_must_match_the_passages(self):
        self.stats['corpus'] = 'something else'
        self.save_stats()
        with self.assertRaises(ValueError):
            wiki.make(self.data, {'wiki': 'demo'})
        with self.assertRaises(ValueError):
            wiki.make(self.data, {})

    def test_long_pages_come_in_parts(self):
        text = 'x' * 3500 + '\n' + 'b' * 3000
        first = wiki.clip(text)
        self.assertLessEqual(len(first), 6000)
        self.assertTrue(first.endswith('[Truncated. Continue with offset=3500.]'))
        self.assertEqual(wiki.clip(text, 3500), '\n' + 'b' * 3000)
        for offset in (-1, len(text), 'x'):
            with self.assertRaises(ValueError):
                wiki.clip(text, offset)


if __name__ == '__main__':
    unittest.main()
