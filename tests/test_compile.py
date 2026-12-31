import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from wiki_vs_rag import llm
from wiki_vs_rag.wiki import compile as compiler
from wiki_vs_rag.wiki.store import body, clean_pages, read_jsonl


def note(title, ref, text, aliases=(), links=()):
    return {'title': title, 'kind': 'topic', 'aliases': list(aliases), 'links': list(links),
            'facts': [{'text': text, 'sources': [ref]}]}


def reply(**data):
    return {'content': json.dumps(data)}


class CompileTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        for patcher in (patch.object(llm, 'HOME', self.home), patch('builtins.print')):
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(llm, 'chat')
        self.chat = patcher.start()
        self.addCleanup(patcher.stop)
        self.folder = self.home / 'wiki/musique/tiny/demo'

    def compile(self, rows, *replies):
        data = self.home / 'data/musique/tiny'
        data.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps({'ref': r, 'title': t, 'text': x}) for r, (t, x) in rows.items()]
        (data / 'corpus.jsonl').write_text('\n'.join(lines), encoding='utf-8')
        self.chat.side_effect = list(replies)
        return compiler.compile_wiki('musique/tiny', 'demo', workers=1)

    def test_links_both_ways_drops_ungrounded_facts_and_resumes_from_cache(self):
        rows = {'W0001#0': ('Ada Lovelace', 'Ada worked with Babbage.'),
                'W0002#0': ('Charles Babbage', 'Babbage designed the engine.')}
        pages = [note('Ada Lovelace', 'W0001#0', 'Ada worked with Babbage.', links=['Babbage', 'Nobody']),
                 note('Charles Babbage', 'W0002#0', 'Babbage designed the engine.', aliases=['Babbage']),
                 note('Invented', 'W9999#0', 'This source was not in the batch.')]
        stats = self.compile(rows, reply(pages=pages))
        self.assertEqual((stats['pages'], stats['facts'], stats['links'], stats['uncited']), (2, 2, 2, []))
        ada, babbage = read_jsonl(self.folder / 'pages.jsonl')
        self.assertEqual((ada['links'], babbage['links']), (['Charles Babbage'], ['Ada Lovelace']))
        self.assertIn('- Ada worked with Babbage. [W0001#0]', body(ada))
        (self.folder / 'stats.json').unlink()
        self.compile(rows)
        self.assertEqual(self.chat.call_count, 1)

    def test_skipped_passages_get_a_second_pass(self):
        rows = {'W0001#0': ('A', 'One.'), 'W0002#0': ('B', 'Two.')}
        stats = self.compile(rows, reply(pages=[note('A', 'W0001#0', 'One.')]), reply(pages=[note('B', 'W0002#0', 'Two.')]))
        self.assertEqual((stats['pages'], stats['uncited'], self.chat.call_count), (2, [], 2))

    def test_same_title_from_two_batches_is_merged_and_conflicts_are_flagged(self):
        rows = {'W0001#0': ('Bridge', 'Opened in 1920.'), 'W0002#0': ('Bridge', 'Opened in 1921.')}
        with patch.object(compiler, 'batches', return_value=[{'W0001#0': 'a'}, {'W0002#0': 'b'}]):
            self.compile(rows, reply(pages=[note('Bridge', 'W0001#0', 'Opened in 1920.')]),
                         reply(pages=[note('bridge', 'W0002#0', 'Opened in 1921.')]),
                         reply(order=[1], conflicts=[{'a': 0, 'b': 1, 'difference': '1920 or 1921'}]))
        page, = read_jsonl(self.folder / 'pages.jsonl')
        self.assertEqual([f['text'] for f in page['facts']], ['Opened in 1921.', 'Opened in 1920.'])
        self.assertEqual(body(page).count('Disagreement 1 (1920 or 1921)'), 2)

    def test_moderation_splits_the_batch_then_skips_only_the_refused_passage(self):
        rows = {'W0001#0': ('Topic', 'First.'), 'W0002#0': ('Topic', 'Second.'), 'W0003#0': ('Other', 'Refused.')}
        no = llm.ContentBlocked('data_inspection_failed')
        # 整批、第 1 段、第 2+3 段、第 2 段、第 3 段、最后合并 Topic
        stats = self.compile(rows, no, reply(pages=[note('Topic', 'W0001#0', 'First.')]), no,
                             reply(pages=[note('Topic', 'W0002#0', 'Second.')]), no, no)
        self.assertEqual((stats['blocked'], stats['uncited'], stats['merges_blocked']), (['W0003#0'], ['W0003#0'], 1))
        page, = read_jsonl(self.folder / 'pages.jsonl')
        self.assertEqual([f['text'] for f in page['facts']], ['First.', 'Second.'])
        self.assertEqual(self.chat.call_count, 6)

    def test_broken_json_is_asked_for_once_more(self):
        self.compile({'W0001#0': ('A', 'One.')}, {'content': 'not json'}, reply(pages=[note('A', 'W0001#0', 'One.')]))
        self.assertIn('Return strictly valid JSON', self.chat.call_args.args[0][0]['content'])

    def test_changed_data_needs_a_new_name(self):
        self.compile({'W0001#0': ('A', 'One.')}, reply(pages=[note('A', 'W0001#0', 'One.')]))
        with self.assertRaises(ValueError):
            self.compile({'W0001#0': ('A', 'Another.')})
        with self.assertRaises(ValueError):
            compiler.compile_wiki('musique/tiny', '../demo')


class PiecesTest(unittest.TestCase):
    def test_batches_keep_a_document_together(self):
        rows = {r: {'title': 'T', 'text': 'x' * 40} for r in ('W0001#0', 'W0001#1', 'W0002#0')}
        self.assertEqual([list(b) for b in compiler.batches(rows, target=45)], [['W0001#0', 'W0001#1'], ['W0002#0']])

    def test_recurring_links_get_a_page_only_from_facts_that_name_them(self):
        mapped = [[note('A', 'A#0', 'Pat Lee lived here.', links=['Pat Lee', 'Lisbon'])],
                  [note('B', 'B#0', 'The author is Pat Lee.', links=['PAT LEE', 'Lisbon'])],
                  [note('C', 'C#0', 'Pat Leeman wrote it.')]]
        compiler.linked_notes(mapped)
        self.assertEqual([len(pages) for pages in mapped], [2, 2, 1])
        self.assertEqual([p['facts'][0]['sources'] for pages in mapped for p in pages if p['title'] == 'Pat Lee'], [['A#0'], ['B#0']])

    def test_groups_join_through_aliases(self):
        a, b, c = note('A', 'D#0', '1', aliases=['B']), note('B', 'D#0', '2', aliases=['C_D']), note(' c  d ', 'D#0', '3')
        self.assertEqual([len(g) for g in compiler.groups([[a], [b], [c]])], [3])

    def test_citation_marks_inside_facts_are_removed(self):
        page = note('A', 'D#0', 'Fact [D#0]')
        page['facts'][0]['sources'].append('Bad#0')
        self.assertEqual(clean_pages({'pages': [page]}, {'D#0'})[0]['facts'], [{'text': 'Fact', 'sources': ['D#0']}])
        with self.assertRaises(ValueError):
            clean_pages({'pages': [{**page, 'kind': 'wrong'}]}, {'D#0'})


if __name__ == '__main__':
    unittest.main()
