import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import recompute
from wiki_vs_rag.arms.agentic_rag import AgenticRag
from wiki_vs_rag.passages import Passages

from . import ROOT
from .helpers import FakeCtx, FakeIndex, call


class ScoringTest(unittest.TestCase):
    def test_normalise(self):
        self.assertEqual(recompute.normalise('  THE U.S.\t and\nAn A-Team! '), 'us and ateam')

    def test_best_of_the_accepted_answers(self):
        self.assertEqual(recompute.exact_match('The United States.', ['US', 'United States']), 1)
        self.assertEqual(recompute.token_f1('Red.', ['blue', 'the red']), 1)

    def test_f1_counts_repeated_words(self):
        self.assertAlmostEqual(recompute.token_f1('red red red', ['red red blue green']), 4 / 7)
        self.assertEqual(recompute.token_f1('the', ['']), 0)

    def test_yes_and_no_get_no_partial_credit(self):
        self.assertEqual(recompute.token_f1('yes indeed', ['yes']), 0)
        self.assertEqual(recompute.token_f1('YES!', ['yes']), 1)

    def test_questions_sharing_a_passage_form_one_group(self):
        groups = recompute.group_by_shared_passages({'q1': ['a', 'b'], 'q2': ['c', 'd'], 'q3': ['d', 'b'], 'q4': ['e', 'f']})
        self.assertEqual(groups, {'q1': 0, 'q2': 0, 'q3': 0, 'q4': 1})


class StatisticsTest(unittest.TestCase):
    def test_mcnemar(self):
        for wins, losses, p in ((0, 0, 1), (2, 2, 1), (6, 0, 0.03125), (1, 9, 22 / 1024), (9, 1, 22 / 1024)):
            self.assertEqual(recompute.mcnemar(wins, losses), p)

    def test_percentile_interpolates(self):
        self.assertAlmostEqual(recompute.percentile([30, 10], 0.95), 29)

    def test_left_minus_right(self):
        table = lambda *f1: {str(i): {'f1': f, 'em': float(f == 1), 'group': i // 2} for i, f in enumerate(f1)}
        got = recompute.compare(table(1, 1, 0, 0.5), table(0, 1, 0.5, 0.5), resamples=200, full=True)
        self.assertEqual((got['n'], got['groups'], got['f1_diff']), (4, 2, 0.125))
        self.assertEqual((got['f1_better'], got['f1_worse'], got['f1_same']), (1, 1, 2))
        self.assertEqual((got['em_wins'], got['em_losses']), (1, 0))
        self.assertEqual(got['ci95'], [-0.25, 0.5])
        same = recompute.compare(table(1, 0), table(1, 0), resamples=50, full=True)
        self.assertEqual((same['ci95'], same['sign_flip_p']), ([0, 0], 1))


def row(kinds, tools):
    return {'id': 'q', 'error': None, 'calls': [[k, 1000, 0, 0, 1] for k in kinds.split()],
            'steps': [{'tool': t, 'args': {}, 'chars': 1} for t in tools.split()]}


class StepTest(unittest.TestCase):
    def test_stop_reasons(self):
        self.assertEqual(recompute.stop_reason(row('step embed rerank step', 'search')), 'answered')
        self.assertEqual(recompute.stop_reason(row('step ' * 12 + 'answer', 'open ' * 12)), 'turn_limit')
        self.assertEqual(recompute.stop_reason(row('step answer', 'open ' * 15)), 'call_limit')
        self.assertEqual(recompute.stop_reason({**row('step', ''), 'error': 'content_inspection'}), 'error')

    def test_calls_are_matched_to_turns_by_counting_reranks(self):
        two = row('step embed rerank embed rerank step step embed rerank answer', 'search search open search')
        self.assertEqual(recompute.possible_turns(two, 'search'), [{0}, {0}, {1}, {2}])
        unclear = row('step embed rerank step answer', 'open search open open')
        self.assertEqual(recompute.possible_turns(unclear, 'search'), [{0}, {0}, {0, 1}, {1}])

    def test_needed_cost_is_that_turn_plus_one_answer(self):
        table = row('step embed rerank step embed rerank step embed rerank answer', 'search search search')
        chat, look = 1000 * 0.8e-6, 2 * 1000 * 0.5e-6
        self.assertEqual(recompute.needed_cost(table, 1, 'search', min), (chat + look + chat, 2))
        self.assertEqual(recompute.needed_cost(table, 3, 'search', min)[1], 0)

    def test_lengths_recover_when_the_evidence_appeared(self):
        """模拟一个随机乱查的 agent，用字数反推出的范围必须包含真实步数。"""
        rng = random.Random(3)
        ids = [f'W{i:04d}#0' for i in range(60)]
        title = {r: rng.randint(3, 30) for r in ids}
        text = {r: rng.randint(40, 900) for r in ids}
        index = FakeIndex(ids, ['T' * title[r] + '\n' + 'x' * text[r] for r in ids])
        index.search = lambda query, ctx, k: rng.sample(ids, k)
        exact = 0
        for _ in range(40):
            looks = [call('search', query='x') if rng.random() < 0.7 else call('open_passage', ref=rng.choice(ids))
                     for _ in range(rng.randint(2, 10))]
            ctx = FakeCtx(*[{'tool_calls': [c]} for c in looks], {'content': 'ANSWER: x'})
            got = AgenticRag(Passages(index, 5, 240)).answer('q', ctx)
            gold = rng.sample(got['seen'], 2)
            truth, = set(recompute.evidence_from_refs(got, gold))
            # 模型只能打开搜到过的段落；随机打开没见过的，反推时视为不可能，跳过
            known = set()
            legal = True
            for step in got['steps']:
                legal &= step['tool'] == 'search' or step['refs'][0] in known or got['seen'][len(known)] == step['refs'][0]
                known.update(step['refs'])
            if not legal:
                continue
            shown, _ = recompute.evidence_from_lengths({'id': 'q', **got}, gold, title, text)
            self.assertTrue(shown[0] <= truth <= shown[1], (shown, truth))
            exact += shown[0] == shown[1]
        self.assertGreater(exact, 20)


class OwnRunTest(unittest.TestCase):
    """README 里「自己重跑」的最后一步。题很少、没有一题用光上限、几种方法得分全一样，也要能算完。"""

    def test_a_small_new_run_is_scored_and_summarised(self):
        corpus = [{'ref': f'W000{i}#0', 'title': 'T', 'text': 'x' * 100 * i} for i in range(1, 5)]
        questions = [{'id': '2hop__1_2', 'question': '?', 'answers': ['red'], 'supporting': ['W0001#0', 'W0003#0']},
                     {'id': '2hop__3_4', 'question': '?', 'answers': ['blue'], 'supporting': ['W0002#0', 'W0004#0']}]
        steps = lambda tool: [
            {'turn': 1, 'tool': tool, 'args': {'query': 'x'}, 'chars': 9, 'refs': ['W0001#0', 'W0003#0']},
            {'turn': 2, 'tool': 'open_passage', 'args': {'ref': 'W0003#0'}, 'chars': 9, 'refs': ['W0003#0']}]
        look = [['step', 1000, 10, 0, 1], ['rerank', 1000, 0, 0, 1], ['step', 1000, 10, 0, 1], ['step', 1000, 10, 0, 1]]
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            lines = lambda path, rows: (path.parent.mkdir(parents=True, exist_ok=True),
                                        path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8'))
            lines(home / 'data/test/corpus.jsonl', corpus)
            lines(home / 'data/test/questions.jsonl', questions)
            for arm in recompute.ARMS:
                calls = look if arm in recompute.AGENTS else [['answer', 1000, 10, 0, 1]]
                row = {'prediction': 'Red', 'answer_line': True, 'error': None, 'ms': 5, 'calls': calls,
                       'yuan': sum(map(recompute.cost, calls)), 'seen': ['W0001#0', 'W0003#0'],
                       **({'steps': steps(recompute.SEARCH[arm])} if arm in recompute.AGENTS else {})}
                lines(home / f'run/{arm}.jsonl', [{'id': q['id'], **row} for q in questions])
            command = ['recompute.py', '--records', str(home / 'run'), '--data', str(home / 'data'), '--score']
            with patch('sys.argv', command), contextlib.redirect_stdout(io.StringIO()) as shown:
                recompute.main()
            first, second = map(json.loads, (home / 'run/agentic_rag.jsonl').read_text(encoding='utf-8').splitlines())
        self.assertEqual((first['em'], first['recall'], second['em'], second['recall']), (1, 1, 0, 0))
        self.assertEqual((first['evidence'], first['evidence_full']), ([1, 1], [2, 2]))  # 摘录第 1 次就有，全文第 2 次才有
        self.assertEqual(second['evidence'], None)
        self.assertIn('0 处不一致', shown.getvalue())


class PublishedNumbersTest(unittest.TestCase):
    """results/summary.json 必须就是从记录里算出来的那些数。"""

    @classmethod
    def setUpClass(cls):
        cls.rows, summary = recompute.summarise(resamples=20)
        cls.summary = json.loads(json.dumps(recompute.rounded(summary)))
        cls.stored = json.loads((ROOT / 'results/summary.json').read_text(encoding='utf-8'))
        cls.first = recompute.compare_with_first_report(summary)

    def without_resampling(self, value):
        if isinstance(value, dict):
            skip = ('ci95', 'ci95_by_question', 'sign_flip_p', 'smallest_visible_diff', 'resamples', 'first_report')
            return {k: self.without_resampling(v) for k, v in value.items() if k not in skip}
        return value

    def test_summary_matches_the_records(self):
        self.assertEqual(self.without_resampling(self.summary), self.without_resampling(self.stored))

    def test_first_report_agrees(self):
        self.assertEqual((self.first['compared'], self.first['different']), (119, []))

    def test_five_hundred_two_hop_questions_each_answered_once_per_method(self):
        self.assertEqual({arm: len(t) for arm, t in self.rows.items()}, dict.fromkeys(recompute.ARMS, 500))
        self.assertEqual(self.stored['integrity']['by_hops'], {'2hop': 500})
        self.assertEqual(self.stored['integrity']['tune_test_shared_sub_questions'], 0)


if __name__ == '__main__':
    unittest.main()
