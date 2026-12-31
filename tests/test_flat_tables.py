"""拆成平铺表以后，算出来的数要和逐题记录、summary.json 一致。"""
import json
import statistics
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / 'results'
sys.path.insert(0, str(RESULTS))

import flat_tables  # noqa: E402


class FlatTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = json.loads((RESULTS / 'summary.json').read_text(encoding='utf-8'))
        cls.rows = {name: [dict(zip(head, row)) for row in rows]
                    for name, (head, rows) in flat_tables.tables(RESULTS / 'records').items()}

    def test_scores_and_costs_match_the_summary(self):
        for arm, want in self.summary['main'].items():
            mine = [r for r in self.rows['answers'] if r['arm'] == arm]
            self.assertEqual(len(mine), 500)
            self.assertAlmostEqual(statistics.fmean(r['f1'] for r in mine), want['f1'], delta=1e-6)
            self.assertAlmostEqual(statistics.fmean(r['yuan'] for r in mine), want['yuan']['mean'], delta=1e-6)

    def test_stop_reasons_match_the_summary(self):
        for arm in ('agentic_rag', 'wiki'):
            stops = Counter(r['stop'] for r in self.rows['answers'] if r['arm'] == arm)
            want = self.summary['budget'][arm]
            self.assertEqual({k: stops[k] for k in ('answered', 'turn_limit', 'call_limit')},
                             {k: want[k]['n'] for k in ('answered', 'turn_limit', 'call_limit')})

    def test_every_call_and_step_is_kept(self):
        spent, steps = defaultdict(float), Counter()
        for c in self.rows['calls']:
            spent[c['arm'], c['id']] += c['yuan']
        for s in self.rows['steps']:
            steps[s['arm'], s['id']] += 1
        for r in self.rows['answers']:
            self.assertAlmostEqual(spent[r['arm'], r['id']], r['yuan'], places=6)
            self.assertEqual(steps[r['arm'], r['id']], r['tool_calls'])


if __name__ == '__main__':
    unittest.main()
