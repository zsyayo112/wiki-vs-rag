import unittest

from wiki_vs_rag.agent import OUT_OF_BUDGET, run_agent
from wiki_vs_rag.answer import final_answer, has_answer_line

from .helpers import FakeCtx, call

TOOLS = {'look': ('Look', {'type': 'object', 'properties': {'x': {'type': 'string'}}, 'required': ['x']},
                  lambda x: (f'saw {x}', [x]))}


class AgentLoopTest(unittest.TestCase):
    def test_stops_by_itself(self):
        ctx = FakeCtx({'tool_calls': [call('look', x='a')]}, {'content': 'ANSWER: a'})
        text, steps = run_agent(ctx, 'system', 'question', TOOLS)
        self.assertEqual(text, 'ANSWER: a')
        self.assertEqual(steps, [{'turn': 1, 'tool': 'look', 'args': {'x': 'a'}, 'chars': 5, 'refs': ['a']}])
        self.assertEqual([kw['purpose'] for _, kw in ctx.asked], ['step', 'step'])

    def test_sixteenth_call_is_refused_and_an_answer_is_demanded(self):
        ctx = FakeCtx({'tool_calls': [call('look', x=str(i)) for i in range(16)]}, {'content': 'ANSWER: z'})
        _, steps = run_agent(ctx, 'system', 'question', TOOLS)
        self.assertEqual([s.get('skipped', False) for s in steps], [False] * 15 + [True])
        self.assertEqual(steps[-1]['refs'], [])
        messages, options = ctx.asked[-1]
        self.assertEqual(messages[-1]['content'], OUT_OF_BUDGET)
        self.assertEqual(options['purpose'], 'answer')
        self.assertNotIn('tools', options)

    def test_twelve_turns_is_a_limit_of_its_own(self):
        ctx = FakeCtx(*[{'tool_calls': [call('look', x='a')]}] * 12, {'content': 'ANSWER: z'})
        _, steps = run_agent(ctx, 'system', 'question', TOOLS)
        self.assertEqual((len(steps), steps[-1]['turn']), (12, 12))
        self.assertEqual(ctx.asked[-1][1]['purpose'], 'answer')

    def test_bad_calls_are_reported_and_still_count(self):
        ctx = FakeCtx({'tool_calls': [call('nope', x='a'), call('look', raw='{bad'), call('look', y='a')]},
                      {'content': 'ANSWER: z'})
        _, steps = run_agent(ctx, 'system', 'question', TOOLS)
        unknown, broken, wrong = ctx.tool_results()
        self.assertIn("Unknown tool 'nope'", unknown)
        self.assertTrue(broken.startswith('Bad arguments for look'))
        self.assertTrue(wrong.startswith('Bad arguments for look'))
        self.assertEqual([s['args'] for s in steps], [{'x': 'a'}, '{bad', {'y': 'a'}])


class AnswerLineTest(unittest.TestCase):
    def test_last_answer_line_wins_and_is_cleaned(self):
        self.assertEqual(final_answer('ANSWER: a\n**ANSWER: Paris [1, 2].**'), 'Paris')

    def test_without_an_answer_line_the_last_line_is_used(self):
        self.assertEqual(final_answer('Thinking.\n\nParis.\n'), 'Paris')
        self.assertEqual(final_answer(None), '')

    def test_presence(self):
        self.assertTrue(has_answer_line('x\nanswer： y'))
        self.assertFalse(has_answer_line('no line here'))


if __name__ == '__main__':
    unittest.main()
