import hashlib
import tempfile
import unittest
from pathlib import Path

from wiki_vs_rag import agent, data
from wiki_vs_rag.arms import agentic_rag, closed, rag, wiki
from wiki_vs_rag.wiki import compile as compiler


class DataTest(unittest.TestCase):
    def test_same_text_is_kept_once_and_different_text_gets_its_own_number(self):
        plain = {'title': 'City', 'paragraph_text': 'History', 'is_supporting': False}
        gold = {'title': 'City', 'paragraph_text': 'Music', 'is_supporting': True}
        item = {'id': '2hop__1_2', 'answerable': True, 'question': 'What?', 'answer': 'Song',
                'answer_aliases': ['Tune', 'Song'], 'paragraphs': [plain, gold, plain]}
        corpus, questions = data.build([item])
        self.assertEqual(corpus, [{'ref': 'W0001#0', 'title': 'City', 'text': 'History'},
                                  {'ref': 'W0001#1', 'title': 'City', 'text': 'Music'}])
        self.assertEqual(questions, [{'id': '2hop__1_2', 'question': 'What?', 'answers': ['Song', 'Tune'],
                                      'supporting': ['W0001#1']}])

    def test_a_changed_source_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'raw.jsonl'
            path.write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                data.download(path)


class PromptTest(unittest.TestCase):
    """正式跑分时用的提示词的 SHA-256。改了提示词，就不再是同一个实验。"""

    def test_prompts_are_the_ones_that_produced_the_records(self):
        used = {
            closed.SYSTEM: 'bd54efef347ec69a23d03d07756e751b4cc84b2ec9684376e4b0e286e92427c7',
            rag.SYSTEM: '79d7eec7af2e6d4b9770b047642ac62b86fe30d5a7ee7ad386041466f83ae053',
            agentic_rag.SYSTEM: 'eb8fef3404be49e9541b576bef50afba51ae2fbc937bd657545dc194c574f9a5',
            wiki.SYSTEM: 'ba32fb1c84dc60276a8b7e37322c95e58744dae04f199458a9dbf5fa24d1cf26',
            agent.OUT_OF_BUDGET: '758e82c6a943aa6d0f20f202a93b58654545d9d4c2834aa6ae35380f9edddf88',
            compiler.MAP: 'ee3c0e43588fbb051a4328e0fef65a5e08a92d60c221dc7e16968f1641663bef',
            compiler.MERGE: '7c21a1633772da6c1217db4e209d4f5ac12fbc3c663a9a8ac9e2552c6233eb07',
        }
        for text, digest in used.items():
            with self.subTest(text=text[:40]):
                self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), digest)

    def test_recipe_recorded_with_the_frozen_wiki(self):
        self.assertEqual(compiler.RECIPE, '9b65609d9db0f42faf8790232393909604100c5047f541b158ca5bdb066f88fa')


if __name__ == '__main__':
    unittest.main()
