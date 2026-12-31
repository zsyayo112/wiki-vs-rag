"""文档里的数字必须和 results/ 里的一致，仓库里不能混进本机信息。"""
import json
import re
import unittest

from . import ROOT

DATA = {'S': json.loads((ROOT / 'results/summary.json').read_text(encoding='utf-8')),
        'A': json.loads((ROOT / 'results/aggregates.json').read_text(encoding='utf-8'))}
MARK = re.compile(r'〔([^〕]+)〕')
NUMBER = re.compile(r'(?<![A-Za-z0-9.,§#-])−?\d+(?:,\d{3})*(?:\.\d+)?%?')


def read(name):
    return (ROOT / name).read_text(encoding='utf-8')


def look_up(tag, path):
    value = DATA[tag]
    for key in path.split('.'):
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def values(source):
    """'S main.wiki.f1；pairs.wiki-rag.ci95' -> [0.72, 0.129, 0.235]。认识加减乘除和直接写出的数。"""
    out, tag = [], None
    for part in source.split('；'):
        words = part.split()
        if words[0] in DATA:
            tag = words.pop(0)
        if len(words) == 1 and not re.fullmatch(r'[\d.]+', words[0]):
            found = look_up(tag, words[0])
            out.extend(found if isinstance(found, list) else [found])
        else:
            number = lambda w: w if w in '+-*/' or re.fullmatch(r'[\d.]+', w) else repr(look_up(tag, w))
            out.append(eval(' '.join(map(number, words)), {'__builtins__': {}}))
    return out


def same(written, before, value):
    """文中写的数，是不是这个值按同样的位数取整的结果。"""
    digits = written.replace(',', '').replace('−', '-')
    if digits.endswith('%'):
        digits, value = digits[:-1], value * 100
    if before.rstrip().endswith('<'):
        return value < float(digits)
    return float(f"{value:.{len(digits.partition('.')[2])}f}") == float(digits)


def cited(text):
    """每个标了 S 或 A 的数：(文中写法, 前文, 值, 整行)。"""
    for line in text.splitlines():
        start = 0
        for mark in MARK.finditer(line):
            words, start_here, start = mark.group(1), start, mark.end()
            if words[0] not in DATA:
                continue
            wanted = values(words)
            if not all(isinstance(v, (int, float)) for v in wanted):  # 日期、整块的表：只检查字段存在
                continue
            numbers = list(NUMBER.finditer(line, start_here, mark.start()))[-len(wanted):]
            if len(numbers) < len(wanted):
                raise ValueError(f'出处比数字多：{line}')
            for number, value in zip(numbers, wanted):
                yield number.group(), line[:number.start()], value, line


class NumbersTest(unittest.TestCase):
    def test_every_cited_number_matches_its_field(self):
        for name, least in (('docs/claims.md', 80), ('docs/facts.zh-CN.md', 150)):
            count = 0
            for written, before, value, line in cited(read(name)):
                count += 1
                with self.subTest(file=name, line=line[:80], written=written):
                    self.assertTrue(same(written, before, value), f'文中 {written}，数据 {value}')
            self.assertGreater(count, least)

    def test_every_number_in_the_readmes_is_listed(self):
        bare = lambda text: {n.lstrip('−') for n in NUMBER.findall(text)}
        listed = bare(MARK.sub('', read('docs/claims.md')))
        for name in ('README.md', 'README.en.md'):
            text = re.sub(r'```.*?```', '', read(name), flags=re.S)  # 命令
            text = re.sub(r'\]\([^)]*\)|arXiv:[\d.]+|`[^`]*`|CC BY 4\.0', ']', text)  # 链接、论文编号、代码、许可证
            with self.subTest(file=name):
                self.assertEqual(sorted(bare(text) - listed), [])


class PrivacyTest(unittest.TestCase):
    """只查通用的样子：本机路径、邮箱、手机号、密钥。"""

    def test_nothing_personal_in_the_repository(self):
        patterns = {'本机路径': r'/ho' r'me/\w|/mn' r't/[a-z]/|[A-Z]:[\\/]Us' r'ers', '邮箱': r'\w@\w[\w-]*\.\w',
                    '手机号': r'(?<![\d.])1[3-9]\d{9}(?!\d)', '密钥': r'\bsk-[A-Za-z0-9]{8}'}
        skip = {'.git', '.source', '.source.copy.log', 'lab', '__pycache__', '.venv'}
        for path in ROOT.rglob('*'):
            if path.is_dir() or path.suffix == '.png' or skip & set(path.relative_to(ROOT).parts):
                continue
            text = path.read_text(encoding='utf-8')
            for name, pattern in patterns.items():
                with self.subTest(file=str(path.relative_to(ROOT)), kind=name):
                    self.assertIsNone(re.search(pattern, text))


if __name__ == '__main__':
    unittest.main()
