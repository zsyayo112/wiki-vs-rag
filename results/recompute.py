#!/usr/bin/env python3
"""从逐题记录重算 README 和文章里的数字，写进 results/summary.json。

    python results/recompute.py                      只读本目录。只用标准库，不联网，不用密钥，半分钟以内
    python results/recompute.py --data lab/data/musique  再用重建出来的 MuSiQue 重新判分，核对记录里的得分

记录里只有题号、我们自己的输出、得分和编号，没有 MuSiQue 原文。
要连判分一起核对，先运行 PYTHONPATH=src python -m wiki_vs_rag.data，从公开来源重建题目和段落。
自己新跑了一遍四种方法的话，加 --records <目录> --data <数据> --score 给新记录补上得分再汇总。
"""
import argparse
import json
import math
import random
import re
import statistics
import string
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ('closed', 'rag', 'agentic_rag', 'wiki')
AGENTS = ('agentic_rag', 'wiki')
PAIRS = (('wiki', 'rag'), ('agentic_rag', 'rag'), ('wiki', 'agentic_rag'))
SEARCH = {'agentic_rag': 'search', 'wiki': 'search_wiki'}
MAX_CALLS, MAX_TURNS = 15, 12
EXCERPT = 240  # 搜原文时每段先显示这么多字
# 标价，元 / 百万 token（输入，输出）。step 和 answer 是答题模型，rerank 是重排，embed 是查询向量化。
PRICE = {'step': (0.8, 2.7), 'answer': (0.8, 2.7), 'rerank': (0.5, 0.0), 'embed': (0.5, 0.0)}
CACHED_RATE = 0.2  # 命中缓存的输入按标价的两成估算
RESAMPLES, SEED = 10_000, 20261230


# ---------- 判分 ----------

def normalise(text):
    """SQuAD / HotpotQA 的规范化：小写，去标点，去 a、an、the，合并空格。"""
    text = ''.join(c for c in text.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def exact_match(prediction, answers):
    return max(float(normalise(prediction) == normalise(a)) for a in answers)


def token_f1(prediction, answers):
    best = 0.0
    for answer in answers:
        a, b = normalise(prediction), normalise(answer)
        if a != b and {a, b} & {'yes', 'no', 'noanswer'}:
            continue
        x, y = a.split(), b.split()
        same = sum((Counter(x) & Counter(y)).values())
        if same:
            best = max(best, 2 * same / (len(x) + len(y)))
    return best


def group_by_shared_passages(supporting):
    """共用任何一段依据的题归到一组。{题号: [段落编号]} -> {题号: 组号}，组号按首次出现排。"""
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for refs in supporting.values():
        for ref in refs[1:]:
            parent[root(ref)] = root(refs[0])
    numbers = {}
    return {qid: numbers.setdefault(root(refs[0]), len(numbers)) for qid, refs in supporting.items()}


# ---------- 统计 ----------

def percentile(values, p):
    """排好序后在 p*(n-1) 处线性插值。"""
    values = sorted(values)
    pos = p * (len(values) - 1)
    low = int(pos)
    return values[low] + (pos - low) * (values[math.ceil(pos)] - values[low])


def mcnemar(wins, losses):
    """只看两边对错不同的题，双侧精确检验。"""
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def bootstrap(units, resamples, seed=SEED):
    """units 是 [(分子, 分母)]，每组一个，整组整组地重抽。返回每次重抽的比值。

    平均差的分子是组内差值之和，分母是题数。两个数放进一个复数里一起加，快很多。
    """
    rng, pool, out = random.Random(seed), [complex(a, b) for a, b in units], []
    for _ in range(resamples):
        total = sum(rng.choices(pool, k=len(pool)))
        if total.imag:
            out.append(total.real / total.imag)
    return out


def interval(values):
    return [percentile(values, 0.025), percentile(values, 0.975)]


def sign_flip(sums, resamples, seed=SEED):
    """按组随机翻转差值的正负号，看多大比例能翻出不小于实测的差。"""
    rng = random.Random(seed)
    total = sum(sums)
    observed, picks, hits = abs(total) - 1e-12, range(len(sums)), 0
    for _ in range(resamples):
        bits = rng.getrandbits(len(sums))
        kept = sum(sums[j] for j in picks if bits >> j & 1)
        hits += abs(2 * kept - total) >= observed
    return (hits + 1) / (resamples + 1)


def compare(left, right, resamples=RESAMPLES, full=False):
    """成对比较，左减右。区间按组重抽；full 时再给按题重抽的区间和符号翻转检验。"""
    ids = list(left)
    diff = {i: left[i]['f1'] - right[i]['f1'] for i in ids}
    groups = defaultdict(list)
    for i in ids:
        groups[left[i]['group']].append(diff[i])
    by_group = bootstrap([(sum(d), len(d)) for d in groups.values()], resamples)
    wins = sum(left[i]['em'] > right[i]['em'] for i in ids)
    losses = sum(left[i]['em'] < right[i]['em'] for i in ids)
    better, worse = (sum(s * d > 1e-9 for d in diff.values()) for s in (1, -1))
    out = {
        'n': len(ids), 'groups': len(groups), 'f1_diff': statistics.fmean(diff.values()), 'ci95': interval(by_group),
        'f1_better': better, 'f1_worse': worse, 'f1_same': len(ids) - better - worse, 'worse_share': worse / len(ids),
        'em_wins': wins, 'em_losses': losses, 'mcnemar_p': mcnemar(wins, losses),
    }
    if full:
        out['ci95_by_question'] = interval(bootstrap([(d, 1) for d in diff.values()], resamples))
        out['sign_flip_p'] = sign_flip([sum(d) for d in groups.values()], resamples)
        # 八成把握能看出来的最小差距：2.8 倍标准误
        out['smallest_visible_diff'] = 2.8016 * statistics.stdev(by_group)
    return out


def share_of_gain(rows, resamples=RESAMPLES):
    """Wiki 比单次 RAG 多出来的 F1 里，同预算查原文的 agent 能拿到几成。"""
    groups = defaultdict(lambda: [0.0, 0.0])
    for i, w in rows['wiki'].items():
        r = rows['rag'][i]['f1']
        groups[w['group']][0] += rows['agentic_rag'][i]['f1'] - r
        groups[w['group']][1] += w['f1'] - r
    units = list(groups.values())
    if not sum(b for _, b in units):
        return None
    return {'share': sum(a for a, _ in units) / sum(b for _, b in units), 'ci95': interval(bootstrap(units, resamples))}


# ---------- 花费和步骤 ----------

def cost(call, cached=False):
    kind, tokens_in, tokens_out, hit, _ = call
    price_in, price_out = PRICE[kind]
    full = tokens_in - (hit * (1 - CACHED_RATE) if cached else 0)
    return (full * price_in + tokens_out * price_out) / 1e6


def is_chat(call):
    return call[0] in ('step', 'answer')


def stop_reason(row):
    """agent 是怎么停的：自己作答，还是撞到上限后被要求立刻作答。"""
    if row['error']:
        return 'error'
    if row['calls'][-1][0] != 'answer':
        return 'answered'
    return 'turn_limit' if sum(c[0] == 'step' for c in row['calls']) == MAX_TURNS else 'call_limit'


def forced(row):
    return stop_reason(row) in ('turn_limit', 'call_limit')


def turns(row):
    """把流水按轮切开：每次调模型开始新的一轮，后面跟着这一轮的检索。"""
    out = []
    for call in row['calls']:
        if is_chat(call):
            out.append([])
        out[-1].append(call)
    return out


def possible_turns(row, search_tool):
    """每次工具调用可能属于哪一轮。记录里没有直接存轮次，用"每轮重排几次 = 每轮搜索几次"反推。"""
    rounds, steps = turns(row)[:-1], row['steps']
    reranks = [sum(c[0] == 'rerank' for c in r) for r in rounds]
    before = [0]
    for j, step in enumerate(steps):
        before.append(before[-1] + (step['tool'] == search_tool and j < MAX_CALLS))
    ahead = [{0}]
    for want in reranks:
        ahead.append({q for p in ahead[-1] for q in range(p + 1, len(steps) + 1) if before[q] - before[p] == want})
    if len(steps) not in ahead[-1]:
        raise ValueError(f"{row['id']} 的步骤和流水对不上")
    good, found = {len(steps)}, [set() for _ in steps]
    for t in range(len(rounds) - 1, -1, -1):
        edges = [(p, q) for p in ahead[t] for q in good if q > p and before[q] - before[p] == reranks[t]]
        good = {p for p, _ in edges}
        for p, q in edges:
            for j in range(p, q):
                found[j].add(t)
    return found


def needed_cost(row, step, search_tool, pick):
    """假如第 step 次工具调用后依据就齐了：花到那一轮结束，再加一次作答。返回（元，之后还有几轮）。"""
    rounds = turns(row)
    t = pick(possible_turns(row, search_tool)[step - 1])
    spent = sum(cost(c) for r in rounds[:t + 1] for c in r) + cost(rounds[t + 1][0])
    return spent, len(rounds) - 2 - t


# ---------- 用重建的数据核对 ----------

def evidence_from_lengths(row, gold, title_chars, text_chars, per_search=5, excerpt=EXCERPT):
    """查原文的 agent：依据在第几次工具调用时全部露过面。返回（按摘录算，按全文算），各是 [最早, 最晚] 或 None。

    当时没有存每次搜到了哪几段，只存了结果的字数和各段首次出现的先后。
    用字数反推每一步新出现了几段。多数题只有一种可能，其余给出范围。
    """
    seen, steps = row['seen'], row['steps']
    place = {ref: i for i, ref in enumerate(seen)}

    def entry(ref):  # "[1] 编号 标题\n正文前 240 字…"
        body = text_chars[ref]
        return 6 + len(ref) + title_chars[ref] + (excerpt + 1 if body > excerpt else body)

    sums = [[1] + [0] * per_search]  # sums[p][c]：前 p 段里挑 c 段，字数之和的所有可能，用二进制位存
    for ref in seen:
        last, size = sums[-1], entry(ref)
        sums.append([last[c] | (last[c - 1] << size if c else 0) for c in range(per_search + 1)])

    def moves(step, p):
        if step.get('skipped') or step['tool'] not in ('search', 'open_passage'):
            return [p]
        if step['tool'] == 'open_passage':
            ref = opened(step)
            if ref is None:
                return [p]
            return [max(p, place[ref] + 1)] if place.get(ref, p + 1) <= p else []
        out = []
        for new in range(min(per_search, len(seen) - p) + 1):
            old = per_search - new
            if old > p:
                continue
            note = len(f'\n\nPreviously seen passages: {old}/{per_search}.') if old else 0
            rest = step['chars'] - note - 2 * (per_search - 1) - sum(map(entry, seen[p:p + new]))
            if rest >= 0 and sums[p][old] >> rest & 1:
                out.append(p + new)
        return out

    def opened(step):
        ref = step['args'].get('ref') if isinstance(step['args'], dict) else None
        ref = ref.strip('[] ') if isinstance(ref, str) else None
        if ref in text_chars and step['chars'] == len(ref) + 2 + title_chars[ref] + text_chars[ref]:
            return ref
        return None

    ahead, edges = [{0}], []
    for step in steps:
        edges.append([(p, q) for p in ahead[-1] for q in moves(step, p)])
        ahead.append({q for _, q in edges[-1]})
    good = {len(seen)}
    for j in range(len(steps) - 1, -1, -1):
        edges[j] = [(p, q) for p, q in edges[j] if q in good]
        good = {p for p, _ in edges[j]}
    if steps and good != {0}:
        raise ValueError(f"{row['id']} 的结果字数对不上")

    def first_shown(ref):
        at = [j + 1 for j, e in enumerate(edges) if any(p <= place[ref] < q for p, q in e)]
        return [at[0], at[-1]]

    def first_full(ref):
        by_open = [j + 1 for j, s in enumerate(steps)
                   if s['tool'] == 'open_passage' and not s.get('skipped') and opened(s) == ref]
        options = ([first_shown(ref)] if text_chars[ref] <= excerpt else []) + [[j, j] for j in by_open[:1]]
        return [min(o[k] for o in options) for k in (0, 1)] if options else None

    if not all(g in place for g in gold):
        return None, None
    shown, full = [first_shown(g) for g in gold], [first_full(g) for g in gold]
    both = [max(s[k] for s in shown) for k in (0, 1)]
    return both, None if None in full else [max(s[k] for s in full) for k in (0, 1)]


def evidence_from_refs(row, gold, counts=lambda step, ref: True):
    """每一步都存了编号的记录：从第几次工具调用起凑齐依据。

    查 Wiki 的 agent，一步的编号是打开的页面引用的段落，或者直接打开的原文。
    """
    have = set()
    for j, step in enumerate(row['steps'], 1):
        have.update(ref for ref in step.get('refs', ()) if counts(step, ref))
        if set(gold) <= have:
            return [j, j]
    return None


def scores_from_source(rows, folder):
    """用重建的题目和段落重新算出每条记录的得分、分组和依据齐全的步数。返回 {方法: {题号: 字段}}。"""
    def read(name):
        with (folder / name).open(encoding='utf-8') as f:
            return [json.loads(x) for x in f if x.strip()]
    questions = {q['id']: q for q in read('questions.jsonl')}
    corpus = {p['ref']: p for p in read('corpus.jsonl')}
    title_chars = {r: len(p['title']) for r, p in corpus.items()}
    text_chars = {r: len(p['text']) for r, p in corpus.items()}
    groups = group_by_shared_passages({i: q['supporting'] for i, q in questions.items()})
    out = {}
    for arm, table in rows.items():
        out[arm] = {}
        for i, row in table.items():
            gold, answers = questions[i]['supporting'], questions[i]['answers']
            got = {'group': groups[i], 'recall': len(set(gold) & set(row['seen'])) / len(set(gold)),
                   'em': 0.0 if row['error'] else exact_match(row['prediction'], answers),
                   'f1': 0.0 if row['error'] else token_f1(row['prediction'], answers)}
            if arm == 'agentic_rag':
                whole = lambda step, ref: step['tool'] == 'open_passage' or text_chars[ref] <= EXCERPT
                if row['error']:
                    found = None, None
                elif all('refs' in s for s in row['steps']):  # 自己新跑的记录
                    found = evidence_from_refs(row, gold), evidence_from_refs(row, gold, whole)
                else:
                    found = evidence_from_lengths(row, gold, title_chars, text_chars)
                got['evidence'], got['evidence_full'] = found
            elif arm == 'wiki':
                got['evidence'] = evidence_from_refs(row, gold)
            out[arm][i] = got
    return out


def check_against_source(rows, folder):
    wrong, checked = [], 0
    for arm, table in scores_from_source(rows, folder).items():
        for i, fields in table.items():
            for key, value in fields.items():
                checked += 1
                stored = rows[arm][i][key]
                if not (abs(stored - value) < 1e-9 if isinstance(value, float) else stored == value):
                    wrong.append(f'{arm} {i} {key}：记录 {stored}，重算 {value}')
    return checked, wrong


# ---------- 汇总 ----------

def load_records(folder, arms=ARMS):
    rows = {}
    for arm in arms:
        with (folder / f'{arm}.jsonl').open(encoding='utf-8') as f:
            listed = [json.loads(x) for x in f if x.strip()]
        rows[arm] = {r['id']: r for r in listed}
        if len(rows[arm]) != len(listed):
            raise ValueError(f'{arm} 有重复的题号')
        if rows[arm].keys() != rows[arms[0]].keys():
            raise ValueError(f'{arm} 的题号和其他方法不一致')
        for r in listed:
            if abs(sum(map(cost, r['calls'])) - r['yuan']) > 1e-6:
                raise ValueError(f"{arm} {r['id']} 的花费和流水对不上")
    return rows


def spread(values):
    values = list(values)
    return {'mean': statistics.fmean(values), 'p50': percentile(values, 0.5), 'p95': percentile(values, 0.95)}


def quality(rows):
    rows = list(rows)
    mean = lambda key: statistics.fmean(r[key] for r in rows) if rows else None
    return {'n': len(rows), 'em': mean('em'), 'f1': mean('f1')}


def main_table(rows):
    out = {}
    for arm in ARMS:
        r = list(rows[arm].values())
        out[arm] = {**quality(r), 'errors': sum(x['error'] is not None for x in r),
                    'recall': statistics.fmean(x['recall'] for x in r),
                    'all_found': statistics.fmean(x['recall'] == 1 for x in r),
                    'yuan': spread(x['yuan'] for x in r), 'total_yuan': math.fsum(x['yuan'] for x in r),
                    'seconds': spread(x['ms'] / 1000 for x in r),
                    'chat_calls': spread(sum(map(is_chat, x['calls'])) for x in r)}
    return out


def cost_table(rows):
    out = {}
    for arm in ARMS:
        r = list(rows[arm].values())
        n = len(r)
        calls = [c for x in r for c in x['calls']]
        chats = [c for c in calls if is_chat(c)]
        total = sum(map(cost, calls))
        chat_in = sum(c[1] for c in chats)
        last_in = sum([c for c in x['calls'] if is_chat(c)][-1][1] for x in r)
        parts = {'chat_in': sum(c[1] for c in chats) * 0.8e-6, 'chat_out': sum(c[2] for c in chats) * 2.7e-6,
                 'rerank': sum(cost(c) for c in calls if c[0] == 'rerank'),
                 'embed': sum(cost(c) for c in calls if c[0] == 'embed')}
        out[arm] = {'yuan': total / n, 'yuan_if_cached': sum(cost(c, True) for c in calls) / n,
                    'chat_calls': len(chats) / n, 'chat_in_tokens': chat_in / n, 'last_in_tokens': last_in / n,
                    'resent_share': 1 - last_in / chat_in, 'cached_share': sum(c[3] for c in chats) / chat_in,
                    'searches': sum(c[0] == 'rerank' for c in calls) / n,
                    'rerank_tokens': sum(c[1] for c in calls if c[0] == 'rerank') / n,
                    'share': {k: v / total for k, v in parts.items()}}
    return out


def budget_table(rows, resamples):
    out = {}
    for arm in AGENTS:
        groups = defaultdict(list)
        for r in rows[arm].values():
            groups[stop_reason(r)].append(r)
            if forced(r):
                groups['forced'].append(r)
        out[arm] = {}
        for name, r in sorted(groups.items()):
            out[arm][name] = {**quality(r), 'share': len(r) / len(rows[arm]),
                              'yuan': statistics.fmean(x['yuan'] for x in r),
                              'seconds': statistics.fmean(x['ms'] / 1000 for x in r)}
        if 'turn_limit' in out[arm]:
            out[arm]['turn_limit']['also_used_all_calls'] = sum(len(r['steps']) >= MAX_CALLS for r in groups['turn_limit'])
        if 'forced' in out[arm]:
            out[arm]['forced']['had_all_evidence'] = sum(r['recall'] == 1 for r in groups['forced'])
    hit = {arm: {i for i, r in rows[arm].items() if forced(r)} for arm in AGENTS}
    errors = {i for arm in AGENTS for i, r in rows[arm].items() if r['error']}
    either = hit['wiki'] | hit['agentic_rag']
    subsets = {'neither': rows['wiki'].keys() - either - errors, 'either': either,
               'both': hit['wiki'] & hit['agentic_rag']}
    out['subsets'] = {}
    for name, ids in subsets.items():
        if not ids:
            continue
        part = {arm: {i: r for i, r in rows[arm].items() if i in ids} for arm in ARMS}
        out['subsets'][name] = {'n': len(ids), 'f1': {arm: quality(part[arm].values())['f1'] for arm in ARMS},
                                'pairs': {f'{a}-{b}': compare(part[a], part[b], resamples) for a, b in PAIRS
                                          if name == 'neither' or (a, b) == ('wiki', 'agentic_rag')}}
    return out


def evidence_table(rows, key, arm):
    """依据齐了以后又花了多少。lo 按最早可能的步数算，hi 按最晚可能的步数算。"""
    table = rows[arm]
    done = [r for r in table.values() if not r['error'] and r[key]]
    if not done:
        return {'complete': 0, 'complete_share': 0.0}
    actual = math.fsum(r['yuan'] for r in done)
    everything = math.fsum(r['yuan'] for r in table.values())
    out = {'complete': len(done), 'complete_share': len(done) / len(table),
           'exact_step': sum(r[key][0] == r[key][1] for r in done),
           'f1_complete': quality(done)['f1'],
           'f1_incomplete': quality(r for r in table.values() if r['error'] or not r[key])['f1']}
    for name, k, pick in (('lo', 0, min), ('hi', 1, max)):
        need = [needed_cost(r, r[key][k], SEARCH[arm], pick) for r in done]
        spent = math.fsum(y for y, _ in need)
        after = [min(MAX_CALLS, len(r['steps'])) - r[key][k] for r in done]
        out[name] = {'step': spread(r[key][k] for r in done), 'within_2_calls': sum(r[key][k] <= 2 for r in done),
                     'calls_after': spread(after), 'turns_after_mean': statistics.fmean(t for _, t in need),
                     'share_spent_after': 1 - spent / actual,
                     'floor_yuan_all': (everything - actual + spent) / len(table),
                     'saving_upper_bound_all': (actual - spent) / everything}
    return out


def sensitivity(rows, resamples):
    keep = lambda ids: {arm: {i: r for i, r in rows[arm].items() if i in ids} for arm in ARMS}
    ids = set(rows['wiki'])
    errors = {i for i, r in rows['agentic_rag'].items() if r['error']}
    cut = {i for i, r in rows['rag'].items() if not r['answer_line']}
    clean = keep(ids - errors)
    lifted = {i: {**r, 'em': 1.0, 'f1': 1.0} if i in errors else r for i, r in rows['agentic_rag'].items()}
    whole = keep(ids - cut)
    return {
        'agentic_errors': len(errors),
        'without_errors': {**compare(clean['wiki'], clean['agentic_rag'], resamples),
                           'em': {a: quality(clean[a].values())['em'] for a in AGENTS}},
        'errors_counted_right': {**compare(rows['wiki'], lifted, resamples), 'em_agentic_rag': quality(lifted.values())['em']},
        'no_answer_line': {arm: sum(not r['answer_line'] and not r['error'] for r in rows[arm].values()) for arm in ARMS},
        'without_cut_off_rag': {f'{a}-{b}': compare(whole[a], whole[b], resamples) for a, b in PAIRS[:2]},
    }


def integrity(rows, tune):
    hops = lambda ids: {h for i in ids for h in i.split('__')[1].split('_')}
    test_ids, tune_ids = set(rows['wiki']), {r['id'] for r in tune}
    sizes = Counter(Counter(r['group'] for r in rows['wiki'].values()).values())
    return {'questions': len(test_ids), 'by_hops': dict(Counter(i[:4] for i in test_ids)),
            'groups': sum(sizes.values()), 'group_sizes': {str(k): v for k, v in sorted(sizes.items())},
            'distinct_second_hops': len({i.split('__')[1].split('_')[1] for i in test_ids}),
            'tune_questions': len(tune_ids), 'tune_test_shared_ids': len(test_ids & tune_ids),
            'tune_test_shared_sub_questions': len(hops(test_ids) & hops(tune_ids))}


def tune_table(tune):
    arms = defaultdict(list)
    for r in tune:
        arms[r['arm']].append(r)
    return {arm: {**quality(r), 'forced': sum(x['forced'] for x in r)} for arm, r in arms.items()}


def summarise(records=HERE / 'records', resamples=RESAMPLES):
    rows, tune = load_records(records), []
    if (records / 'tune.jsonl').exists():
        with (records / 'tune.jsonl').open(encoding='utf-8') as f:
            tune = [json.loads(x) for x in f if x.strip()]
    return rows, {
        'resamples': resamples, 'seed': SEED,
        'integrity': integrity(rows, tune),
        'main': main_table(rows),
        'pairs': {f'{a}-{b}': compare(rows[a], rows[b], resamples, full=True) for a, b in PAIRS},
        'share_of_gain': share_of_gain(rows, resamples),
        'budget': budget_table(rows, resamples),
        'sensitivity': sensitivity(rows, resamples),
        'evidence': {'agentic_rag': evidence_table(rows, 'evidence', 'agentic_rag'),
                     'agentic_rag_full_text': evidence_table(rows, 'evidence_full', 'agentic_rag'),
                     'wiki': evidence_table(rows, 'evidence', 'wiki')},
        'cost': cost_table(rows),
        'tune': tune_table(tune),
    }


def look_up(data, path):
    """'main.wiki.f1'、'pairs.wiki-rag.ci95.0' 这样的路径。"""
    for key in path.split('.'):
        data = data[int(key)] if isinstance(data, list) else data[key]
    return data


def compare_with_first_report(summary):
    """和作者第一份报告里的表逐个比。允许的误差是那份表最后一位的一半。

    重抽样的区间端点换个随机种子就会动一点，不算对错，只报最大差多少。
    """
    with (HERE / 'first_report.json').open(encoding='utf-8') as f:
        reported = json.load(f)['values']
    different, gaps = [], []
    for path, text in reported.items():
        value = look_up(summary, path)
        if 'ci95' in path:
            gaps.append(abs(value - float(text)))
            continue
        number, _, exponent = text.partition('e')
        digits = len(number.partition('.')[2]) - int(exponent or 0)
        if abs(value - float(text)) > 0.5000001 * 10.0 ** -digits:
            different.append({'path': path, 'first_report': text, 'recomputed': value})
    return {'compared': len(reported) - len(gaps), 'different': different,
            'resampled_endpoints': len(gaps), 'resampled_largest_gap': max(gaps)}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    return float(f'{value:.6g}') if isinstance(value, float) else value


NAMES = {'closed': '闭卷', 'rag': '单次 RAG', 'agentic_rag': '同预算 RAG', 'wiki': 'Wiki',
         'answered': '自行作答', 'turn_limit': '先达到 12 轮', 'call_limit': '先达到 15 次', 'forced': '达到上限合计', 'error': '报错'}


def span(low, high, style):
    return '～'.join(dict.fromkeys((format(low, style), format(high, style))))


def show(summary):
    line = lambda *cells: print('  ' + '  '.join(str(c) for c in cells))
    print(f"\n主结果（{summary['integrity']['questions']} 题，按共用依据分成 {summary['integrity']['groups']} 组）")
    for arm, m in summary['main'].items():
        line(NAMES[arm], f"EM {m['em']:.4f}", f"F1 {m['f1']:.4f}", f"依据齐全 {m['all_found']:.1%}",
             f"每题 {m['yuan']['mean']:.4f} 元", f"{m['seconds']['mean']:.1f} 秒", f"调模型 {m['chat_calls']['mean']:.2f} 次")
    print('\n成对比较（左减右，区间按组重抽）')
    for name, p in summary['pairs'].items():
        a, b = name.split('-')
        line(f'{NAMES[a]} 减 {NAMES[b]}', f"F1 {p['f1_diff']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]",
             f"更高 {p['f1_better']} 题，更低 {p['f1_worse']} 题", f"EM {p['em_wins']} 胜 {p['em_losses']} 负，p = {p['mcnemar_p']:.2g}")
    print('\n是否达到查询上限')
    for arm in AGENTS:
        for name, g in summary['budget'][arm].items():
            line(NAMES[arm], NAMES[name], f"{g['n']} 题（{g['share']:.1%}）", f"F1 {g['f1']:.4f}", f"每题 {g['yuan']:.4f} 元")
    for name, label in (('neither', '双方均未达到'), ('either', '至少一方达到'), ('both', '双方均达到')):
        s = summary['budget']['subsets'].get(name)
        if not s:
            continue
        p = s['pairs']['wiki-agentic_rag']
        line(label, f"{s['n']} 题", f"Wiki 减同预算 RAG：F1 {p['f1_diff']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]")
    print('\n获得全部依据之后（事后增加的探索性分析，为上限估计，不是实测的节省）')
    for name, label in (('agentic_rag', '同预算 RAG（按摘录算）'), ('agentic_rag_full_text', '同预算 RAG（按全文算）'), ('wiki', 'Wiki')):
        e = summary['evidence'][name]
        if not e['complete']:
            line(label, '没有一题获得全部依据')
            continue
        line(label, f"{e['complete']} 题获得全部依据", f"中位数为第 {e['lo']['step']['p50']:g} 次调用",
             f"此后平均再调用 {span(e['hi']['calls_after']['mean'], e['lo']['calls_after']['mean'], '.1f')} 次",
             f"这些题 {span(e['hi']['share_spent_after'], e['lo']['share_spent_after'], '.0%')} 的费用产生于此后")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--records', type=Path, default=HERE / 'records')
    parser.add_argument('--data', type=Path, help='重建出来的 MuSiQue 目录，里面有 test/questions.jsonl 和 test/corpus.jsonl')
    parser.add_argument('--score', action='store_true', help='按 --data 给 --records 里的记录写上得分')
    args = parser.parse_args()
    published = args.records.resolve() == HERE / 'records'
    if args.score:
        if published or not args.data:
            parser.error('--score 要和 --records、--data 一起用，而且不改动随仓库发布的记录')
        rows = load_records(args.records)
        for arm, table in scores_from_source(rows, args.data / 'test').items():
            with (args.records / f'{arm}.jsonl').open('w', encoding='utf-8') as f:
                for i, row in rows[arm].items():
                    f.write(json.dumps({**row, **table[i]}, ensure_ascii=False) + '\n')
    rows, summary = summarise(args.records)
    show(summary)
    if published:
        check = summary['first_report'] = compare_with_first_report(summary)
        print(f"\n与作者最初的报告比对 {check['compared']} 个数，不一致 {len(check['different'])} 个；"
              f"另有 {check['resampled_endpoints']} 个重抽样的区间端点，最多相差 {check['resampled_largest_gap']:.4f}")
        for d in check['different']:
            print(f"  {d['path']}：原报告 {d['first_report']}，重算 {d['recomputed']}")
        (HERE / 'summary.json').write_text(json.dumps(rounded(summary), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        print('已写入 results/summary.json')
    if args.data:
        n, wrong = check_against_source(rows, args.data / 'test')
        print(f'用 MuSiQue 原题重新判分：核对 {n} 个字段，{len(wrong)} 处不一致')
        print('\n'.join(wrong[:20]))
        if wrong:
            sys.exit(1)


if __name__ == '__main__':
    main()
