#!/usr/bin/env python3
"""从 results/summary.json 画 README 里的图，写出 docs/figure.svg 和 docs/figure.en.svg。只用标准库。

    python docs/make_figure.py

底色是实心的浅色卡片，放在浅色或深色页面上都看得清。PNG 由浏览器截图得到，内容相同。
"""
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID, AXIS, GRAY, ACCENT = '#191919', '#595959', '#e7e7e7', '#a6a6a6', '#8f959c', '#257de0'
FONT = "system-ui,-apple-system,'Segoe UI','PingFang SC','Microsoft YaHei','Noto Sans CJK SC',sans-serif"
WIDTH, HEIGHT, LEFT, PLOT_LEFT, PLOT_RIGHT = 680, 500, 28, 262, 590

TEXT = {
    'zh': {
        'title': '查询上限相同时，Wiki agent 的 F1 比同预算 RAG 高 {gap:.3f}',
        'scores': '答案 F1（500 题，越高越好）',
        'arms': {'closed': '闭卷（不提供资料）', 'rag': '单次 RAG（检索一次）', 'agentic_rag': '同预算 RAG（多次检索原文）', 'wiki': 'Wiki agent（多次检索 Wiki）'},
        'gaps': 'F1 差值与 95% 区间',
        'pairs': {'wiki-rag': 'Wiki agent − 单次 RAG', 'agentic_rag-rag': '同预算 RAG − 单次 RAG', 'wiki-agentic_rag': 'Wiki agent − 同预算 RAG'},
        'zero': '无差别', 'crosses': '区间包含 0',
        'notes': ['后两种方法的上限相同：12 轮、15 次工具调用。差值由未取整的得分计算。', 'MuSiQue 开发集前 500 题，全部为 2 跳题。区间按共用依据的题组重抽样。'],
    },
    'en': {
        'title': 'With equal query limits, the wiki agent scores {gap:.3f} F1 higher',
        'scores': 'Answer F1 (500 questions, higher is better)',
        'arms': {'closed': 'Closed book (no documents)', 'rag': 'One-shot RAG (1 search)', 'agentic_rag': 'Same-budget RAG agent', 'wiki': 'Wiki agent'},
        'gaps': 'F1 difference with 95% interval',
        'pairs': {'wiki-rag': 'Wiki − one-shot RAG', 'agentic_rag-rag': 'Same-budget − one-shot RAG', 'wiki-agentic_rag': 'Wiki − same-budget RAG'},
        'zero': 'no difference', 'crosses': 'interval includes 0',
        'notes': ['Last two methods: same limits (12 turns, 15 tool calls). Differences use unrounded scores.', 'First 500 MuSiQue dev questions, all 2-hop. Intervals resample question groups.'],
    },
}


def text(x, y, content, size=16, color=INK, anchor='start', weight=400):
    # 白色描边垫在字下面，字压到网格线时仍然清楚
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}" '
            f'stroke="#ffffff" stroke-width="5" stroke-linejoin="round" paint-order="stroke">{escape(content)}</text>')


def line(x1, y1, x2, y2, color, width):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'


def draw(summary, words):
    out = [text(LEFT, 42, words['title'].format(gap=summary['pairs']['wiki-agentic_rag']['f1_diff']), 20, weight=600)]

    # 上半：四种方法的 F1。只有一个量，所以一种颜色；每根都标数，不再画坐标轴。
    out.append(text(LEFT, 80, words['scores'], 15, MUTED))
    scale = (PLOT_RIGHT - PLOT_LEFT) / 0.8
    for i, (arm, label) in enumerate(words['arms'].items()):
        y, f1 = 108 + 34 * i, summary['main'][arm]['f1']
        end = PLOT_LEFT + f1 * scale
        out.append(text(LEFT, y + 5.5, label))
        out.append(f'<path d="M{PLOT_LEFT},{y - 9} H{end - 4:.1f} a4,4 0 0 1 4,4 v10 a4,4 0 0 1 -4,4 H{PLOT_LEFT} Z" fill="{GRAY}"/>')
        out.append(text(end + 8, y + 5.5, f'{f1:.3f}', weight=600))
    out.append(line(PLOT_LEFT, 94, PLOT_LEFT, 224, AXIS, 1))

    # 下半：三组成对差值。要读者看的是最后一行，只有它用强调色。
    out.append(text(LEFT, 268, words['gaps'], 15, MUTED))
    low, high = -0.03, 0.25
    at = lambda v: PLOT_LEFT + (v - low) / (high - low) * (PLOT_RIGHT - PLOT_LEFT)
    for tick in (0.0, 0.1, 0.2):
        out.append(line(at(tick), 284, at(tick), 400, AXIS if tick == 0 else GRID, 1.5 if tick == 0 else 1))
        out.append(text(at(tick), 419, f'{tick:+.1f}' if tick else '0', 14, MUTED, 'middle'))
    out.append(text(at(0), 437, words['zero'], 13, MUTED, 'middle'))
    for i, (pair, label) in enumerate(words['pairs'].items()):
        y, p, key = 304 + 36 * i, summary['pairs'][pair], pair == 'wiki-agentic_rag'
        color = ACCENT if key else GRAY
        out.append(text(LEFT, y + 5.5, label, weight=600 if key else 400))
        out.append(line(at(p['ci95'][0]), y, at(p['ci95'][1]), y, color, 2.5))
        out.append(f'<circle cx="{at(p["f1_diff"]):.1f}" cy="{y}" r="6" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
        note = f"{p['f1_diff']:+.3f}" + (f"  {words['crosses']}" if p['ci95'][0] < 0 < p['ci95'][1] else '')
        out.append(text(at(p['ci95'][1]) + 10, y + 5.5, note, weight=600))
    for i, note in enumerate(words['notes']):
        out.append(text(LEFT, 464 + 19 * i, note, 13, MUTED))

    described = escape(words['title'].format(gap=summary['pairs']['wiki-agentic_rag']['f1_diff']))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" '
            f'role="img" aria-label="{described}" font-family="{FONT}">\n<title>{described}</title>\n'
            f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{HEIGHT - 1}" rx="10" fill="#ffffff" stroke="#d9d9d9"/>\n'
            + '\n'.join(out) + '\n</svg>\n')


if __name__ == '__main__':
    data = json.loads((HERE.parent / 'results/summary.json').read_text(encoding='utf-8'))
    for lang, name in (('zh', 'figure.svg'), ('en', 'figure.en.svg')):
        (HERE / name).write_text(draw(data, TEXT[lang]), encoding='utf-8')
        print(f'docs/{name}')
