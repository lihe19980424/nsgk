#!/usr/bin/env python3
"""Build the controlled-corpus ablation table moved into the main paper.

The seven component rows are read unchanged from
``outputs/results_ablation.json``.  The fusion/control rows come from
``outputs/controlled_ablation_extra.json``, which uses the same split and
embedding model.  All per-generator cells are retained.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

BASE = Path(__file__).resolve().parents[1]
ORIG = BASE / 'outputs' / 'results_ablation.json'
EXTRA = BASE / 'outputs' / 'controlled_ablation_extra.json'
OUT = BASE / 'paper' / 'tables' / 'tab_ablation_controlled.tex'

DOMAINS = ['XSum', 'WritingPrompts', 'ArXiv']
GENERATORS = ['Claude', 'Gemini', 'GPT4']
CELLS = [f'{d}|{g}' for d in DOMAINS for g in GENERATORS]

ORIG_ORDER = [
    'SGK w/o Curvature',
    'SGK w/o Spectrum',
    'SGK w/o Kernel',
    'SGK',
    'SGK + LVN',
    'SGK + RelEnt',
    'NSGK(SGK + LVN + RelEnt)',
]
RENAME = {'NSGK(SGK + LVN + RelEnt)': 'NSGK (kernel)'}
EXTRA_ORDER = ['ms_vote', 'adjacent', 'length_only', 'ms_rank']
EXTRA_LABEL = {
    'ms_vote': 'NSGK-MultiScale (vote fusion)',
    'adjacent': 'NSGK-Mean adjacent cosine',
    'length_only': 'NSGK-Length/style only',
    'ms_rank': 'NSGK-MultiScale (rank fusion)',
}


def main():
    orig = json.loads(ORIG.read_text(encoding='utf-8'))['results_auroc_percent']
    extra = json.loads(EXTRA.read_text(encoding='utf-8'))['results_auroc_percent']

    rows: List[tuple[str, Dict[str, float]]] = []
    for name in ORIG_ORDER:
        block = orig[name]
        vals = {f'{d}|{g}': float(block[d][g]) for d in DOMAINS for g in GENERATORS}
        rows.append((RENAME.get(name, name), vals))
    for key in EXTRA_ORDER:
        block = extra[key]
        vals = {c: float(block[c]) for c in CELLS}
        rows.append((EXTRA_LABEL[key], vals))
    for _, vals in rows:
        vals['Avg.'] = sum(vals[c] for c in CELLS) / len(CELLS)

    cols = CELLS + ['Avg.']
    tops = {c: sorted({round(v[c], 2) for _, v in rows}, reverse=True)[:2] for c in cols}

    def cell(v: float, col: str) -> str:
        s = f'{v:.2f}'
        if abs(v - tops[col][0]) < 5e-3:
            return rf'\textbf{{{s}}}'
        if len(tops[col]) > 1 and abs(v - tops[col][1]) < 5e-3:
            return rf'\underline{{{s}}}'
        return s

    lines = [
        r'\begin{table*}[!t]',
        r'\centering',
        r'\scriptsize',
        r'\setlength{\tabcolsep}{2.5pt}',
        r'\renewcommand{\arraystretch}{0.85}',
        r'\resizebox{\linewidth}{!}{%',
        r'\begin{tabular}{lcccccccccc}',
        r'\toprule',
        r'& \multicolumn{3}{c}{XSum} & \multicolumn{3}{c}{WritingPrompts} & \multicolumn{3}{c}{ArXiv} & \multirow{2}{*}{Avg.} \\',
        r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',
        r'Method & Claude & Gemini & GPT4 & Claude & Gemini & GPT4 & Claude & Gemini & GPT4 & \\',
        r'\midrule',
    ]
    for i, (name, vals) in enumerate(rows):
        if i == len(ORIG_ORDER):
            lines.append(r'\midrule')
        if name == EXTRA_LABEL['ms_rank']:
            lines.append(r'\midrule')
        lines.append(name + ' & ' + ' & '.join(cell(vals[c], c) for c in cols) + r' \\')
    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'}',
        r'\caption{Controlled-corpus component and fusion ablation (AUROC, \%). All rows use the original 50/50 split and Qwen2.5-0.5B embeddings. NSGK (kernel) is SGK + LVN + RelEnt; the last row is the default. Best per cell bold, second underlined.}',
        r'\label{tab:ablation}',
        r'\end{table*}',
    ]
    OUT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Wrote {OUT}')


if __name__ == '__main__':
    main()
