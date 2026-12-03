#!/usr/bin/env python3
"""Turn revision_experiments.py outputs into LaTeX table fragments.

Reads outputs/revision_20261130/results/*.json and writes .tex fragments plus a
plain-text digest to outputs/revision_20261130/tables/.  Nothing here re-runs
the analysis; the JSON files are the source of truth.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'outputs' / 'revision_20261130'
RES = ROOT / 'results'
OUT = ROOT / 'tables'
OUT.mkdir(parents=True, exist_ok=True)

METHOD_LABEL = {
    'ms_rank': 'NSGK-MultiScale (rank fusion)',
    'ms_vote': 'MultiScale (vote fusion)',
    'ms_logistic': 'MultiScale (logistic)',
    'nsgk_kernel': 'NSGK (reference kernel)',
    'pooled_knn': 'Pooled-embedding kNN',
    'pooled_svm': 'Pooled-embedding RBF-SVM',
    'adjacent': 'Mean adjacent cosine',
    'length_only': 'Length/style only',
}
METHOD_ORDER = ['ms_rank', 'ms_vote', 'ms_logistic', 'nsgk_kernel',
                'pooled_knn', 'pooled_svm', 'adjacent', 'length_only']
SHORT = {'ms_rank': 'MS-rank', 'ms_vote': 'MS-vote', 'ms_logistic': 'MS-logit',
         'nsgk_kernel': 'NSGK-kern', 'pooled_knn': 'kNN', 'pooled_svm': 'RBF-SVM',
         'adjacent': 'Adj-cos', 'length_only': 'Len-only'}


def load(name):
    p = RES / name
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def f3(x):
    return f'{x:.3f}'


def main_table(corpus: str, caption: str, label: str) -> str:
    d = load(f'{corpus}_summary.json')
    if not d:
        return f'% missing {corpus}_summary.json\n'
    lines = [r'\begin{table*}[t]', r'\centering', r'\small',
             r'\resizebox{\linewidth}{!}{%',
             r'\begin{tabular}{lcccccc}', r'\toprule',
             r'Method & AUROC [95\% CI] & Paper AUROC & TPR@1\%FPR & FPR@1\% & TPR@5\%FPR & FPR@5\% \\',
             r'\midrule']
    for m in METHOD_ORDER:
        e = d['methods'].get(m)
        if not e:
            continue
        ci = f"[{f3(e['auc_ci'][0])}, {f3(e['auc_ci'][1])}]"
        pl = e.get('paper_auc')
        plc = f' [{f3(e["paper_auc_ci"][0])}, {f3(e["paper_auc_ci"][1])}]' if pl is not None else ''
        op1, op5 = e['op_1'], e['op_5']
        lines.append(
            f"{METHOD_LABEL[m]} & {f3(e['auc'])} {ci} & "
            f"{f3(pl) if pl is not None else '--'}{plc} & "
            f"{f3(op1['tpr'])} & {f3(op1['fpr'])} & {f3(op5['tpr'])} & {f3(op5['fpr'])} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}', r'}',
              f'\\caption{{{caption}}}', f'\\label{{{label}}}', r'\end{table*}']
    return '\n'.join(lines) + '\n'


def length_table() -> str:
    rows = []
    for corpus, name in (('hawt_llama', 'Llama-3'), ('hawt_agent', 'gpt-5-codex')):
        d = load(f'{corpus}_summary.json')
        if not d:
            continue
        for sec, ent in d.get('length_matched', {}).items():
            if 'ms_rank' not in ent:
                continue
            rows.append((name, sec, ent))
    if not rows:
        return '% no length-matched results yet\n'
    lines = [r'\begin{table*}[t]', r'\centering', r'\scriptsize',
             r'\setlength{\tabcolsep}{3pt}',
             r'\resizebox{\linewidth}{!}{%',
             r'\begin{tabular}{llcccccccccc}', r'\toprule',
             r'& & \multicolumn{4}{c}{1:1 matched (caliper 0.10)} & '
             r'\multicolumn{3}{c}{overlap region} & \multicolumn{3}{c}{decile-stratified} \\',
             r'\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}',
             r'Track & Section & $n$ & MS-rank & NSGK & Len-only & $n$H/$n$AI & MS-rank & NSGK & MS-rank & NSGK & Len-only \\',
             r'\midrule']
    for track, sec, ent in rows:
        cells = ' & '.join(f3(ent[m]) if m in ent else '--'
                           for m in ('ms_rank', 'nsgk_kernel', 'length_only'))
        ov = ent.get('overlap', {})
        ov_cells = ' & '.join(f3(ov[m]) if m in ov else '--'
                              for m in ('ms_rank', 'nsgk_kernel'))
        bn = ent.get('binned', {})
        bn_cells = ' & '.join(f3(bn[m]) if m in bn else '--'
                              for m in ('ms_rank', 'nsgk_kernel', 'length_only'))
        n_ov = f"{ov.get('n_human', 0)}/{ov.get('n_ai', 0)}" if ov else '--'
        lines.append(f'{track} & {sec} & {ent["pairs"]} & {cells} & {n_ov} & {ov_cells} & {bn_cells} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'}',
              r'\caption{Length controls on held-out HAWT-Acad sections. The 1:1 panel matches '
              r'human and machine sections one-to-one within a section type on log word count; '
              r'the overlap panel keeps all documents inside the shared word-count range; the '
              r'decile panel averages AUROC inside joint log-length deciles, weighted by the '
              r'smaller class.}',
              r'\label{tab:length-matched}', r'\end{table*}']
    return '\n'.join(lines) + '\n'


def public_table() -> str:
    d = load('public_groups.json')
    if not d:
        return '% no public per-dataset results yet (run --extra groups)\n'
    datasets = sorted(d)
    lines = [r'\begin{table*}[t]', r'\centering', r'\small',
             r'\resizebox{\linewidth}{!}{%',
             r'\begin{tabular}{l' + 'c' * len(datasets) + r'}', r'\toprule',
             'Method & ' + ' & '.join(datasets) + r' \\', r'\midrule']
    for m in METHOD_ORDER:
        if not any(m in d[x] for x in datasets):
            continue
        cells = [f3(d[x][m]) if m in d[x] else '--' for x in datasets]
        lines.append(f'{METHOD_LABEL[m]} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'}',
              r'\caption{Public-benchmark AUROC by dataset (1{,}000/class), each dataset '
              r'calibrated and tested on its own split.}',
              r'\label{tab:public-full}', r'\end{table*}']
    return '\n'.join(lines) + '\n'


def stratified_table(corpus='hawt_llama') -> str:
    """Per-section, per-field, and per-length-bucket AUROC from per-document scores."""
    import csv as _csv
    from collections import defaultdict
    from sklearn.metrics import roc_auc_score
    perdoc = RES / f'{corpus}_perdoc.csv'
    if not perdoc.exists():
        return '% no per-document scores yet\n'
    from revision_experiments import load_hawt, hawt_paper_split
    papers, by_paper, domains, meta = load_hawt(corpus)
    split = hawt_paper_split(papers, meta, 42)
    field = {p: meta[p]['field'] for p in papers if split[p] == 'test'}
    rows = defaultdict(list)
    with perdoc.open(newline='', encoding='utf-8') as f:
        for r in _csv.DictReader(f):
            if r['method'] not in ('ms_rank', 'nsgk_kernel', 'length_only'):
                continue
            if r['paper_id'] not in field:
                continue
            rows[r['method']].append(r)
    buckets = [('Short', 0, 443), ('Medium', 443, 753), ('Long', 753, 10**9)]
    lines = [r'\begin{table}[t]', r'\centering', r'\footnotesize',
             r'\setlength{\tabcolsep}{3pt}',
             r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
             r'\textbf{Subset} & \textbf{H/M} & \textbf{MS-rank} & \textbf{NSGK-kern} & \textbf{Len-only} \\',
             r'\midrule']
    def cells(sub):
        out = []
        for m in ('ms_rank', 'nsgk_kernel', 'length_only'):
            ys = [1 if r['role'] == 'ai' else 0 for r in sub if r['method'] == m]
            ss = [float(r['score']) for r in sub if r['method'] == m]
            out.append(f3(roc_auc_score(ys, ss)) if len(set(ys)) > 1 else '--')
        n_h = sum(1 for r in sub if r['method'] == 'ms_rank' and r['role'] == 'human')
        n_a = sum(1 for r in sub if r['method'] == 'ms_rank' and r['role'] == 'ai')
        return f'{n_h}/{n_a}', out
    allrows = [r for m in rows.values() for r in m]
    groups = [('Section type', lambda r: r['section']),
              ('Field', lambda r: field.get(r['paper_id'], '?')),
              ('Length bucket', None)]
    for title, keyfn in groups:
        lines.append(rf'\multicolumn{{5}}{{l}}{{\emph{{{title}}}}} \\')
        if keyfn is None:
            keys = [b[0] for b in buckets]
            def sel(k, m):
                lo = dict((b[0], b[1]) for b in buckets)[k]
                hi = dict((b[0], b[2]) for b in buckets)[k]
                return [r for r in m if lo <= int(r['words']) < hi]
        else:
            keys = sorted({keyfn(r) for r in allrows})
            sel = lambda k, m: [r for r in m if keyfn(r) == k]
        for k in keys:
            sub = []
            for m in ('ms_rank', 'nsgk_kernel', 'length_only'):
                sub += sel(k, [r for r in rows[m]])
            hm, cs = cells(sub)
            label = k.replace('_', r'\_')
            lines.append(f'\\quad {label} & {hm} & ' + ' & '.join(cs) + r' \\')
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines += [r'\end{tabular}',
              r'\caption{Held-out AUROC by section, field, and length bucket on the '
              r'placeholder-cleaned Llama track. Length buckets use the submitted boundaries '
              r'(443 and 753 words).}',
              r'\label{tab:strat-clean}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def artifact_diagnostic() -> str:
    """AUROC with human test sections restricted to those without the placeholder."""
    import csv as _csv
    import json as _json
    from sklearn.metrics import roc_auc_score
    perdoc = RES / 'hawt_llama_perdoc.csv'
    if not perdoc.exists():
        return ''
    from revision_experiments import HAWT_ROOT, PLACEHOLDER_RX, SECTIONS
    path = (HAWT_ROOT / 'releases' / 'staging_ready_v21' / 'final_dual_generator'
            / 'detection' / 'by_generator' / 'llama3_8b_instruct.jsonl')
    has = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            d = _json.loads(line)
            if d['section_type'] not in SECTIONS:
                continue
            vs = {v.get('actor'): v.get('text', '') for v in d['versions']}
            has[f"{d['paper_id']}|human|{d['section_type']}"] = bool(
                PLACEHOLDER_RX.search(vs.get('human', '')))
    keep = {k for k, v in has.items() if not v}
    rows = {}
    with perdoc.open(newline='', encoding='utf-8') as f:
        for r in _csv.DictReader(f):
            if r['role'] == 'human' and r['id'] not in keep:
                continue
            rows.setdefault(r['method'], []).append((int(r['role'] == 'ai'), float(r['score'])))
    out = []
    for m in METHOD_ORDER:
        if m in rows:
            ys = [y for y, _ in rows[m]]; ss = [s for _, s in rows[m]]
            out.append(f"{SHORT[m]} & {f3(roc_auc_score(ys, ss))} & {len(ys)} \\\\")
    if not out:
        return ''
    return '\n'.join([r'\begin{table}[t]', r'\centering', r'\small',
                      r'\begin{tabular}{lcc}', r'\toprule',
                      r'Method & AUROC & $n$ \\', r'\midrule'] + out +
                     [r'\bottomrule', r'\end{tabular}',
                      r'\caption{Diagnostic: held-out AUROC when human test sections that carry '
                      r'the \texttt{[EQUATION]} placeholder are removed (all machine sections '
                      r'kept). Remaining inflation would indicate other shortcuts.}',
                      r'\label{tab:artifact}', r'\end{table}']) + '\n'


def controlled_table() -> str:
    """Per domain x generator AUROC on the controlled corpus (as in the paper's Table 1)."""
    d = load('controlled_groups.json')
    if not d:
        return '% no controlled per-cell results yet (run --extra groups)\n'
    keyed = {tuple(k.split('|')): v for k, v in d.items()}
    domains = sorted({k[0] for k in keyed})
    gens = ['Claude', 'Gemini', 'GPT4']
    methods = ['ms_rank', 'nsgk_kernel', 'pooled_knn', 'pooled_svm', 'length_only']
    lines = [r'\begin{table*}[t]', r'\centering', r'\scriptsize',
             r'\setlength{\tabcolsep}{3pt}',
             r'\resizebox{\linewidth}{!}{%',
             r'\begin{tabular}{ll' + 'c' * len(gens) + r'c}', r'\toprule',
             r' & & \multicolumn{' + str(len(gens)) + r'}{c}{Generator} & \\',
             r'\cmidrule(lr){3-' + str(2 + len(gens)) + '}',
             r'Method & Domain & ' + ' & '.join(gens) + r' & Avg. \\',
             r'\midrule']
    for m in methods:
        for dom in domains:
            row = [keyed.get((dom, g), {}).get(m) for g in gens]
            cells_txt = ' & '.join(f3(v) if v is not None else '--' for v in row)
            lines.append(f'{METHOD_LABEL[m]} & {dom} & {cells_txt} & '
                         f'{f3(np_mean(row)) if any(v is not None for v in row) else "--"} \\\\')
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines += [r'\end{tabular}', r'}',
              r'\caption{Controlled corpus, AUROC per domain and generator. Each cell has its '
              r'own references and calibration; both sides are subset from the same split.}',
              r'\label{tab:controlled}', r'\end{table*}']
    return '\n'.join(lines) + '\n'


def np_mean(xs):
    vals = [x for x in xs if x is not None]
    return sum(vals) / len(vals) if vals else float('nan')


CORPUS_LABEL = {
    'hawt_llama': 'HAWT-Acad (Llama-3)',
    'hawt_agent': 'HAWT-Acad (agent)',
    'public': 'Public (pooled)',
    'controlled': 'Controlled (pooled)',
}


def refsize_table() -> str:
    corpora = [c for c in ('hawt_llama', 'hawt_agent', 'controlled', 'public')
               if load(f'{c}_refsize.json')]
    if not corpora:
        return '% no refsize results yet\n'
    sizes = sorted(load(f'{corpora[0]}_refsize.json')['sizes'], key=int)
    lines = [r'\begin{table}[t]', r'\centering', r'\small',
             r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{ll' + 'c' * len(sizes) + r'}', r'\toprule',
             r'Corpus & Method & ' + ' & '.join(sizes) + r' \\', r'\midrule']
    for ci, corpus in enumerate(corpora):
        d = load(f'{corpus}_refsize.json')
        for key, label in (('nsgk_kernel', 'NSGK kernel'), ('ms_rank', 'MS-rank')):
            vals = [d['sizes'].get(s, {}).get(key) for s in sizes]
            if any(v is not None for v in vals):
                name = CORPUS_LABEL.get(corpus, corpus) if key == 'nsgk_kernel' else ''
                lines.append(f'{name} & {label} & ' +
                             ' & '.join(f3(v) if v is not None else '--' for v in vals) + r' \\')
        if ci < len(corpora) - 1:
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}',
              r'\caption{AUROC as the reference bank shrinks. Training references per class '
              r'for the kernel; calibration papers per class (three sections each) for the '
              r'multi-scale fusion. Values are means over five draws.}',
              r'\label{tab:refsize}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def transfer_table() -> str:
    hawt = load('hawt_cross_track.json')
    logo = load('controlled_logo.json')
    out = []
    if hawt:
        lines = [r'\begin{table}[t]', r'\centering', r'\small',
                 r'\begin{tabular}{lccc}', r'\toprule',
                 r'Calibration $\rightarrow$ Test & Transfer & Recalibrated & $n$ \\', r'\midrule']
        for k, v in hawt.items():
            label = (k.replace('hawt_llama', 'Llama-3').replace('hawt_agent', 'agent')
                      .replace('->', r'$\rightarrow$'))
            lines.append(f'{label} & {f3(v["transfer_auc"])} & {f3(v["recalibrated_auc"])} & {v["n_test"]} \\\\')
        lines += [r'\bottomrule', r'\end{tabular}',
                  r'\caption{Generator transfer on HAWT-Acad: directions and weights calibrated '
                  r'on one track, evaluated on the other; rows also give same-track recalibration.}',
                  r'\label{tab:transfer-hawt}', r'\end{table}']
        out.append('\n'.join(lines))
    if logo:
        lines = [r'\begin{table}[t]', r'\centering', r'\small',
                 r'\begin{tabular}{lc}', r'\toprule',
                 r'Held-out generator & AUROC \\', r'\midrule']
        for k, v in logo.items():
            lines.append(f'{k} & {f3(v)} \\\\')
        lines += [r'\bottomrule', r'\end{tabular}',
                  r'\caption{Leave-one-generator-out on the controlled corpus '
                  r'(calibrate on the other two generators, test on the held-out one).}',
                  r'\label{tab:logo}', r'\end{table}']
        out.append('\n'.join(lines))
    return '\n\n'.join(out) + '\n' if out else '% no transfer results yet\n'


def mixed_table() -> str:
    corpora = [c for c in ('hawt_llama', 'hawt_agent') if load(f'{c}_mixed.json')]
    if not corpora:
        return '% no mixed results yet\n'
    ratios = sorted(load(f'{corpora[0]}_mixed.json')['by_ratio'], key=float)
    lines = [r'\begin{table}[t]', r'\centering', r'\small',
             r'\begin{tabular}{l' + 'c' * len(ratios) + r'}', r'\toprule',
             r'Corpus & ' + ' & '.join(f'{round(float(r) * 100)}' + r'\%' for r in ratios) + r' \\',
             r'\midrule']
    ns = []
    for corpus in corpora:
        d = load(f'{corpus}_mixed.json')
        ns.append(d['by_ratio'][ratios[0]]['n'])
        lines.append(f'{CORPUS_LABEL.get(corpus, corpus)} & ' +
                     ' & '.join(f"{d['by_ratio'][r]['flag_rate']:.3f}" for r in ratios) + r' \\')
    n_txt = f'{ns[0]}' if len(set(ns)) == 1 else ' / '.join(str(n) for n in ns)
    lines += [r'\bottomrule', r'\end{tabular}',
              f'\\caption{{Flag rate at the 5\\% human threshold for document-level mixtures '
              f'with the stated share of machine sentences ($n={n_txt}$ documents per cell).}}',
              r'\label{tab:mixed}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def shuffle_digest() -> str:
    rows = []
    for corpus in ('hawt_llama', 'hawt_agent'):
        d = load(f'{corpus}_shuffle.json')
        if d:
            rows.append(f"{corpus}: original={d['original_auc']}, "
                        f"shuffled-query={d['shuffled_query_auc']}, "
                        f"shuffled-all={d['shuffled_all_auc']} (n={d['n']})")
    return '\n'.join(rows) + '\n' if rows else ''


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    artifacts = {
        'tab_hawt_llama.tex': main_table('hawt_llama',
            'HAWT-Acad Llama-3 track: held-out AUROC, paper-level AUROC, and operating points '
            'at calibration FPR 1\\% and 5\\%, with the realized FPR on held-out humans.',
            'tab:hawt-llama'),
        'tab_hawt_agent.tex': main_table('hawt_agent',
            'HAWT-Acad gpt-5-codex track under the same paper split.', 'tab:hawt-agent'),
        'tab_length_matched.tex': length_table(),
        'tab_stratified.tex': stratified_table(),
        'tab_artifact.tex': artifact_diagnostic(),
        'tab_public_full.tex': public_table(),
        'tab_controlled.tex': controlled_table(),
        'tab_refsize.tex': refsize_table(),
        'tab_transfer.tex': transfer_table(),
        'tab_mixed.tex': mixed_table(),
    }
    for name, text in artifacts.items():
        (OUT / name).write_text(text, encoding='utf-8')
    digest = []
    for corpus in ('hawt_llama', 'hawt_agent', 'public', 'controlled'):
        d = load(f'{corpus}_summary.json')
        if not d:
            continue
        digest.append(f'## {corpus}  counts={d["counts"]}')
        for m in METHOD_ORDER:
            e = d['methods'].get(m)
            if not e:
                continue
            digest.append(f"  {m:14s} AUC={e['auc']:.3f} {e['auc_ci']} paper={e.get('paper_auc')} "
                          f"TPR@1%={e['op_1']['tpr']:.3f} TPR@5%={e['op_5']['tpr']:.3f}")
    sh = shuffle_digest()
    if sh:
        digest.append('## shuffle\n' + sh)
    (OUT / 'digest.txt').write_text('\n'.join(digest) + '\n', encoding='utf-8')
    print(f'wrote {len(artifacts)} fragments to {OUT}')


if __name__ == '__main__':
    main()
