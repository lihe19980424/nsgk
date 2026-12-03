#!/usr/bin/env python3
"""Reference-free NSGK-MultiScale pilot on the public benchmarks.

The original NSGK implementation is intentionally untouched.  This script
adds an intrinsic trajectory feature extractor: it uses sentence, paragraph,
fixed-token and resampled trajectories, then reports feature-wise AUROC and a
rank-averaged intrinsic ensemble.  No human/AI reference bank is used by the
new method.  The original NSGK is evaluated on the same held-out documents
with its reference-bank protocol for comparison.
"""
from __future__ import annotations

import argparse, csv, html, json, math, re, sys, time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from detector_interface import (  # noqa: E402
    DEFAULT_EMBED_MODEL, TABLE2_BENCHMARKS, NSGKDetector,
    get_cached_embedder, load_benchmark_adapter, set_seed, split_three_way,
)

OUT_DIR = BASE / 'outputs' / 'multiscale_nsgk'


def chunks(words: List[str], n: int) -> List[str]:
    return [' '.join(words[i:i+n]) for i in range(0, len(words), n) if len(words[i:i+n]) >= 8]


def units(text: str, mode: str) -> List[str]:
    raw = text.strip()
    text = re.sub(r'\s+', ' ', raw)
    if mode == 'sentence':
        xs = re.split(r'(?<=[.!?])\s+', text)
    elif mode == 'paragraph':
        xs = [re.sub(r'\s+', ' ', x).strip() for x in re.split(r'\n\s*\n+', raw) if x.strip()]
        if len(xs) < 2:
            xs = chunks(text.split(), 90)
    elif mode == 'token_window':
        xs = chunks(text.split(), 64)
    else:
        xs = [text]
    return [x for x in xs if len(x.split()) >= 5]


def resample(x: np.ndarray, n: int = 32) -> np.ndarray:
    if len(x) == n:
        return x
    if len(x) < 2:
        return np.repeat(x[:1], n, axis=0)
    old = np.linspace(0, 1, len(x)); new = np.linspace(0, 1, n)
    return np.stack([np.interp(new, old, x[:, j]) for j in range(x.shape[1])], axis=1)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / den) if den > 1e-12 else 0.0


def trajectory_features(emb: np.ndarray) -> Dict[str, float]:
    if len(emb) < 3:
        return {k: 0.0 for k in FEATURE_NAMES}
    d = np.diff(emb, axis=0)
    steps = np.linalg.norm(d, axis=1)
    dn = d / np.maximum(steps[:, None], 1e-12)
    turns = np.arccos(np.clip(np.sum(dn[:-1] * dn[1:], axis=1), -1, 1))
    centered = turns - turns.mean()
    spec = np.abs(np.fft.rfft(centered))[1:]
    power = spec * spec
    total = float(power.sum()) + 1e-12
    p = power / total
    half = max(1, len(p) // 2)
    entropy = float(-(p * np.log(p + 1e-12)).sum() / math.log(len(p) + 1)) if len(p) > 1 else 0.0
    centroid = float((np.arange(1, len(p)+1) * p).sum() / len(p)) if len(p) else 0.0
    q75 = float(np.quantile(turns, .75)); q25 = float(np.quantile(turns, .25))
    # Long-range semantic recurrence: compare points separated by ~quarter
    # trajectory, after length normalization.
    h = max(1, len(emb) // 4)
    loop = float(np.mean([cosine(emb[i], emb[i+h]) for i in range(len(emb)-h)]))
    adjacent = float(np.mean([cosine(emb[i], emb[i+1]) for i in range(len(emb)-1)]))
    return {
        'curvature_mean': float(turns.mean()), 'curvature_std': float(turns.std()),
        'spectral_entropy': entropy, 'high_low_ratio': float(power[half:].sum() / (power[:half].sum() + 1e-12)),
        'spectral_centroid': centroid, 'adjacent_cosine': adjacent,
        'long_range_loop': loop, 'step_mean': float(steps.mean()),
        'turn_rate': float(np.mean(turns > q75)), 'local_anomaly': float(np.mean(turns > q75 + 1.5 * (q75-q25) + 1e-12)),
    }


FEATURE_NAMES = ['curvature_mean','curvature_std','spectral_entropy','high_low_ratio',
                 'spectral_centroid','adjacent_cosine','long_range_loop','step_mean',
                 'turn_rate','local_anomaly']


def extract_modes(text: str, embedder) -> Dict[str, Dict[str, float]]:
    blocks: Dict[str, Dict[str, float]] = {}
    for mode in ('sentence', 'paragraph', 'token_window'):
        xs = units(text, mode)
        if len(xs) >= 3:
            blocks[mode] = trajectory_features(embedder.encode(xs))
    # A fixed-length resampled sentence trajectory reduces length effects.
    xs = units(text, 'sentence')
    if len(xs) >= 3:
        emb = resample(embedder.encode(xs), 32)
        blocks['resampled'] = trajectory_features(emb)
    return blocks


def extract_document(text: str, embedder) -> Dict[str, float]:
    blocks = extract_modes(text, embedder)
    out: Dict[str, float] = {}
    for f in FEATURE_NAMES:
        vals = [b[f] for b in blocks.values() if f in b]
        out[f] = float(np.mean(vals)) if vals else 0.0
        out[f'{f}_std'] = float(np.std(vals)) if vals else 0.0
    return out


def auc(labels: Sequence[int], values: Sequence[float]) -> Tuple[float, float]:
    a = float(roc_auc_score(labels, values))
    return a, max(a, 1-a)


def rank_ensemble(values: np.ndarray, directions: np.ndarray | None = None) -> np.ndarray:
    ranks = np.zeros_like(values, dtype=float)
    for j in range(values.shape[1]):
        direction = 1.0 if directions is None else float(directions[j])
        order = np.argsort(np.argsort(direction * values[:, j]))
        ranks[:, j] = order / max(1, len(order)-1)
    # Orientation is intentionally selected only for reporting AUROC; the
    # score itself is a reference-free rank average.
    return ranks.mean(axis=1)


def calibration_fusion(cal_values: np.ndarray, cal_labels: np.ndarray, eval_values: np.ndarray):
    """Return direction, AUC-margin weights, rank fusion and weighted votes.

    All directions, weights and vote thresholds are obtained from calibration
    data only.  The rank CDF is also anchored to calibration values, so the
    test set is never used to set a cutoff.
    """
    d = []; w = []; thresholds = []
    for j in range(cal_values.shape[1]):
        a = float(roc_auc_score(cal_labels, cal_values[:, j]))
        sign = 1.0 if a >= .5 else -1.0
        d.append(sign); w.append(max(abs(a - .5) * 2.0, .05))
        oriented = sign * cal_values[:, j]
        thresholds.append(float((np.median(oriented[cal_labels == 0]) + np.median(oriented[cal_labels == 1])) / 2))
    d = np.asarray(d); w = np.asarray(w)
    oriented_eval = eval_values * d
    rank_eval = np.zeros_like(oriented_eval, dtype=float)
    for j in range(cal_values.shape[1]):
        rank_eval[:, j] = np.mean((cal_values[:, j] * d[j])[:, None] <= oriented_eval[:, j][None, :], axis=0)
    rank_score = (rank_eval * w).sum(axis=1) / w.sum()
    votes = (oriented_eval > np.asarray(thresholds)[None, :]).astype(float)
    vote_score = (votes * w).sum(axis=1) / w.sum()
    return d, w, rank_score, vote_score


def run(args):
    set_seed(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    embedder = get_cached_embedder(args.embed_model, args.device)
    rows = []
    detail = []
    for dataset, paths in TABLE2_BENCHMARKS.items():
        payload = load_benchmark_adapter(paths['human'], paths['machine'], args.max_per_dataset, args.seed)
        human = payload['human_texts']; machine = [x for xs in payload['machine_texts_by_model'].values() for x in xs]
        h_ref, h_cal, h_eval = split_three_way(human, ref_ratio=.4, calib_ratio=.2, seed=args.seed)
        m_ref, m_cal, m_eval = split_three_way(machine, ref_ratio=.4, calib_ratio=.2, seed=args.seed)
        texts = h_eval + m_eval; labels = np.array([0]*len(h_eval) + [1]*len(m_eval))
        t0 = time.time(); mode_feats = [extract_modes(t, embedder) for t in texts]
        calib_feats = [extract_modes(t, embedder) for t in h_cal + m_cal]; elapsed = time.time()-t0
        feats = []
        for mf in mode_feats:
            merged = {f: float(np.mean([b[f] for b in mf.values() if f in b])) if mf else 0.0 for f in FEATURE_NAMES}
            feats.append(merged)
        mat = np.array([[f[k] for k in FEATURE_NAMES] for f in feats])
        cal_mat = np.array([[float(np.mean([b[f] for b in cf.values() if f in b])) if cf else 0.0 for f in FEATURE_NAMES] for cf in calib_feats])
        cal_labels = np.array([0]*len(h_cal) + [1]*len(m_cal))
        directions = np.array([1.0 if roc_auc_score(cal_labels, cal_mat[:,j]) >= .5 else -1.0 for j in range(len(FEATURE_NAMES))])
        ens = rank_ensemble(mat, directions)
        a,b = auc(labels, ens)
        rows.append({'dataset':dataset,'method':'NSGK-MultiScale intrinsic ensemble','n_human':len(h_eval),'n_ai':len(m_eval),'auroc':a,'best_orientation_auroc':b,'seconds_per_doc':elapsed/len(texts),'uses_reference_set':False,'orientation_source':'calibration split'})
        # Calibration-only weighted rank fusion and weighted majority vote.
        dirs, weights, rank_score, vote_score = calibration_fusion(cal_mat, cal_labels, mat)
        a,b = auc(labels, rank_score)
        rows.append({'dataset':dataset,'method':'NSGK-MultiScale weighted rank fusion','n_human':len(h_eval),'n_ai':len(m_eval),'auroc':a,'best_orientation_auroc':b,'seconds_per_doc':elapsed/len(texts),'uses_reference_set':False,'orientation_source':'calibration split; AUC-margin weights'})
        a,b = auc(labels, vote_score)
        rows.append({'dataset':dataset,'method':'NSGK-MultiScale weighted vote','n_human':len(h_eval),'n_ai':len(m_eval),'auroc':a,'best_orientation_auroc':b,'seconds_per_doc':elapsed/len(texts),'uses_reference_set':False,'orientation_source':'calibration split; weighted majority'})
        # Small classifier baseline: trained only on the calibration split and
        # evaluated once on the held-out documents.
        mu = cal_mat.mean(axis=0); sd = cal_mat.std(axis=0) + 1e-8
        clf = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=args.seed)
        clf.fit((cal_mat - mu) / sd, cal_labels)
        clf_score = clf.predict_proba((mat - mu) / sd)[:, 1]
        a,b = auc(labels, clf_score)
        rows.append({'dataset':dataset,'method':'NSGK-MultiScale logistic calibration','n_human':len(h_eval),'n_ai':len(m_eval),'auroc':a,'best_orientation_auroc':b,'seconds_per_doc':elapsed/len(texts),'uses_reference_set':False,'orientation_source':'calibration split; logistic regression'})
        for mode in ('sentence','paragraph','token_window','resampled'):
            mode_mat = np.array([[mf.get(mode, {f: 0.0 for f in FEATURE_NAMES})[f] for f in FEATURE_NAMES] for mf in mode_feats])
            mode_cal = np.array([[cf.get(mode, {f: 0.0 for f in FEATURE_NAMES})[f] for f in FEATURE_NAMES] for cf in calib_feats])
            if not np.any(np.abs(mode_mat)):
                continue
            mode_dirs = np.array([1.0 if roc_auc_score(cal_labels, mode_cal[:,j]) >= .5 else -1.0 for j in range(len(FEATURE_NAMES))])
            ma = rank_ensemble(mode_mat, mode_dirs); a,b = auc(labels, ma)
            rows.append({'dataset':dataset,'method':f'NSGK-MultiScale {mode}-only ensemble','n_human':len(h_eval),'n_ai':len(m_eval),'auroc':a,'best_orientation_auroc':b,'seconds_per_doc':elapsed/len(texts),'uses_reference_set':False,'orientation_source':'calibration split'})
        for j,f in enumerate(FEATURE_NAMES):
            a,b = auc(labels, directions[j]*mat[:,j]); rows.append({'dataset':dataset,'method':'NSGK-MultiScale:'+f,'n_human':len(h_eval),'n_ai':len(m_eval),'auroc':a,'best_orientation_auroc':b,'seconds_per_doc':elapsed/len(texts),'uses_reference_set':False,'orientation_source':'calibration split'})
        # Original NSGK baseline with its documented reference-bank protocol.
        det = NSGKDetector(embed_model_name=args.embed_model, device=args.device)
        det.fit(h_ref, m_ref)
        hs = det.score_many(h_eval, desc=f'{dataset} original human')
        ms = det.score_many(m_eval, desc=f'{dataset} original AI')
        a,b = auc([0]*len(hs)+[1]*len(ms), hs+ms)
        rows.append({'dataset':dataset,'method':'NSGK original (reference kernel)','n_human':len(hs),'n_ai':len(ms),'auroc':a,'best_orientation_auroc':b,'seconds_per_doc':None,'uses_reference_set':True})
        detail.append({'dataset':dataset,'human':len(h_eval),'ai':len(m_eval),'features':FEATURE_NAMES})
    out_csv=OUT_DIR/'results.csv'; out_json=OUT_DIR/'results.json'; out_html=OUT_DIR/'report.html'
    with out_csv.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    out_json.write_text(json.dumps({'rows':rows,'detail':detail},ensure_ascii=False,indent=2),encoding='utf-8')
    table=''.join('<tr>'+''.join(f'<td>{html.escape(str(r.get(k,"")))}</td>' for k in rows[0])+'</tr>' for r in rows)
    headers=''.join(f'<th>{html.escape(k)}</th>' for k in rows[0])
    out_html.write_text(f'''<!doctype html><meta charset="utf-8"><title>NSGK 多尺度公开数据集实验</title>
<style>body{{font:14px system-ui;margin:32px;color:#24313d}}table{{border-collapse:collapse;width:100%;font-size:12px}}td,th{{border:1px solid #ccd5df;padding:6px;text-align:left}}th{{background:#edf3f8;position:sticky;top:0}}h1{{margin-bottom:4px}}.note{{background:#fff7e6;padding:14px;border-left:4px solid #e4a11b;line-height:1.6}}</style>
<h1>NSGK-MultiScale 公开数据集实验</h1><p>对比原始 NSGK 与不使用参考库的 NSGK-MultiScale intrinsic ensemble。评测集按同一公开数据加载器划分；方向由独立 calibration split 固定，未使用评测标签。</p>
<div class="note"><b>解释：</b>MultiScale 不使用人类/AI参考库进行核距离比较，但用开发校准划分确定各特征方向。报告同时比较加权排序融合、加权多数投票和校准集逻辑回归；三者都只在 calibration split 上确定权重/参数。原始 NSGK 仍使用 40% 参考集。多尺度版本包含句子、段落、固定 token 窗口、固定长度重采样，以及曲率、频谱、相似度、步长和异常比例特征。</div>
<table><thead><tr>{headers}</tr></thead><tbody>{table}</tbody></table>''',encoding='utf-8')
    print(json.dumps({'csv':str(out_csv),'html':str(out_html),'rows':len(rows)},ensure_ascii=False))


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',action='store_true'); p.add_argument('--max-per-dataset',type=int,default=80); p.add_argument('--device',default=None); p.add_argument('--embed-model',default=DEFAULT_EMBED_MODEL); p.add_argument('--seed',type=int,default=42); a=p.parse_args();
    if not a.run: p.error('use --run')
    run(a)
