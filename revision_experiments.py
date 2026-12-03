#!/usr/bin/env python3
"""Revision experiments for the NSGK paper (review round 2, decision 2026-12-07).

This script produces the per-document evidence the reviewers asked for:

  * HAWT-Acad on the paper's own tracks (Llama-3-8B and gpt-5-codex agent),
    with human text read from ``parsed/<sid>/sections.json`` (``text_clean`` /
    ``human_original_text``), never stringified dicts;
  * paper-disjoint, domain-stratified 40/20/40 splits;
  * NSGK-MultiScale, original NSGK kernel, pooled-embedding kNN / RBF-SVM,
    mean adjacent cosine, and a length/style-only baseline;
  * length-matched evaluation, low-FPR operating points, bootstrap CIs,
    reference-size sensitivity, shuffled-sentence control, mixed authorship,
    and leave-one-generator-out transfer.

Stages are cached: ``--stage extract`` writes ``cache/<corpus>.json`` and
``--stage analyze`` derives every table from that cache.

Usage:
    python revision_experiments.py --stage extract --corpus hawt_llama --device cuda:2
    python revision_experiments.py --stage analyze --corpus hawt_llama
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from detector_interface import (  # noqa: E402
    DEFAULT_EMBED_MODEL,
    TABLE1_MACHINE_DATASET_ORDER,
    TABLE2_BENCHMARKS,
    clean_text,
    get_cached_embedder,
    l2_normalize,
    load_benchmark_adapter,
    load_human_json,
    load_machine_json,
    simple_sentence_split,
    spectral_entropy,
    split_three_way,
)
from multiscale_nsgk_experiment import (  # noqa: E402
    FEATURE_NAMES,
    calibration_fusion,
    resample,
    trajectory_features,
)

OUT = BASE / 'outputs' / 'revision_20261130'
CACHE = OUT / 'cache'
RESULTS = OUT / 'results'

# The 509-paper release ships under data/hawt_acad_509/restricted with the same
# releases/staging_ready_v21/... layout as the original corpus.  Set
# NSGK_HAWT_ROOT to point at a different checkout.
HAWT_ROOT = Path(os.environ.get(
    'NSGK_HAWT_ROOT', BASE / 'data' / 'hawt_acad_509' / 'restricted'))
HAWT_TRACKS = {
    'hawt_llama': 'llama3_8b_instruct',
    'hawt_agent': 'gpt5_codex_agent',
}
COLLECTED = BASE / 'Data' / 'Collected data'
SECTIONS = ('introduction', 'method', 'experiments')
MIN_WORDS = 30
NSGK_BINS = 64
NSGK_ALPHA = 0.25


# --------------------------------------------------------------------------- #
# generic helpers
# --------------------------------------------------------------------------- #
def read(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def auc(labels: Sequence[int], values: Sequence[float]) -> float:
    labels = np.asarray(labels)
    values = np.asarray(values, dtype=float)
    if len(set(labels.tolist())) < 2:
        return float('nan')
    return float(roc_auc_score(labels, values))


def bootstrap_auc(labels, values, groups=None, n_boot=1000, seed=0):
    """Bootstrap AUROC; resample groups (papers) when provided."""
    labels = np.asarray(labels)
    values = np.asarray(values, dtype=float)
    if len(set(labels.tolist())) < 2:
        return (float('nan'), float('nan'), float('nan'))
    rng = np.random.default_rng(seed)
    point = auc(labels, values)
    stats = []
    if groups is None:
        idx = np.arange(len(labels))
        for _ in range(n_boot):
            take = rng.choice(idx, size=len(idx), replace=True)
            a = auc(labels[take], values[take])
            if not math.isnan(a):
                stats.append(a)
    else:
        groups = np.asarray(groups)
        unique = np.unique(groups)
        by_group = {g: np.where(groups == g)[0] for g in unique}
        for _ in range(n_boot):
            take_groups = rng.choice(unique, size=len(unique), replace=True)
            take = np.concatenate([by_group[g] for g in take_groups])
            a = auc(labels[take], values[take])
            if not math.isnan(a):
                stats.append(a)
    if not stats:
        return (point, float('nan'), float('nan'))
    return (point, float(np.quantile(stats, .025)), float(np.quantile(stats, .975)))


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float('nan'), float('nan'), float('nan'))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def stats(values):
    v = np.asarray(values, dtype=float)
    return {'mean': round(float(v.mean()), 1), 'median': round(float(np.median(v)), 1),
            'q25': round(float(np.quantile(v, .25)), 1), 'q75': round(float(np.quantile(v, .75)), 1),
            'min': round(float(v.min()), 1), 'max': round(float(v.max()), 1)}


# --------------------------------------------------------------------------- #
# feature extraction
# --------------------------------------------------------------------------- #
def nsgk_feature_from_emb(emb: np.ndarray):
    """Exact NSGKDetector._extract math, reusing sentence embeddings."""
    if len(emb) < 3:
        curv = np.zeros(1)
    else:
        v = np.diff(emb, axis=0)
        vn = l2_normalize(v)
        dots = np.clip(np.sum(vn[:-1] * vn[1:], axis=1), -1.0, 1.0)
        curv = np.arccos(dots).astype(float)
    # local variance normalization, window 2
    out = np.zeros_like(curv)
    for i in range(len(curv)):
        lo, hi = max(0, i - 2), min(len(curv), i + 3)
        local = curv[lo:hi]
        out[i] = (curv[i] - local.mean()) / (local.std() + 1e-12)
    out = out - out.mean()
    spec = np.abs(np.fft.rfft(out))
    spec = spec[1:] if spec.size > 1 else spec
    if spec.size >= NSGK_BINS:
        spec = spec[:NSGK_BINS]
    else:
        pad = np.zeros(NSGK_BINS)
        pad[:spec.size] = spec
        spec = pad
    spec = spec / (spec.sum() + 1e-12)
    return spec.astype(float).tolist(), spectral_entropy(spec)


def units(text: str, mode: str) -> List[str]:
    raw = str(text).strip()
    flat = re.sub(r'\s+', ' ', raw)
    if mode == 'sentence':
        xs = re.split(r'(?<=[.!?])\s+', flat)
    elif mode == 'paragraph':
        xs = [re.sub(r'\s+', ' ', x).strip() for x in re.split(r'\n\s*\n+', raw) if x.strip()]
        if len(xs) < 2:
            xs = [' '.join(flat.split()[i:i + 90]) for i in range(0, len(flat.split()), 90)]
    elif mode == 'token_window':
        words = flat.split()
        xs = [' '.join(words[i:i + 64]) for i in range(0, len(words), 64)]
    else:
        xs = [flat]
    return [x for x in xs if len(x.split()) >= 5]


def extract_record(embedder, text: str) -> Dict:
    text = str(text)
    sents = simple_sentence_split(text)
    if not sents:
        sents = ['[EMPTY]']
    while len(sents) < 4:
        sents.append(sents[-1])
    emb = embedder.encode(sents)

    blocks: Dict[str, Dict[str, float]] = {}
    keep = [i for i, s in enumerate(sents) if len(s.split()) >= 5]
    if len(keep) >= 3:
        blocks['sentence'] = trajectory_features(emb[keep])
    for mode in ('paragraph', 'token_window'):
        xs = units(text, mode)
        if len(xs) >= 3:
            blocks[mode] = trajectory_features(embedder.encode(xs))
    if len(emb) >= 3:
        blocks['resampled'] = trajectory_features(resample(emb, 32))

    feats = []
    for f in FEATURE_NAMES:
        vals = [b[f] for b in blocks.values() if f in b]
        feats.append(float(np.mean(vals)) if vals else 0.0)

    spec, ent = nsgk_feature_from_emb(emb)
    flat = clean_text(text)
    words = len(flat.split())
    sents_n = max(1, len(simple_sentence_split(flat)))
    adj = blocks.get('sentence', {}).get('adjacent_cosine')
    if adj is None:
        adj = trajectory_features(emb).get('adjacent_cosine', 0.0)
    pooled = emb.mean(axis=0).astype(float).tolist()
    return {'features': feats, 'pooled': pooled, 'nsgk_spec': spec, 'nsgk_ent': ent,
            'adjacent': float(adj), 'words': words, 'sents': sents_n,
            'mean_sent_len': words / sents_n}


# --------------------------------------------------------------------------- #
# corpus loading
# --------------------------------------------------------------------------- #
def hawt_domain_map() -> Dict[str, str]:
    path = HAWT_ROOT / 'releases' / 'staging_ready_v21' / 'papers_schema_v2_1_with_ai.jsonl'
    out = {}
    if path.exists():
        with path.open(encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                out[d['paper_id']] = d.get('domain') or 'unknown'
    return out


PLACEHOLDER_RX = re.compile(r'\[\s*EQUATION\s*\]', re.I)


def strip_placeholders(text: str) -> str:
    """Remove parser placeholders from released HAWT text.

    The released human sections contain the literal token ``[EQUATION]`` where
    the PDF parser dropped a display formula: it occurs in 75.3% of human
    sections but in 0.1% of machine sections, so leaving it in place would let a
    trivial presence test separate the classes.  Both versions are cleaned so
    the comparison does not reward the artifact.
    """
    text = PLACEHOLDER_RX.sub(' ', str(text))
    text = re.sub(r'\(\s*\)', '', text)
    return re.sub(r'\s+', ' ', text).strip()


def load_hawt(track: str, limit: int = 0):
    """Load the paper's 509-paper paired benchmark (1,527 sections/track).

    The file carries both versions per section: ``actor == 'human'`` is the
    original section text, ``actor == 'ai'`` the idea-card reconstruction. The
    benchmark's own ``split.role`` is paper-level (calib/test); we keep its
    test papers untouched and divide calib papers into reference/calibration.
    """
    gen = HAWT_TRACKS[track]
    path = (HAWT_ROOT / 'releases' / 'staging_ready_v21' / 'final_dual_generator'
            / 'detection' / 'by_generator' / f'{gen}.jsonl')
    by_paper = defaultdict(dict)
    meta = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            pid = d['paper_id']
            sec = d['section_type']
            if sec not in SECTIONS:
                continue
            versions = {v.get('actor'): v.get('text', '') for v in d.get('versions', [])}
            human = strip_placeholders(versions.get('human', ''))
            ai = strip_placeholders(versions.get('ai', ''))
            if len(clean_text(human).split()) < MIN_WORDS or len(clean_text(ai).split()) < MIN_WORDS:
                continue
            by_paper[pid][sec] = (human, ai)
            meta[pid] = {'role': d['split']['role'], 'field': d.get('field') or 'unknown'}
    papers = sorted(by_paper)
    if limit:
        papers = papers[:limit]
    domains = {p: meta[p]['field'] for p in papers}
    return papers, by_paper, domains, meta


def hawt_paper_split(papers: List[str], meta: Dict[str, dict], seed: int = 42):
    """Respect the benchmark calib/test papers; split calib into ref/cal by field."""
    rng = random.Random(seed)
    split = {}
    buckets = defaultdict(list)
    for p in papers:
        if meta[p]['role'] == 'test':
            split[p] = 'test'
        else:
            buckets[meta[p]['field']].append(p)
    for field in sorted(buckets):
        ps = sorted(buckets[field])
        rng.shuffle(ps)
        n = len(ps)
        n_ref = max(1, int(round(2 * n / 3)))
        for i, p in enumerate(ps):
            split[p] = 'ref' if i < n_ref else 'cal'
    return split


def load_public(max_per: int, seed: int):
    records = []
    for dataset, paths in TABLE2_BENCHMARKS.items():
        payload = load_benchmark_adapter(paths['human'], paths['machine'], max_per or None, seed)
        human = payload['human_texts']
        machine = [x for xs in payload['machine_texts_by_model'].values() for x in xs]
        h_ref, h_cal, h_test = split_three_way(human, .4, .2, seed)
        m_ref, m_cal, m_test = split_three_way(machine, .4, .2, seed)
        for role, parts in (('human', (h_ref, h_cal, h_test)), ('ai', (m_ref, m_cal, m_test))):
            for split, texts in zip(('ref', 'cal', 'test'), parts):
                for i, t in enumerate(texts):
                    records.append({'id': f'{dataset}|{role}|{split}|{i}', 'corpus': 'public',
                                    'dataset': dataset, 'paper_id': f'{dataset}|{role}|{i}',
                                    'section': 'document', 'role': role, 'split': split,
                                    'text': t})
    return records


def load_controlled(max_per_domain: int, seed: int):
    """9 controlled settings: 3 domains x 3 generators; human split shared."""
    records = []
    humans = {}
    for d in TABLE1_MACHINE_DATASET_ORDER:
        texts = load_human_json(COLLECTED / {'XSum': 'xsum_human.json',
                                             'WritingPrompts': 'wp_human.json',
                                             'ArXiv': 'arxiv_human.json'}[d])
        if max_per_domain:
            texts = texts[:max_per_domain]
        humans[d] = split_three_way(texts, .4, .2, seed)
    machines = {}
    for model in ('Claude', 'Gemini', 'GPT4'):
        all_texts = load_machine_json(COLLECTED / f'{model}_machine_test.json')
        machines[model] = {}
        start = 0
        for d in TABLE1_MACHINE_DATASET_ORDER:
            n = len(load_human_json(COLLECTED / {'XSum': 'xsum_human.json',
                                                 'WritingPrompts': 'wp_human.json',
                                                 'ArXiv': 'arxiv_human.json'}[d]))
            chunk = all_texts[start:start + n]
            if max_per_domain:
                chunk = chunk[:max_per_domain]
            machines[model][d] = split_three_way(chunk, .4, .2, seed)
            start += n
    for d in TABLE1_MACHINE_DATASET_ORDER:
        for split, texts in zip(('ref', 'cal', 'test'), humans[d]):
            for i, t in enumerate(texts):
                records.append({'id': f'{d}|human|{split}|{i}', 'corpus': 'controlled',
                                'dataset': d, 'generator': 'human', 'domain': d,
                                'paper_id': f'{d}|human|{i}', 'section': 'document',
                                'role': 'human', 'split': split, 'text': t})
        for model in ('Claude', 'Gemini', 'GPT4'):
            for split, texts in zip(('ref', 'cal', 'test'), machines[model][d]):
                for i, t in enumerate(texts):
                    records.append({'id': f'{d}|{model}|{split}|{i}', 'corpus': 'controlled',
                                    'dataset': d, 'generator': model, 'domain': d,
                                    'paper_id': f'{d}|{model}|{i}', 'section': 'document',
                                    'role': 'ai', 'split': split, 'text': t})
    return records


# --------------------------------------------------------------------------- #
# extraction driver
# --------------------------------------------------------------------------- #
def extract_corpus(corpus: str, embedder, limit: int = 0):
    if corpus in HAWT_TRACKS:
        papers, by_paper, domains, meta = load_hawt(corpus, limit)
        split = hawt_paper_split(papers, meta, 42)
        todo = []
        for pid in papers:
            for sec, (human, ai) in by_paper[pid].items():
                todo.append((f'{pid}|human|{sec}', pid, sec, 'human', split[pid], human))
                todo.append((f'{pid}|ai|{sec}', pid, sec, 'ai', split[pid], ai))
    elif corpus == 'public':
        todo = [(r['id'], r['paper_id'], r['section'], r['role'], r['split'], r['text'])
                for r in load_public(limit or 1000, 42)]
    elif corpus == 'controlled':
        todo = [(r['id'], r['paper_id'], r['section'], r['role'], r['split'], r['text'])
                for r in load_controlled(limit or 400, 42)]
    else:
        raise SystemExit(f'unknown corpus {corpus}')

    out = []
    t0 = time.time()
    for n, (rid, pid, sec, role, split, text) in enumerate(todo, 1):
        rec = {'id': rid, 'paper_id': pid, 'section': sec, 'role': role, 'split': split}
        rec.update(extract_record(embedder, text))
        out.append(rec)
        if n % 50 == 0:
            print(json.dumps({'corpus': corpus, 'done': n, 'total': len(todo),
                              'sec_per_doc': round((time.time() - t0) / n, 3)}), flush=True)
    path = CACHE / f'{corpus}.json'
    write(path, out)
    print(json.dumps({'cache': str(path), 'records': len(out)}), flush=True)
    return out


# --------------------------------------------------------------------------- #
# scoring methods
# --------------------------------------------------------------------------- #
def feat_matrix(recs):
    return np.asarray([r['features'] for r in recs], dtype=float)


def pooled_matrix(recs):
    x = np.asarray([r['pooled'] for r in recs], dtype=float)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def nsgk_arrays(recs):
    return np.asarray([r['nsgk_spec'] for r in recs]), np.asarray([r['nsgk_ent'] for r in recs])


def nsgk_score(ref_h, ref_m, target):
    """RBF kernel score mean K(x,m) - mean K(x,h), NSGK defaults."""
    hs, he = nsgk_arrays(ref_h)
    ms, me = nsgk_arrays(ref_m)
    ts, te = nsgk_arrays(target)
    mu, sd = float(he.mean()), float(he.std() + 1e-12)
    hn = np.column_stack([hs, (he - mu) / sd])
    mn = np.column_stack([ms, (me - mu) / sd])
    tn = np.column_stack([ts, (te - mu) / sd])
    out = np.zeros(len(tn))
    for lo in range(0, len(tn), 512):  # bound the (batch x refs) distance tensor
        part = tn[lo:lo + 512]
        hd = ((part[:, None, :-1] - hn[None, :, :-1]) ** 2).sum(-1) \
             + NSGK_ALPHA * (part[:, None, -1] - hn[None, :, -1]) ** 2
        md = ((part[:, None, :-1] - mn[None, :, :-1]) ** 2).sum(-1) \
             + NSGK_ALPHA * (part[:, None, -1] - mn[None, :, -1]) ** 2
        # Higher score = closer to machine references (paper's orientation).
        out[lo:lo + 512] = np.exp(-md).mean(1) - np.exp(-hd).mean(1)
    return out


def oof_scores(fit_predict, X_cal, y_cal, X_all, seed: int = 42):
    """Out-of-fold calibration predictions + full-fit predictions for all rows."""
    oof = np.zeros(len(X_cal))
    skf = StratifiedKFold(n_splits=min(5, max(2, int(y_cal.sum()), int((1 - y_cal).sum()))),
                          shuffle=True, random_state=seed)
    for tr, te in skf.split(X_cal, y_cal):
        pred = fit_predict(X_cal[tr], y_cal[tr])
        oof[te] = pred(X_cal[te])
    return oof, fit_predict(X_cal, y_cal)(X_all)


def build_scores(recs, seed: int = 42):
    """Return {method: score array over recs} plus calibration helpers."""
    idx = {split: [i for i, r in enumerate(recs) if r['split'] == split]
           for split in ('ref', 'cal', 'test')}
    cal = [recs[i] for i in idx['cal']]
    ref = [recs[i] for i in idx['ref']]
    y_cal = np.asarray([1 if r['role'] == 'ai' else 0 for r in cal])
    methods: Dict[str, np.ndarray] = {}

    # MultiScale weighted rank fusion; directions/weights from calibration only.
    dirs, weights, rank_score, vote_score = calibration_fusion(
        feat_matrix(cal), y_cal, feat_matrix(recs))
    methods['ms_rank'] = rank_score
    methods['ms_vote'] = vote_score

    # MultiScale logistic calibration with out-of-fold calibration scores.
    F = feat_matrix(recs)
    Fc = F[idx['cal']]
    mu, sd = Fc.mean(0), Fc.std(0) + 1e-8
    Fz, Fcz = (F - mu) / sd, (Fc - mu) / sd

    def fit_logreg(X, y):
        m = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=seed).fit(X, y)
        return lambda Z: m.predict_proba(Z)[:, 1]

    oof, allp = oof_scores(fit_logreg, Fcz, y_cal, Fz, seed)
    ms_log = allp.copy(); ms_log[idx['cal']] = oof
    methods['ms_logistic'] = ms_log

    # Original NSGK kernel.
    ref_h = [r for r in ref if r['role'] == 'human']
    ref_m = [r for r in ref if r['role'] == 'ai']
    if ref_h and ref_m:
        methods['nsgk_kernel'] = nsgk_score(ref_h, ref_m, recs)
    else:
        methods['nsgk_kernel'] = np.full(len(recs), np.nan)

    # Pooled-embedding kNN (k=5, distance-weighted) and RBF-SVM.
    X = pooled_matrix(recs)
    Xc = pooled_matrix(cal)
    sim = X @ Xc.T
    k = min(5, len(cal))
    knn = np.zeros(len(recs))
    for i in range(len(recs)):
        order = np.argsort(-sim[i])
        if recs[i]['split'] == 'cal':
            order = [j for j in order if cal[j]['id'] != recs[i]['id']]
        top = order[:k]
        w = np.clip(sim[i, top], 0, None) + 1e-9
        knn[i] = float(np.sum(w * y_cal[top]) / np.sum(w))
    methods['pooled_knn'] = knn

    def fit_svm(Xa, y):
        m = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=seed).fit(Xa, y)
        return lambda Z: m.decision_function(Z)

    oof, allp = oof_scores(fit_svm, Xc, y_cal, X, seed)
    svm_scores = allp.copy(); svm_scores[idx['cal']] = oof
    methods['pooled_svm'] = svm_scores

    # Mean adjacent cosine, oriented on calibration.
    a = np.asarray([r['adjacent'] for r in recs])
    y = np.asarray([1 if r['role'] == 'ai' else 0 for r in cal])
    a_cal = a[idx['cal']]
    direction = 1.0 if auc(y, a_cal) >= .5 else -1.0
    methods['adjacent'] = direction * a

    # Length/style-only logistic baseline, also out-of-fold on calibration.
    L = np.asarray([[math.log1p(r['words']), math.log1p(r['sents']), r['mean_sent_len']]
                    for r in recs])
    mu, sd = L[idx['cal']].mean(0), L[idx['cal']].std(0) + 1e-8
    Lz, Lcz = (L - mu) / sd, (L[idx['cal']] - mu) / sd
    oof, allp = oof_scores(fit_logreg, Lcz, y_cal, Lz, seed)
    length_scores = allp.copy(); length_scores[idx['cal']] = oof
    methods['length_only'] = length_scores

    return methods, idx


# --------------------------------------------------------------------------- #
# analyses
# --------------------------------------------------------------------------- #
def operating_point(cal_recs, cal_scores, test_recs, test_scores, target_fpr):
    human_cal = [s for r, s in zip(cal_recs, cal_scores) if r['role'] == 'human']
    thr = float(np.quantile(human_cal, 1 - target_fpr))
    test_h = [s for r, s in zip(test_recs, test_scores) if r['role'] == 'human']
    test_a = [s for r, s in zip(test_recs, test_scores) if r['role'] == 'ai']
    k_fp = sum(1 for s in test_h if s > thr)
    k_tp = sum(1 for s in test_a if s > thr)
    fpr = wilson(k_fp, len(test_h))
    tpr = wilson(k_tp, len(test_a))
    return {'threshold': thr, 'fpr': round(fpr[0], 3), 'fpr_ci': [round(fpr[1], 3), round(fpr[2], 3)],
            'tpr': round(tpr[0], 3), 'tpr_ci': [round(tpr[1], 3), round(tpr[2], 3)],
            'n_human': len(test_h), 'n_ai': len(test_a)}


def paper_level(recs, scores):
    """Aggregate section scores to paper level (mean)."""
    by = defaultdict(list)
    meta = {}
    for r, s in zip(recs, scores):
        key = (r['paper_id'], r['role'])
        by[key].append(s)
        meta[key] = r
    out = []
    for (pid, role), vals in by.items():
        out.append({'paper_id': pid, 'role': role, 'score': float(np.mean(vals)),
                    'split': meta[(pid, role)]['split']})
    return out


def length_match(human, ai, caliper=0.10):
    """One-to-one nearest match on log word count."""
    hs = sorted(human, key=lambda r: r['words'])
    ai = sorted(ai, key=lambda r: r['words'])
    used = set()
    pairs = []
    for h in hs:
        best, best_d = None, 1e9
        for j, a in enumerate(ai):
            if j in used:
                continue
            d = abs(math.log1p(h['words']) - math.log1p(a['words']))
            if d < best_d:
                best, best_d = j, d
        if best is not None and best_d <= caliper:
            used.add(best)
            pairs.append((h, ai[best]))
    return pairs


def analyze_corpus(corpus: str, seed: int = 42):
    recs = read(CACHE / f'{corpus}.json')
    by_id = {r['id']: i for i, r in enumerate(recs)}
    methods, idx = build_scores(recs, seed)
    cal = [recs[i] for i in idx['cal']]
    test = [recs[i] for i in idx['test']]
    y_test = [1 if r['role'] == 'ai' else 0 for r in test]

    result = {'corpus': corpus, 'counts': {k: len(idx[k]) for k in idx}, 'methods': {}}
    rows = []
    perdoc = []
    for m, scores in methods.items():
        if np.all(np.isnan(scores)):
            continue
        s_test = scores[idx['test']]
        a, lo, hi = bootstrap_auc(y_test, s_test)
        entry = {'auc': round(a, 3), 'auc_ci': [round(lo, 3), round(hi, 3)]}
        for fpr in (.01, .05):
            entry[f'op_{int(fpr*100)}'] = operating_point(cal, scores[idx['cal']], test, s_test, fpr)
        result['methods'][m] = entry

        # paper-level (HAWT only; one row per paper-role)
        if corpus in HAWT_TRACKS:
            pl = paper_level(test, s_test)
            yp = [1 if r['role'] == 'ai' else 0 for r in pl]
            groups = [r['paper_id'] for r in pl]
            pa, plo, phi = bootstrap_auc(yp, [r['score'] for r in pl], groups)
            result['methods'][m]['paper_auc'] = round(pa, 3)
            result['methods'][m]['paper_auc_ci'] = [round(plo, 3), round(phi, 3)]

        for r, s in zip(test, s_test):
            perdoc.append({'method': m, **{k: r[k] for k in
                          ('id', 'paper_id', 'section', 'role', 'split', 'words', 'sents')},
                           'score': float(s)})
            rows.append({'method': m, 'role': r['role'], 'section': r['section'],
                         'words': r['words'], 'sents': r['sents'], 'score': float(s),
                         'paper_id': r['paper_id']})

    # length matching, per section (test split)
    lm = {}
    for sec in sorted({r['section'] for r in test}):
        hs = [r for r in test if r['section'] == sec and r['role'] == 'human']
        ai = [r for r in test if r['section'] == sec and r['role'] == 'ai']
        pairs = length_match(hs, ai)
        if not pairs:
            continue
        lm[sec] = {'pairs': len(pairs),
                   'human_words': stats([h['words'] for h, _ in pairs]),
                   'ai_words': stats([a['words'] for _, a in pairs])}
        for m in methods:
            if np.all(np.isnan(methods[m])):
                continue
            sh = [methods[m][by_id[h['id']]] for h, _ in pairs]
            sa = [methods[m][by_id[a['id']]] for _, a in pairs]
            lm[sec][m] = round(auc([0] * len(sh) + [1] * len(sa), sh + sa), 3)
        # Overlap-restricted: keep only documents inside the shared word-count
        # range, where both classes are actually observed.
        hw = [r['words'] for r in hs]; aw = [r['words'] for r in ai]
        lo, hi = max(min(hw), min(aw)), min(max(hw), max(aw))
        h_ov = [r for r in hs if lo <= r['words'] <= hi]
        a_ov = [r for r in ai if lo <= r['words'] <= hi]
        if h_ov and a_ov:
            lm[sec]['overlap'] = {'least': lo, 'most': hi, 'n_human': len(h_ov), 'n_ai': len(a_ov)}
            for m in methods:
                if np.all(np.isnan(methods[m])):
                    continue
                sh = [methods[m][by_id[r['id']]] for r in h_ov]
                sa = [methods[m][by_id[r['id']]] for r in a_ov]
                lm[sec]['overlap'][m] = round(auc([0] * len(sh) + [1] * len(sa), sh + sa), 3)
        # Length-stratified: AUROC inside joint log-length deciles, averaged by
        # the number of pairs that each decile contributes.
        logs = [math.log1p(r['words']) for r in hs + ai]
        edges = np.quantile(logs, np.linspace(0, 1, 11))
        edges = np.unique(edges)
        strat = {}
        for m in methods:
            if np.all(np.isnan(methods[m])):
                continue
            num = den = 0.0
            for lo_i, hi_i in zip(edges[:-1], edges[1:]):
                bh = [r for r in hs if lo_i <= math.log1p(r['words']) <= hi_i]
                ba = [r for r in ai if lo_i <= math.log1p(r['words']) <= hi_i]
                if len(bh) < 5 or len(ba) < 5:
                    continue
                sh = [methods[m][by_id[r['id']]] for r in bh]
                sa = [methods[m][by_id[r['id']]] for r in ba]
                a_bin = auc([0] * len(sh) + [1] * len(sa), sh + sa)
                w_bin = min(len(bh), len(ba))
                num += a_bin * w_bin; den += w_bin
            if den:
                strat[m] = round(num / den, 3)
        lm[sec]['binned'] = strat
    result['length_matched'] = lm

    write(RESULTS / f'{corpus}_summary.json', result)
    with (RESULTS / f'{corpus}_perdoc.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(perdoc[0]))
        w.writeheader(); w.writerows(perdoc)
    print(json.dumps({'corpus': corpus, 'summary': str(RESULTS / f'{corpus}_summary.json')}, ensure_ascii=False))
    return result


def markdown(corpus: str, result: dict):
    lines = [f'# {corpus}', '', f"counts: {result['counts']}", '',
             '| method | AUROC | 95% CI | paper AUROC | TPR@1%FPR | TPR@5%FPR |',
             '|---|---|---|---|---|---|']
    for m, e in result['methods'].items():
        lines.append(f"| {m} | {e['auc']:.3f} | [{e['auc_ci'][0]:.3f}, {e['auc_ci'][1]:.3f}] | "
                     f"{e.get('paper_auc', float('nan')):.3f} | "
                     f"{e['op_1']['tpr']:.3f} | {e['op_5']['tpr']:.3f} |")
    lines += ['', '## length-matched AUROC', '']
    for sec, d in result['length_matched'].items():
        vals = {k: v for k, v in d.items() if k in result['methods']}
        lines.append(f"- {sec}: pairs={d['pairs']}, " + ', '.join(f'{k}={v:.3f}' for k, v in vals.items()))
        ov = d.get('overlap')
        if ov:
            ovvals = {k: v for k, v in ov.items() if k in result['methods']}
            lines.append(f"  overlap [{ov['least']},{ov['most']}] words, "
                         f"{ov['n_human']}H/{ov['n_ai']}AI: "
                         + ', '.join(f'{k}={v:.3f}' for k, v in ovvals.items()))
        bn = d.get('binned') or {}
        if bn:
            lines.append('  length-decile stratified: '
                         + ', '.join(f'{k}={v:.3f}' for k, v in bn.items()))
    return '\n'.join(lines)


def analyze_groups(corpus: str, seed: int = 42):
    """Per-dataset (public) or per-domain x generator (controlled) AUROC.

    The submitted tables report one number per dataset and per domain-generator
    cell; pooling everything into one AUROC changes the task, so the revision
    recomputes each cell with its own references and calibration, exactly as the
    original protocol did.
    """
    recs = read(CACHE / f'{corpus}.json')
    groups = defaultdict(list)
    if corpus == 'public':
        for r in recs:
            groups[r['id'].split('|')[0]].append(r)
    elif corpus == 'controlled':
        humans = defaultdict(list); ais = defaultdict(dict)
        for r in recs:
            d, who = r['id'].split('|')[:2]
            if r['role'] == 'human':
                humans[d].append(r)
            else:
                ais[d].setdefault(who, []).append(r)
        for d in humans:
            for g, xs in ais[d].items():
                groups[f'{d}|{g}'] = humans[d] + xs
    else:
        raise SystemExit('analyze_groups supports public and controlled')
    out = {}
    for name, sub in sorted(groups.items()):
        methods, idx = build_scores(sub, seed)
        ti = idx['test']
        y = [1 if sub[i]['role'] == 'ai' else 0 for i in ti]
        out[name] = {m: round(auc(y, s[ti]), 3) for m, s in methods.items()
                     if not np.all(np.isnan(s))}
    write(RESULTS / f'{corpus}_groups.json', out)
    print(json.dumps(out, indent=1)[:800], flush=True)
    return out


# --------------------------------------------------------------------------- #
# extra experiments (shuffle, mixed, reference-size, generator transfer)
# --------------------------------------------------------------------------- #
def shuffle_control(corpus: str, embedder, n_papers=150, seed=42):
    papers, by_paper, domains, meta = load_hawt(corpus)
    split = hawt_paper_split(papers, meta, seed)
    test_papers = [p for p in papers if split[p] == 'test'][:n_papers]
    recs = read(CACHE / f'{corpus}.json')
    by_id = {r['id']: i for i, r in enumerate(recs)}
    rng = random.Random(seed)
    shuffled = []
    original_ids = []
    for pid in test_papers:
        for sec, (human, ai) in by_paper[pid].items():
            for role, text in (('human', human), ('ai', ai)):
                sents = simple_sentence_split(text)
                rng.shuffle(sents)
                rec = {'id': f'{pid}|{role}|{sec}|shuf', 'paper_id': pid,
                       'section': sec, 'role': role, 'split': 'test'}
                rec.update(extract_record(embedder, ' '.join(sents)))
                shuffled.append(rec)
                original_ids.append(f'{pid}|{role}|{sec}')
    # The rebuttal promises sentence order shuffled in *references and queries*.
    # Shuffle the calibration documents the same way, so directions, weights and
    # feature-normalization statistics all come from order-destroyed text.
    cal_papers = [p for p in papers if split[p] == 'cal']
    shuffled_cal = []
    for pid in cal_papers:
        for sec, (human, ai) in by_paper[pid].items():
            for role, text in (('human', human), ('ai', ai)):
                sents = simple_sentence_split(text)
                rng.shuffle(sents)
                rec = {'id': f'{pid}|{role}|{sec}|shufcal', 'paper_id': pid,
                       'section': sec, 'role': role, 'split': 'cal'}
                rec.update(extract_record(embedder, ' '.join(sents)))
                shuffled_cal.append(rec)
    # calibration directions/weights from the original cache
    methods, idx = build_scores(recs, seed)
    cal = [recs[i] for i in idx['cal']]
    y_cal = np.asarray([1 if r['role'] == 'ai' else 0 for r in cal])
    y_cal_sh = np.asarray([1 if r['role'] == 'ai' else 0 for r in shuffled_cal])
    dirs, weights, _, _ = calibration_fusion(feat_matrix(cal), y_cal, feat_matrix(cal))
    sh_scores = calibration_fusion(feat_matrix(cal), y_cal, feat_matrix(shuffled))[2]
    sh_cal_scores = calibration_fusion(feat_matrix(shuffled_cal), y_cal_sh,
                                       feat_matrix(shuffled))[2]
    orig_scores = np.asarray([methods['ms_rank'][by_id[i]] for i in original_ids])
    y = [1 if r['role'] == 'ai' else 0 for r in shuffled]
    out = {'corpus': corpus, 'papers': len(test_papers), 'n': len(shuffled),
           'original_auc': round(auc(y, orig_scores), 3),
           'shuffled_query_auc': round(auc(y, sh_scores), 3),
           'shuffled_all_auc': round(auc(y, sh_cal_scores), 3)}
    write(RESULTS / f'{corpus}_shuffle.json', out)
    print(json.dumps(out), flush=True)
    return out


def mixed_control(corpus: str, embedder, n_papers=100, seed=42):
    papers, by_paper, domains, meta = load_hawt(corpus)
    split = hawt_paper_split(papers, meta, seed)
    test_papers = [p for p in papers if split[p] == 'test'][:n_papers]
    recs = read(CACHE / f'{corpus}.json')
    methods, idx = build_scores(recs, seed)
    cal = [recs[i] for i in idx['cal']]
    y_cal = np.asarray([1 if r['role'] == 'ai' else 0 for r in cal])
    cal_h = [s for r, s in zip(cal, methods['ms_rank'][idx['cal']]) if r['role'] == 'human']
    thr = float(np.quantile(cal_h, .95))
    rng = random.Random(seed)
    mixed_recs = []
    keys = []
    for pid in test_papers:
        for sec, (human, ai) in by_paper[pid].items():
            hs = simple_sentence_split(human)
            as_ = simple_sentence_split(ai)
            n = min(len(hs), len(as_))
            for ratio in (.25, .5, .75):
                mixed = []
                for i in range(n):
                    mixed.append(as_[i] if rng.random() < ratio else hs[i])
                rec = {'id': f'{pid}|mix{ratio}|{sec}', 'paper_id': pid, 'section': sec,
                       'role': 'mixed', 'split': 'test'}
                rec.update(extract_record(embedder, ' '.join(mixed)))
                mixed_recs.append(rec)
                keys.append((pid, sec, ratio))
    scores = calibration_fusion(feat_matrix(cal), y_cal, feat_matrix(mixed_recs))[2]
    rows = [{'paper_id': pid, 'section': sec, 'ai_ratio': ratio,
             'score': float(s), 'flagged': bool(s > thr)}
            for (pid, sec, ratio), s in zip(keys, scores)]
    summary = {}
    for ratio in (.25, .5, .75):
        sub = [r for r in rows if r['ai_ratio'] == ratio]
        summary[str(ratio)] = {'n': len(sub), 'flag_rate': round(sum(r['flagged'] for r in sub) / len(sub), 3)}
    out = {'corpus': corpus, 'papers': len(test_papers), 'threshold': thr, 'by_ratio': summary}
    write(RESULTS / f'{corpus}_mixed.json', out)
    print(json.dumps(out), flush=True)
    return out


def reference_size(corpus: str, seed=42, sizes=(5, 10, 20, 40, 80), reps=5):
    """Original NSGK references/class and MultiScale calibration papers/class.

    For MultiScale the calibration *papers* are subsampled and all their
    sections are used, so a size of n uses roughly 3n calibration documents per
    class.  ``reps`` random draws are averaged to reduce subsampling noise.
    """
    recs = read(CACHE / f'{corpus}.json')
    ref = [r for r in recs if r['split'] == 'ref']
    cal = [r for r in recs if r['split'] == 'cal']
    test = [r for r in recs if r['split'] == 'test']
    rh = [r for r in ref if r['role'] == 'human']
    rm = [r for r in ref if r['role'] == 'ai']
    cal_papers = sorted({r['paper_id'] for r in cal})
    rng = random.Random(seed)
    y = [1 if r['role'] == 'ai' else 0 for r in test]
    out = {'corpus': corpus, 'sizes': {}}
    for n in sizes:
        row = {}
        if n <= len(rh) and n <= len(rm):
            vals = []
            for _ in range(reps):
                h = rng.sample(rh, n); m = rng.sample(rm, n)
                vals.append(auc(y, nsgk_score(h, m, test)))
            row['nsgk_kernel'] = round(float(np.mean(vals)), 3)
        if n <= len(cal_papers):
            vals = []
            for _ in range(reps):
                chosen = set(rng.sample(cal_papers, n))
                sub = [r for r in cal if r['paper_id'] in chosen]
                y_cal = np.asarray([1 if r['role'] == 'ai' else 0 for r in sub])
                if y_cal.min() == y_cal.max():
                    continue
                _, _, rank, _ = calibration_fusion(feat_matrix(sub), y_cal, feat_matrix(test))
                vals.append(auc(y, rank))
            if vals:
                row['ms_rank'] = round(float(np.mean(vals)), 3)
        if row:
            out['sizes'][str(n)] = row
    write(RESULTS / f'{corpus}_refsize.json', out)
    print(json.dumps(out), flush=True)
    return out


def cross_track(seed=42):
    """Generator transfer on HAWT: calibrate on one track, test on the other.

    Both tracks share the same papers, so test papers remain disjoint from the
    calibration papers used to set directions and weights.
    """
    out = {}
    caches = {t: read(CACHE / f'{t}.json') for t in ('hawt_llama', 'hawt_agent')}
    for src, dst in (('hawt_llama', 'hawt_agent'), ('hawt_agent', 'hawt_llama')):
        recs_src, recs_dst = caches[src], caches[dst]
        cal = [r for r in recs_src if r['split'] == 'cal']
        test = [r for r in recs_dst if r['split'] == 'test']
        y_cal = np.asarray([1 if r['role'] == 'ai' else 0 for r in cal])
        y_test = [1 if r['role'] == 'ai' else 0 for r in test]
        _, _, rank, _ = calibration_fusion(feat_matrix(cal), y_cal, feat_matrix(test))
        same = [r for r in recs_dst if r['split'] == 'cal']
        _, _, rank_same, _ = calibration_fusion(feat_matrix(same),
                                                np.asarray([1 if r['role'] == 'ai' else 0 for r in same]),
                                                feat_matrix(test))
        out[f'{src}->{dst}'] = {
            'transfer_auc': round(auc(y_test, rank), 3),
            'recalibrated_auc': round(auc(y_test, rank_same), 3),
            'n_test': len(test)}
    write(RESULTS / 'hawt_cross_track.json', out)
    print(json.dumps(out), flush=True)
    return out


def logo_controlled(embedder, max_per_domain=400, seed=42):
    recs = read(CACHE / 'controlled.json')

    def gen_of(r):
        return 'human' if r['role'] == 'human' else r['id'].split('|')[1]

    result = {}
    for held in ('Claude', 'Gemini', 'GPT4'):
        cal = [r for r in recs if r['split'] == 'cal' and
               (r['role'] == 'human' or gen_of(r) != held)]
        test = [r for r in recs if r['split'] == 'test' and
                (r['role'] == 'human' or gen_of(r) == held)]
        y_cal = np.asarray([1 if r['role'] == 'ai' else 0 for r in cal])
        y_test = [1 if r['role'] == 'ai' else 0 for r in test]
        _, _, rank, _ = calibration_fusion(feat_matrix(cal), y_cal, feat_matrix(test))
        result[held] = round(auc(y_test, rank), 3)
    write(RESULTS / 'controlled_logo.json', result)
    print(json.dumps(result), flush=True)
    return result


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['extract', 'analyze', 'all', 'extra'], required=True)
    p.add_argument('--corpus', required=True,
                   choices=['hawt_llama', 'hawt_agent', 'public', 'controlled', 'all'])
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--device', default=None)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--embed-model', default=DEFAULT_EMBED_MODEL)
    p.add_argument('--extra', choices=['shuffle', 'mixed', 'refsize', 'logo', 'cross', 'groups'],
                   default=None)
    a = p.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    corpora = list(HAWT_TRACKS) + ['public', 'controlled'] if a.corpus == 'all' else [a.corpus]

    embedder = None
    if a.stage in ('extract', 'all') or a.extra in ('shuffle', 'mixed', 'logo'):
        embedder = get_cached_embedder(a.embed_model, a.device)

    for corpus in corpora:
        if a.stage in ('extract', 'all'):
            extract_corpus(corpus, embedder, a.limit)
        if a.stage in ('analyze', 'all'):
            result = analyze_corpus(corpus, a.seed)
            (RESULTS / f'{corpus}_summary.md').write_text(markdown(corpus, result), encoding='utf-8')
        if a.extra == 'shuffle':
            shuffle_control(corpus, embedder, seed=a.seed)
        elif a.extra == 'mixed':
            mixed_control(corpus, embedder, seed=a.seed)
        elif a.extra == 'refsize':
            reference_size(corpus, a.seed)
        elif a.extra == 'groups':
            analyze_groups(corpus, a.seed)
    if a.extra == 'logo':
        logo_controlled(embedder, seed=a.seed)
    if a.extra == 'cross':
        cross_track(seed=a.seed)


if __name__ == '__main__':
    main()
