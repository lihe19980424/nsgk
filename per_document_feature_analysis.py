#!/usr/bin/env python3
"""
Per-document NSGK-style features (curvature / spectrum / entropy) and stratified reports.

Reuses NSGKDetector + detector_interface helpers without modifying detector_interface.py.

Examples:
  python per_document_feature_analysis.py
  python per_document_feature_analysis.py --dataset realdet
  python per_document_feature_analysis.py --dataset realdet --plot --device cuda
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from tqdm import tqdm

from detector_interface import (
    DEFAULT_EMBED_MODEL,
    NSGKDetector,
    OUTPUT_DIR,
    clean_text,
    load_benchmark_adapter,
    simple_sentence_split,
    spectral_entropy,
)

_BASE = Path(__file__).resolve().parent
_DATA = _BASE / "Data"

# Presets: default JSON paths and output filename prefix (--human/--machine/--out-csv override)
DATASET_PRESETS: Dict[str, Dict[str, str]] = {
    "m4": {
        "human": str(_DATA / "M4" / "M4_human_test.json"),
        "machine": str(_DATA / "M4" / "M4_machine_test.json"),
        "prefix": "m4",
        "title": "M4",
    },
    "realdet": {
        "human": str(_DATA / "RealDet" / "RealDet_human_test.json"),
        "machine": str(_DATA / "RealDet" / "RealDet_machine_test.json"),
        "prefix": "realdet",
        "title": "RealDet",
    },
    "detectrl_multidomain": {
        "human": str(_DATA / "DetectRL" / "DetectRL_multidomain_human_test.json"),
        "machine": str(_DATA / "DetectRL" / "DetectRL_multidomain_machine_test.json"),
        "prefix": "detectrl_multidomain",
        "title": "DetectRL (multidomain)",
    },
    "collected_arxiv_gpt4": {
        "human": str(_DATA / "Collected data" / "arxiv_human.json"),
        "machine": str(_DATA / "Collected data" / "GPT4_machine_arxiv.json"),
        "prefix": "collected_arxiv_gpt4",
        "title": "Collected Arxiv (GPT4)",
    },
    "collected_xsum_gpt4": {
        "human": str(_DATA / "Collected data" / "xsum_human.json"),
        "machine": str(_DATA / "Collected data" / "GPT4_machine_xsum.json"),
        "prefix": "collected_xsum_gpt4",
        "title": "Collected XSum (GPT4)",
    },
    "collected_wp_gpt4": {
        "human": str(_DATA / "Collected data" / "wp_human.json"),
        "machine": str(_DATA / "Collected data" / "GPT4_machine_wp.json"),
        "prefix": "collected_wp_gpt4",
        "title": "Collected WritingPrompts (GPT4)",
    },
}


FEATURE_COLS = [
    "kappa_lvn_mean",
    "kappa_lvn_std",
    "kappa_lvn_var",
    "spectral_entropy",
    "low_freq_energy_ratio",
]


JsonObj = Union[Dict[str, object], List[object]]


def _load_json(path: Path) -> JsonObj:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_aligned_pairs_from_json_dicts(
    human_path: Path,
    machine_path: Path,
    max_pairs: Optional[int],
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """
    Special handling for GPABenchmark-like JSON:
      hum.json = {paper_id: human_text}
      gpt.json = {paper_id: machine_text}
    We align by shared keys (paper_id) and then optionally downsample pairs.
    """
    h_obj = _load_json(human_path)
    m_obj = _load_json(machine_path)
    if not (isinstance(h_obj, dict) and isinstance(m_obj, dict)):
        return [], []
    if not (h_obj and m_obj):
        return [], []
    if not all(isinstance(v, str) for v in h_obj.values()):
        return [], []
    if not all(isinstance(v, str) for v in m_obj.values()):
        return [], []

    keys = sorted(set(h_obj.keys()) & set(m_obj.keys()))
    if not keys:
        return [], []
    if max_pairs is not None and max_pairs > 0 and len(keys) > max_pairs:
        rng = random.Random(seed)
        keys = keys[:]
        rng.shuffle(keys)
        keys = keys[:max_pairs]
        keys.sort()

    human_texts = [clean_text(h_obj[k]) for k in keys if clean_text(h_obj[k])]
    machine_texts = [clean_text(m_obj[k]) for k in keys if clean_text(m_obj[k])]
    n = min(len(human_texts), len(machine_texts))
    return human_texts[:n], machine_texts[:n]


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return float("nan")
    v0, v1 = np.var(a, ddof=1), np.var(b, ddof=1)
    n0, n1 = a.size, b.size
    pooled = np.sqrt(((n0 - 1) * v0 + (n1 - 1) * v1) / max(n0 + n1 - 2, 1))
    if pooled < 1e-12:
        return float("nan")
    return float((np.mean(a) - np.mean(b)) / pooled)


def _roc_auc_mann_whitney(y_true: np.ndarray, scores: np.ndarray) -> float:
    """AUROC via rank-sum (no sklearn); higher score = more likely y=1."""
    y_true = np.asarray(y_true, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(scores)
    y_true = y_true[mask]
    scores = scores[mask]
    if y_true.size < 2 or np.unique(y_true).size < 2:
        return float("nan")
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    y_ord = y_true[order]
    n = y_true.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and scores[order[j]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j + 1) / 2.0
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y_ord == 1]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def roc_auc_binary_max_symmetric(y_true: np.ndarray, scores: np.ndarray) -> float:
    """AUROC with y=1 for machine; take max(AUC, 1-AUC) so score sign need not match."""
    base = _roc_auc_mann_whitney(y_true, scores)
    if not np.isfinite(base):
        return float("nan")
    return float(max(base, 1.0 - base))


def histogram_intersection_similarity(x0: np.ndarray, x1: np.ndarray, bins: int = 40) -> float:
    """Bhattacharyya-style histogram overlap: sum_k min(p_k, q_k) in [0,1]. Higher = more overlap."""
    x0 = np.asarray(x0, dtype=np.float64)
    x1 = np.asarray(x1, dtype=np.float64)
    x0 = x0[np.isfinite(x0)]
    x1 = x1[np.isfinite(x1)]
    if x0.size == 0 or x1.size == 0:
        return float("nan")
    lo = float(min(x0.min(), x1.min()))
    hi = float(max(x0.max(), x1.max()))
    if hi - lo < 1e-12:
        return 1.0
    h0, _ = np.histogram(x0, bins=bins, range=(lo, hi))
    h1, _ = np.histogram(x1, bins=bins, range=(lo, hi))
    h0 = h0.astype(np.float64)
    h1 = h1.astype(np.float64)
    h0 = h0 / (h0.sum() + 1e-12)
    h1 = h1 / (h1.sum() + 1e-12)
    return float(np.minimum(h0, h1).sum())


def quantile_bins(values: np.ndarray, n_buckets: int) -> np.ndarray:
    """Integer bucket ids 0..n_buckets-1; ties handled by numpy."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return v.astype(int)
    qs = np.linspace(0, 1, n_buckets + 1)
    edges = np.quantile(v, qs)
    edges[0] = -np.inf
    edges[-1] = np.inf
    return np.searchsorted(edges[1:-1], v, side="right").clip(0, n_buckets - 1)


@dataclass
class DocRow:
    doc_id: int
    label: str  # 'human' or 'machine'
    n_chars: int
    n_sents_orig: int
    n_sents_eff: int
    kappa_lvn_mean: float
    kappa_lvn_std: float
    kappa_lvn_var: float
    spectral_entropy: float
    low_freq_energy_ratio: float


def extract_per_doc_features(det: NSGKDetector, text: str, doc_id: int, label: str) -> DocRow:
    """
    Mirror NSGKDetector._extract geometry: LVN curvature, mean-center, rFFT spectrum,
    resize, normalize to prob mass, spectral_entropy; plus doc-level curvature stats
    and low-frequency energy ratio (first 16 bins, matching common omega cap ~15).
    """
    raw = clean_text(text) or "[EMPTY]"
    sents = simple_sentence_split(raw)
    n_sents_orig = len(sents)
    sents = det._expand_short(sents) if n_sents_orig < det.min_sentences else sents
    n_sents_eff = len(sents)

    emb = det._load_embedder().encode(sents)
    kappa_raw = det._curvature(emb)
    kappa_lvn = det._lvn(kappa_raw)
    kappa_tilde = kappa_lvn - np.mean(kappa_lvn)
    spec = np.abs(np.fft.rfft(kappa_tilde))
    if spec.size > 1:
        spec = spec[1:]
    spec = det._resize(spec)
    spec_sum = np.sum(spec) + 1e-12
    spec_norm = spec / spec_sum
    ent = spectral_entropy(spec_norm)
    L = min(16, spec_norm.size)
    low_ratio = float(np.sum(spec_norm[:L]))

    return DocRow(
        doc_id=doc_id,
        label=label,
        n_chars=len(raw),
        n_sents_orig=n_sents_orig,
        n_sents_eff=n_sents_eff,
        kappa_lvn_mean=float(np.mean(kappa_lvn)),
        kappa_lvn_std=float(np.std(kappa_lvn)),
        kappa_lvn_var=float(np.var(kappa_lvn)),
        spectral_entropy=float(ent),
        low_freq_energy_ratio=low_ratio,
    )


def rows_to_arrays(rows: Sequence[DocRow]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for col in FEATURE_COLS:
        out[col] = np.array([getattr(r, col) for r in rows], dtype=np.float64)
    return out


def report_block(
    title: str,
    human_rows: Sequence[DocRow],
    machine_rows: Sequence[DocRow],
) -> str:
    lines = [title, "=" * len(title)]
    y = np.array([0] * len(human_rows) + [1] * len(machine_rows))
    h_arr = rows_to_arrays(human_rows)
    m_arr = rows_to_arrays(machine_rows)

    for feat in FEATURE_COLS:
        h = h_arr[feat]
        m = m_arr[feat]
        d = cohens_d(m, h)  # machine minus human
        scores = np.concatenate([h, m])
        auc = roc_auc_binary_max_symmetric(y, scores)
        inter_sim = histogram_intersection_similarity(h, m)
        lines.append(
            f"  {feat}: Cohen's d (machine-human)={d:.4f} | AUROC(max sym)={auc:.4f} | "
            f"hist_overlap={inter_sim:.4f} (lower=more separable)"
        )
    lines.append("")
    return "\n".join(lines)


def report_buckets(
    bucket_name: str,
    bucket_ids: np.ndarray,
    all_rows: Sequence[DocRow],
    n_buckets: int,
) -> str:
    lines = [f"Stratified by {bucket_name} ({n_buckets} buckets)", "-" * 50]

    for b in range(n_buckets):
        idx = np.where(bucket_ids == b)[0]
        if idx.size == 0:
            continue
        h_idx = [i for i in idx if all_rows[i].label == "human"]
        m_idx = [i for i in idx if all_rows[i].label == "machine"]
        if len(h_idx) < 2 or len(m_idx) < 2:
            lines.append(f"  bucket {b}: skip (too few human={len(h_idx)} machine={len(m_idx)})")
            continue
        h_rows = [all_rows[i] for i in h_idx]
        m_rows = [all_rows[i] for i in m_idx]
        lines.append(f"  bucket {b}: n_human={len(h_rows)} n_machine={len(m_rows)}")
        y = np.array([0] * len(h_rows) + [1] * len(m_rows))
        ha = rows_to_arrays(h_rows)
        ma = rows_to_arrays(m_rows)
        for feat in FEATURE_COLS:
            d = cohens_d(ma[feat], ha[feat])
            scores = np.concatenate([ha[feat], ma[feat]])
            auc = roc_auc_binary_max_symmetric(y, scores)
            lines.append(f"    {feat}: d={d:.4f} AUROC={auc:.4f}")
        lines.append("")
    return "\n".join(lines)


def paired_delta_metrics(
    human_vals: np.ndarray,
    machine_vals: np.ndarray,
) -> Dict[str, float]:
    """
    Pairwise metrics for a single feature:
    - win_rate: P(machine_feature > human_feature)
    - tie_rate: P(|delta| <= eps)
    - mean_delta / std_delta
    - sign_accuracy: win_rate + 0.5 * tie_rate
    """
    eps = 1e-12
    h = np.asarray(human_vals, dtype=np.float64)
    m = np.asarray(machine_vals, dtype=np.float64)
    mask = np.isfinite(h) & np.isfinite(m)
    h = h[mask]
    m = m[mask]
    if h.size == 0:
        return {
            "win_rate": float("nan"),
            "tie_rate": float("nan"),
            "mean_delta": float("nan"),
            "std_delta": float("nan"),
            "sign_accuracy": float("nan"),
        }
    delta = m - h
    win = float(np.mean(delta > eps))
    tie = float(np.mean(np.abs(delta) <= eps))
    mean_delta = float(np.mean(delta))
    std_delta = float(np.std(delta, ddof=1)) if delta.size >= 2 else float("nan")
    sign_acc = win + 0.5 * tie
    return {
        "win_rate": win,
        "tie_rate": tie,
        "mean_delta": mean_delta,
        "std_delta": std_delta,
        "sign_accuracy": float(sign_acc),
    }


def report_paired_delta(
    human_rows: Sequence[DocRow],
    machine_rows: Sequence[DocRow],
    n_buckets: int,
    paired_bucket_metric: str,
) -> str:
    assert len(human_rows) == len(machine_rows)
    n = len(human_rows)

    human_mat = rows_to_arrays(human_rows)
    machine_mat = rows_to_arrays(machine_rows)

    lines: List[str] = [
        "Paired-delta (scheme B) feature report",
        "=" * len("Paired-delta (scheme B) feature report"),
        f"n_pairs={n}",
        "",
        "Overall (all pairs)",
        "---------------------",
    ]

    for feat in FEATURE_COLS:
        mt = paired_delta_metrics(human_mat[feat], machine_mat[feat])
        lines.append(
            f"  {feat}: win_rate={mt['win_rate']:.4f} tie_rate={mt['tie_rate']:.4f} "
            f"sign_acc={mt['sign_accuracy']:.4f} mean_delta={mt['mean_delta']:.4f} std_delta={mt['std_delta']:.4f}"
        )

    # Optional stratification
    if n_buckets is not None and n_buckets > 1:
        if paired_bucket_metric == "avg_chars":
            pair_metric = np.array(
                [0.5 * (h.n_chars + m.n_chars) for h, m in zip(human_rows, machine_rows)], dtype=np.float64
            )
            bucket_name = "avg n_chars (quantile buckets)"
        elif paired_bucket_metric == "avg_sents":
            pair_metric = np.array(
                [0.5 * (h.n_sents_orig + m.n_sents_orig) for h, m in zip(human_rows, machine_rows)],
                dtype=np.float64,
            )
            bucket_name = "avg n_sents_orig (quantile buckets)"
        else:
            raise ValueError(f"Unknown paired_bucket_metric: {paired_bucket_metric}")

        bucket_ids = quantile_bins(pair_metric, n_buckets)
        lines.append("")
        lines.append(f"Stratified by {bucket_name} ({n_buckets} buckets)")
        lines.append("-" * 50)
        for b in range(n_buckets):
            idx = np.where(bucket_ids == b)[0]
            if idx.size == 0:
                continue
            lines.append(f"  bucket {b}: n_pairs={idx.size}")
            for feat in FEATURE_COLS:
                mt = paired_delta_metrics(human_mat[feat][idx], machine_mat[feat][idx])
                lines.append(
                    f"    {feat}: win_rate={mt['win_rate']:.4f} sign_acc={mt['sign_accuracy']:.4f} mean_delta={mt['mean_delta']:.4f}"
                )
            lines.append("")

    return "\n".join(lines)


def plot_overall_histograms(
    human_rows: Sequence[DocRow],
    machine_rows: Sequence[DocRow],
    out_path: Path,
    dataset_title: str,
) -> None:
    """Overlapping density histograms: intuitive view of human vs machine overlap."""
    import matplotlib.pyplot as plt

    y = np.array([0] * len(human_rows) + [1] * len(machine_rows))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()
    for idx, feat in enumerate(FEATURE_COLS):
        ax = axes_flat[idx]
        h = np.array([getattr(r, feat) for r in human_rows], dtype=np.float64)
        m = np.array([getattr(r, feat) for r in machine_rows], dtype=np.float64)
        lo = float(min(np.nanmin(h), np.nanmin(m)))
        hi = float(max(np.nanmax(h), np.nanmax(m)))
        if hi - lo < 1e-12:
            lo, hi = lo - 1.0, hi + 1.0
        bins = 40
        ax.hist(h, bins=bins, range=(lo, hi), alpha=0.55, label="Human", density=True, color="#1f77b4")
        ax.hist(m, bins=bins, range=(lo, hi), alpha=0.55, label="Machine", density=True, color="#ff7f0e")
        d = cohens_d(m, h)
        auc = roc_auc_binary_max_symmetric(y, np.concatenate([h, m]))
        ov = histogram_intersection_similarity(h, m)
        ax.set_title(f"{feat}\nCohen's d(m−h)={d:.3f}  AUROC={auc:.3f}  overlap={ov:.3f}")
        ax.set_ylabel("density")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.25)
    axes_flat[-1].axis("off")
    fig.suptitle(f"{dataset_title} per-document features (all pairs)", fontsize=14, y=1.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_stratified_two_features(
    rows: Sequence[DocRow],
    bucket_ids: np.ndarray,
    n_buckets: int,
    bucket_title: str,
    out_path: Path,
    dataset_title: str,
) -> None:
    """Best-discriminating features per bucket (spectral_entropy, low_freq_energy_ratio)."""
    import matplotlib.pyplot as plt

    subfeats = ["spectral_entropy", "low_freq_energy_ratio"]
    fig, axes = plt.subplots(n_buckets, len(subfeats), figsize=(10, 3.2 * n_buckets))
    if n_buckets == 1:
        axes = np.array([axes])
    for b in range(n_buckets):
        h_rows = [rows[i] for i in range(len(rows)) if bucket_ids[i] == b and rows[i].label == "human"]
        m_rows = [rows[i] for i in range(len(rows)) if bucket_ids[i] == b and rows[i].label == "machine"]
        y = np.array([0] * len(h_rows) + [1] * len(m_rows))
        for j, feat in enumerate(subfeats):
            ax = axes[b, j]
            if len(h_rows) < 2 or len(m_rows) < 2:
                ax.text(0.5, 0.5, "too few docs", ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off()
                continue
            h = np.array([getattr(r, feat) for r in h_rows], dtype=np.float64)
            m = np.array([getattr(r, feat) for r in m_rows], dtype=np.float64)
            lo = float(min(np.nanmin(h), np.nanmin(m)))
            hi = float(max(np.nanmax(h), np.nanmax(m)))
            if hi - lo < 1e-12:
                lo, hi = lo - 1.0, hi + 1.0
            ax.hist(h, bins=35, range=(lo, hi), alpha=0.55, label="Human", density=True, color="#1f77b4")
            ax.hist(m, bins=35, range=(lo, hi), alpha=0.55, label="Machine", density=True, color="#ff7f0e")
            d = cohens_d(m, h)
            auc = roc_auc_binary_max_symmetric(y, np.concatenate([h, m]))
            ax.set_title(f"bucket {b} | n_h={len(h_rows)} n_m={len(m_rows)}\n{feat}  d={d:.3f}  AUROC={auc:.3f}")
            if j == 0:
                ax.set_ylabel("density")
            ax.legend(fontsize=7, loc="upper right")
            ax.grid(True, alpha=0.25)
    fig.suptitle(f"{dataset_title} stratified by {bucket_title}", fontsize=13, y=1.01)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_paired_delta_histograms(
    human_rows: Sequence[DocRow],
    machine_rows: Sequence[DocRow],
    out_path: Path,
    dataset_title: str,
    file_prefix: str,
) -> None:
    """
    Paired-delta visualization (scheme B):
      delta = feature(machine) - feature(human)
    """
    import matplotlib.pyplot as plt

    assert len(human_rows) == len(machine_rows)
    n = len(human_rows)
    if n == 0:
        return

    deltas_by_feat: Dict[str, np.ndarray] = {}
    for feat in FEATURE_COLS:
        h = np.array([getattr(r, feat) for r in human_rows], dtype=np.float64)
        m = np.array([getattr(r, feat) for r in machine_rows], dtype=np.float64)
        delta = m - h
        deltas_by_feat[feat] = delta

    y = np.array([0] * n + [1] * n)  # dummy, kept for reuse of helper metrics if needed

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()
    for idx, feat in enumerate(FEATURE_COLS):
        ax = axes_flat[idx]
        d = np.asarray(deltas_by_feat[feat], dtype=np.float64)
        d = d[np.isfinite(d)]
        lo = float(np.nanmin(d))
        hi = float(np.nanmax(d))
        if hi - lo < 1e-12:
            lo, hi = lo - 1.0, hi + 1.0
        bins = 40
        ax.hist(d, bins=bins, range=(lo, hi), alpha=0.65, density=True, color="#3c6e9b")
        ax.axvline(0.0, color="black", linewidth=1.0, alpha=0.6)
        ax.set_xlabel(f"delta({feat}) = {feat}(machine) - {feat}(human)", fontsize=9)
        ax.set_ylabel("density")
        ax.set_title(f"{feat}\nmean={float(np.nanmean(d)):.3f} std={float(np.nanstd(d, ddof=1)):.3f}")
        ax.grid(True, alpha=0.25)

    axes_flat[-1].axis("off")
    fig.suptitle(f"{dataset_title}: paired-delta histograms", fontsize=14, y=1.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_paired_delta_boxplots(
    human_rows: Sequence[DocRow],
    machine_rows: Sequence[DocRow],
    bucket_title: str,
    bucket_ids: np.ndarray,
    n_buckets: int,
    out_path: Path,
    dataset_title: str,
    feat_names: Sequence[str] = ("spectral_entropy", "low_freq_energy_ratio"),
) -> None:
    """Box plots of paired deltas per bucket."""
    import matplotlib.pyplot as plt

    assert len(human_rows) == len(machine_rows)
    n = len(human_rows)
    if n == 0:
        return

    # Prepare delta arrays aligned with pairs
    deltas: Dict[str, np.ndarray] = {}
    for feat in feat_names:
        h = np.array([getattr(r, feat) for r in human_rows], dtype=np.float64)
        m = np.array([getattr(r, feat) for r in machine_rows], dtype=np.float64)
        deltas[feat] = m - h

    fig, axes = plt.subplots(1, len(feat_names), figsize=(12, 3.4))
    if len(feat_names) == 1:
        axes = np.array([axes])

    for j, feat in enumerate(feat_names):
        ax = axes[j]
        boxes = []
        for b in range(n_buckets):
            idx = np.where(bucket_ids == b)[0]
            d = deltas[feat][idx]
            d = d[np.isfinite(d)]
            boxes.append(d)
        ax.boxplot(boxes, labels=[str(b) for b in range(n_buckets)], showfliers=False)
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.6)
        ax.set_title(f"delta({feat}) by {bucket_title}")
        ax.set_xlabel("bucket")
        ax.set_ylabel(f"delta({feat})")
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(f"{dataset_title}: paired-delta boxplots", fontsize=14, y=1.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_csv(path: Path, rows: Sequence[DocRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "doc_id",
        "label",
        "n_chars",
        "n_sents_orig",
        "n_sents_eff",
        *FEATURE_COLS,
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "doc_id": r.doc_id,
                    "label": r.label,
                    "n_chars": r.n_chars,
                    "n_sents_orig": r.n_sents_orig,
                    "n_sents_eff": r.n_sents_eff,
                    **{k: getattr(r, k) for k in FEATURE_COLS},
                }
            )


def run_per_document_analysis(
    human_path: Path,
    machine_path: Path,
    out_csv: Path,
    out_report: Optional[Path],
    device: Optional[str],
    n_buckets: int,
    max_docs: Optional[int],
    plot_dir: Optional[Path],
    dataset_title: str,
    file_prefix: str,
    paired_delta: bool = False,
    paired_bucket: bool = False,
    paired_bucket_metric: str = "avg_chars",
    out_paired_report: Optional[Path] = None,
    seed: int = 42,
    embed_model_name: Optional[str] = None,
) -> None:
    # Prefer exact alignment when inputs are dict(paper_id->text) (e.g., GPABenchmark), else use repo adapter.
    human_texts, machine_texts = _load_aligned_pairs_from_json_dicts(
        human_path=human_path, machine_path=machine_path, max_pairs=max_docs, seed=seed
    )
    if not human_texts or not machine_texts:
        bench = load_benchmark_adapter(human_path, machine_path, max_per_dataset=max_docs)
        human_texts = bench["human_texts"]
        machine_texts = list(bench["machine_texts_by_model"].get("all", []))
        if not machine_texts:
            for v in bench["machine_texts_by_model"].values():
                machine_texts.extend(v)
    n = min(len(human_texts), len(machine_texts))
    if len(human_texts) != len(machine_texts):
        print(
            f"Warning: truncating to min count n={n} "
            f"(human={len(human_texts)} machine={len(machine_texts)})",
            file=sys.stderr,
        )
    human_texts = human_texts[:n]
    machine_texts = machine_texts[:n]

    resolved_embed_model = embed_model_name if embed_model_name is not None else DEFAULT_EMBED_MODEL
    det = NSGKDetector(embed_model_name=resolved_embed_model, device=device)

    rows: List[DocRow] = []
    for i, t in enumerate(tqdm(human_texts, desc="human")):
        rows.append(extract_per_doc_features(det, t, doc_id=i, label="human"))
    base = len(rows)
    for j, t in enumerate(tqdm(machine_texts, desc="machine")):
        rows.append(extract_per_doc_features(det, t, doc_id=base + j, label="machine"))

    save_csv(out_csv, rows)

    human_rows = [r for r in rows if r.label == "human"]
    machine_rows = [r for r in rows if r.label == "machine"]

    if paired_delta:
        # Pairwise evaluation (fairness preserved under prompt-aligned datasets)
        paired_report = report_paired_delta(
            human_rows=human_rows,
            machine_rows=machine_rows,
            n_buckets=n_buckets if paired_bucket else 1,
            paired_bucket_metric=paired_bucket_metric,
        )
        print(paired_report)
        if out_paired_report is not None:
            out_paired_report.parent.mkdir(parents=True, exist_ok=True)
            out_paired_report.write_text(paired_report, encoding="utf-8")
            print(f"Wrote paired-delta report: {out_paired_report}", file=sys.stderr)
        # Still write per-doc csv for reuse.

    report_parts = [
        f"{dataset_title} per-document feature report",
        f"human_path={human_path}",
        f"machine_path={machine_path}",
        f"n_pairs={n}",
        f"embed_model={resolved_embed_model}",
        "",
        report_block("Overall (all documents)", human_rows, machine_rows),
    ]

    n_chars = np.array([r.n_chars for r in rows])
    n_sents = np.array([r.n_sents_orig for r in rows])
    report_parts.append(report_buckets("n_chars", quantile_bins(n_chars, n_buckets), rows, n_buckets))
    report_parts.append(report_buckets("n_sents_orig", quantile_bins(n_sents, n_buckets), rows, n_buckets))

    report_text = "\n".join(report_parts)
    print(report_text)
    if out_report is not None:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(report_text, encoding="utf-8")
        print(f"Wrote report: {out_report}", file=sys.stderr)

    if plot_dir is not None:
        plot_overall_histograms(
            human_rows,
            machine_rows,
            plot_dir / f"{file_prefix}_per_document_features_overview.png",
            dataset_title=dataset_title,
        )
        plot_stratified_two_features(
            rows,
            quantile_bins(n_chars, n_buckets),
            n_buckets,
            "n_chars (quantile buckets)",
            plot_dir / f"{file_prefix}_per_document_by_n_chars.png",
            dataset_title=dataset_title,
        )
        plot_stratified_two_features(
            rows,
            quantile_bins(n_sents, n_buckets),
            n_buckets,
            "n_sents_orig (quantile buckets)",
            plot_dir / f"{file_prefix}_per_document_by_n_sents.png",
            dataset_title=dataset_title,
        )
        print(f"Wrote plots under: {plot_dir}", file=sys.stderr)

    # Paired-delta visualizations (scheme B)
    if plot_dir is not None and paired_delta:
        paired_overview_path = plot_dir / f"{file_prefix}_paired_delta_hist_overview.png"
        plot_paired_delta_histograms(
            human_rows=human_rows,
            machine_rows=machine_rows,
            out_path=paired_overview_path,
            dataset_title=dataset_title,
            file_prefix=file_prefix,
        )

        if paired_bucket and n_buckets > 1:
            # Pair-aligned length for fair bucketing
            if paired_bucket_metric == "avg_chars":
                pair_metric = np.array(
                    [0.5 * (h.n_chars + m.n_chars) for h, m in zip(human_rows, machine_rows)],
                    dtype=np.float64,
                )
                bucket_ids = quantile_bins(pair_metric, n_buckets)
                paired_bucket_name = "avg n_chars (paired)"
                out_chars_box = plot_dir / f"{file_prefix}_paired_delta_box_by_avg_chars.png"
                plot_paired_delta_boxplots(
                    human_rows=human_rows,
                    machine_rows=machine_rows,
                    bucket_title=paired_bucket_name,
                    bucket_ids=bucket_ids,
                    n_buckets=n_buckets,
                    out_path=out_chars_box,
                    dataset_title=dataset_title,
                )
            elif paired_bucket_metric == "avg_sents":
                pair_metric = np.array(
                    [0.5 * (h.n_sents_orig + m.n_sents_orig) for h, m in zip(human_rows, machine_rows)],
                    dtype=np.float64,
                )
                bucket_ids = quantile_bins(pair_metric, n_buckets)
                paired_bucket_name = "avg n_sents_orig (paired)"
                out_sents_box = plot_dir / f"{file_prefix}_paired_delta_box_by_avg_sents.png"
                plot_paired_delta_boxplots(
                    human_rows=human_rows,
                    machine_rows=machine_rows,
                    bucket_title=paired_bucket_name,
                    bucket_ids=bucket_ids,
                    n_buckets=n_buckets,
                    out_path=out_sents_box,
                    dataset_title=dataset_title,
                )
        print(f"Wrote paired-delta plots under: {plot_dir}", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Per-document NSGK-style features + stratified effect sizes (M4, RealDet, or custom JSON).",
    )
    p.add_argument(
        "--dataset",
        choices=sorted(DATASET_PRESETS.keys()),
        default="m4",
        help="Preset for JSON paths and output filenames (overridden by explicit --human/--machine/--out-csv).",
    )
    p.add_argument(
        "--dataset-title",
        type=str,
        default=None,
        help="Override dataset title used in the printed report/plot suptitle.",
    )
    p.add_argument(
        "--file-prefix",
        type=str,
        default=None,
        help="Override output file prefix used for plot names (report filenames controlled by --out-report/--out-csv).",
    )
    p.add_argument(
        "--human",
        type=Path,
        default=None,
        help="Human JSON (default: from --dataset preset)",
    )
    p.add_argument(
        "--machine",
        type=Path,
        default=None,
        help="Machine JSON (default: from --dataset preset)",
    )
    p.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Output CSV (default: outputs/<prefix>_per_document_features.csv from --dataset)",
    )
    p.add_argument(
        "--out-report",
        type=Path,
        default=None,
        help="Output report txt (default: outputs/<prefix>_per_document_report.txt)",
    )
    p.add_argument("--device", type=str, default=None, help="e.g. cuda or cpu")
    p.add_argument("--n-buckets", type=int, default=3, help="tertiles by default")
    p.add_argument("--max-docs", type=int, default=None, help="cap per class for quick tests")
    p.add_argument("--seed", type=int, default=42, help="random seed used when downsampling pairs")
    p.add_argument(
        "--embed-model",
        type=str,
        default=None,
        help=f"Embedding model path/name for NSGKDetector (default: {DEFAULT_EMBED_MODEL}).",
    )
    p.add_argument(
        "--plot",
        action="store_true",
        help="Write PNGs next to report: overview + stratified spectral_entropy/low_freq",
    )
    p.add_argument(
        "--plot-dir",
        type=Path,
        default=None,
        help="Directory for PNGs (default: same parent as --out-csv)",
    )
    p.add_argument(
        "--paired-delta",
        action="store_true",
        help="Use scheme B: evaluate per-prompt deltas (machine_feature - human_feature) instead of unpaired histogram overlap.",
    )
    p.add_argument(
        "--paired-bucket",
        action="store_true",
        help="When --paired-delta is set, stratify pairs by averaged length (avg chars / avg sents) using quantile buckets.",
    )
    p.add_argument(
        "--paired-bucket-metric",
        choices=["avg_chars", "avg_sents"],
        default="avg_chars",
        help="Paired bucket metric when --paired-bucket is enabled.",
    )
    p.add_argument(
        "--out-paired-report",
        type=Path,
        default=None,
        help="Output paired-delta report txt (default: outputs/<prefix>_paired_delta_report.txt).",
    )
    args = p.parse_args()

    preset = DATASET_PRESETS[args.dataset]
    human_path = Path(args.human) if args.human is not None else Path(preset["human"])
    machine_path = Path(args.machine) if args.machine is not None else Path(preset["machine"])
    prefix = args.file_prefix if args.file_prefix is not None else preset["prefix"]
    title = args.dataset_title if args.dataset_title is not None else preset["title"]
    out_csv = args.out_csv if args.out_csv is not None else OUTPUT_DIR / f"{prefix}_per_document_features.csv"
    out_report = (
        args.out_report if args.out_report is not None else OUTPUT_DIR / f"{prefix}_per_document_report.txt"
    )
    out_paired_report = args.out_paired_report if args.out_paired_report is not None else OUTPUT_DIR / f"{prefix}_paired_delta_report.txt"

    plot_dir: Optional[Path] = None
    if args.plot:
        plot_dir = args.plot_dir if args.plot_dir is not None else out_csv.parent

    run_per_document_analysis(
        human_path=human_path,
        machine_path=machine_path,
        out_csv=out_csv,
        out_report=out_report,
        device=args.device,
        n_buckets=args.n_buckets,
        max_docs=args.max_docs,
        plot_dir=plot_dir,
        dataset_title=title,
        file_prefix=prefix,
        paired_delta=args.paired_delta,
        paired_bucket=args.paired_bucket,
        paired_bucket_metric=args.paired_bucket_metric,
        out_paired_report=out_paired_report if args.paired_delta else None,
        seed=args.seed,
        embed_model_name=args.embed_model,
    )


if __name__ == "__main__":
    main()
