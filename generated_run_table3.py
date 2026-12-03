from __future__ import annotations
import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from detector_interface import (
    DEFAULT_EMBED_MODEL,
    NSGKDetector,
    OUTPUT_DIR,
    clean_text,
    ensure_dir,
    set_seed,
    simple_sentence_split,
    spectral_entropy,
)


# ---- User-requested datasets ----
BASE = Path(__file__).resolve().parent
ICLR_REVIEWS_PARQUET = BASE / "Data" / "ML_Conferences-Peer-Reviews" / "reviews" / "iclr_2021-00000-of-00001.parquet"
ARXIV_HUMAN_JSON = BASE / "Data" / "Collected data" / "arxiv_human.json"
ARXIV_GPT4_JSON = BASE / "Data" / "Collected data" / "GPT4_machine_arxiv.json"


TABLE3_DATASETS = {
    "ICLR Reviews (human vs AI)": {"kind": "iclr_reviews"},
    "ArXiv (human vs GPT4)": {"kind": "arxiv_collected"},
}


def _roc_auc_mann_whitney(y_true: np.ndarray, scores: np.ndarray) -> float:
    """AUROC via rank-sum (no sklearn). Higher score => more likely y=1."""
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
    """Return max(AUC, 1-AUC) so score sign need not match class direction."""
    base = _roc_auc_mann_whitney(y_true, scores)
    if not np.isfinite(base):
        return float("nan")
    return float(max(base, 1.0 - base))


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Standardized mean difference: (mean(a)-mean(b))/pooled_std."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return float("nan")
    v0, v1 = np.var(a, ddof=1), np.var(b, ddof=1)
    n0, n1 = a.size, b.size
    pooled = math.sqrt(((n0 - 1) * v0 + (n1 - 1) * v1) / max(n0 + n1 - 2, 1))
    if pooled < 1e-12:
        return float("nan")
    return float((np.mean(a) - np.mean(b)) / pooled)


def best_f1_threshold(scores: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    """
    Pick threshold that maximizes F1 with score direction fixed:
      pred = score > thr
    (We report AUROC sym, but F1 depends on direction; threshold is still a helpful summary.)
    """
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int32)
    mask = np.isfinite(scores)
    scores = scores[mask]
    y_true = y_true[mask]
    if scores.size == 0:
        return float("nan"), float("nan")
    uniq = np.unique(scores)
    if uniq.size == 1:
        uniq = np.array([uniq[0] - 1e-6, uniq[0], uniq[0] + 1e-6], dtype=np.float64)
    best_f1 = -1.0
    best_thr = float(uniq[0])
    for thr in uniq:
        pred = (scores > thr).astype(np.int32)
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        fn = int(np.sum((pred == 0) & (y_true == 1)))
        denom = (2 * tp + fp + fn)
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = float(f1)
            best_thr = float(thr)
    return best_thr, best_f1


def _distinct_ngram_ratio(tokens: List[str], n: int = 2) -> float:
    if n <= 0:
        return 1.0
    if len(tokens) < n:
        return 1.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not grams:
        return 1.0
    return len(set(grams)) / max(len(grams), 1)


def repetition_rate(text: str) -> float:
    """
    Simple repetition proxy (higher => more repetitive):
      rep = 1 - distinct-2 (bigram) ratio on whitespace tokens.
    """
    toks = clean_text(text).split()
    d2 = _distinct_ngram_ratio(toks, n=2)
    return float(1.0 - d2)


@dataclass
class DocFeatures:
    n_chars: int
    n_sents: int
    rep_rate: float
    # embedding-derived
    mu: np.ndarray  # (d,)
    tr_sigma: float
    mu_norm: float
    mean_e_norm: float
    mean_adj_cos: float
    # ours
    spectral_entropy: float


def compute_doc_features(det: NSGKDetector, text: str) -> DocFeatures:
    raw = clean_text(text) or "[EMPTY]"
    sents = simple_sentence_split(raw)
    if len(sents) < det.min_sentences:
        sents = det._expand_short(sents)
    n_sents = len(sents)
    emb = det._load_embedder().encode(sents)  # (T,d)
    if emb.ndim != 2 or emb.shape[0] == 0:
        emb = np.zeros((1, 1), dtype=np.float64)
    mu = np.mean(emb, axis=0)
    centered = emb - mu
    tr_sigma = float(np.mean(np.sum(centered * centered, axis=1)))  # trace cov up to scale
    mu_norm = float(np.linalg.norm(mu))
    mean_e_norm = float(np.mean(np.linalg.norm(emb, axis=1)))
    # adjacent cosine similarity
    if emb.shape[0] < 2:
        mean_adj_cos = float("nan")
    else:
        a = emb[:-1]
        b = emb[1:]
        an = np.linalg.norm(a, axis=1)
        bn = np.linalg.norm(b, axis=1)
        denom = np.clip(an * bn, 1e-12, None)
        mean_adj_cos = float(np.mean(np.sum(a * b, axis=1) / denom))

    # ours: spectral entropy of LVN curvature spectrum
    kappa_raw = det._curvature(emb)
    kappa_lvn = det._lvn(kappa_raw)
    kappa_tilde = kappa_lvn - float(np.mean(kappa_lvn))
    spec = np.abs(np.fft.rfft(kappa_tilde))
    if spec.size > 1:
        spec = spec[1:]
    spec = det._resize(spec)
    spec_norm = spec / (float(np.sum(spec)) + 1e-12)
    ent = float(spectral_entropy(spec_norm))

    return DocFeatures(
        n_chars=len(raw),
        n_sents=n_sents,
        rep_rate=repetition_rate(raw),
        mu=mu.astype(np.float64),
        tr_sigma=tr_sigma,
        mu_norm=mu_norm,
        mean_e_norm=mean_e_norm,
        mean_adj_cos=mean_adj_cos,
        spectral_entropy=ent,
    )


def train_logreg_sgd(X: np.ndarray, y: np.ndarray, lr: float = 0.1, l2: float = 1e-3, steps: int = 400) -> Tuple[np.ndarray, float]:
    """
    Minimal logistic regression via SGD (numpy-only).
    Returns (w, b) for score = X@w + b.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    # standardize
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    Xs = (X - mean) / std
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    rng = np.random.default_rng(42)
    for _ in range(steps):
        i = int(rng.integers(0, n))
        xi = Xs[i]
        yi = y[i]
        z = float(xi @ w + b)
        p = 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))
        grad = (p - yi)
        w = w - lr * (grad * xi + l2 * w)
        b = b - lr * grad
    # pack standardization into w,b so caller can use raw X
    w_raw = w / std
    b_raw = b - float(mean @ w_raw)
    return w_raw, float(b_raw)


def score_logreg(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return np.asarray(X, dtype=np.float64) @ np.asarray(w, dtype=np.float64) + float(b)


def load_arxiv_collected(seed: int, max_per_class: Optional[int]) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Return train/test splits (human_train, human_test, machine_train, machine_test) with balanced sampling."""
    with ARXIV_HUMAN_JSON.open("r", encoding="utf-8") as f:
        h = json.load(f).get("human_text", [])
    with ARXIV_GPT4_JSON.open("r", encoding="utf-8") as f:
        m = json.load(f).get("machine_text", [])
    h = [clean_text(t) for t in h if clean_text(t)]
    m = [clean_text(t) for t in m if clean_text(t)]
    n = min(len(h), len(m))
    h = h[:n]
    m = m[:n]
    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    if max_per_class is not None and max_per_class > 0:
        idx = idx[: max_per_class]
    # 80/20 split
    cut = int(0.8 * len(idx))
    tr_idx = idx[:cut]
    te_idx = idx[cut:]
    return [h[i] for i in tr_idx], [h[i] for i in te_idx], [m[i] for i in tr_idx], [m[i] for i in te_idx]


def load_iclr_reviews(seed: int, max_per_class: Optional[int]) -> Tuple[List[str], List[str], List[str], List[str]]:
    """
    Load ICLR reviews parquet and return balanced train/test splits for human vs fully-AI.
    Uses columns: split, class, clean_review.
    """
    pf = pq.ParquetFile(ICLR_REVIEWS_PARQUET)
    human_train, ai_train, human_test, ai_test = [], [], [], []
    for batch in pf.iter_batches(batch_size=5000, columns=["split", "class", "clean_review"]):
        d = batch.to_pydict()
        for s, c, t in zip(d["split"], d["class"], d["clean_review"]):
            if not isinstance(t, str) or not t.strip():
                continue
            if c not in ("human", "ai"):
                continue
            if s == "train":
                (human_train if c == "human" else ai_train).append(clean_text(t))
            elif s == "test":
                (human_test if c == "human" else ai_test).append(clean_text(t))
    rng = random.Random(seed)
    # balance each split separately
    ntr = min(len(human_train), len(ai_train))
    nte = min(len(human_test), len(ai_test))
    tr_h = rng.sample(human_train, ntr) if ntr < len(human_train) else human_train[:ntr]
    tr_m = rng.sample(ai_train, ntr) if ntr < len(ai_train) else ai_train[:ntr]
    te_h = rng.sample(human_test, nte) if nte < len(human_test) else human_test[:nte]
    te_m = rng.sample(ai_test, nte) if nte < len(ai_test) else ai_test[:nte]
    if max_per_class is not None and max_per_class > 0:
        tr_h = tr_h[:max_per_class]
        tr_m = tr_m[:max_per_class]
        te_h = te_h[:max_per_class]
        te_m = te_m[:max_per_class]
    return tr_h, te_h, tr_m, te_m


def parse_args():
    p = argparse.ArgumentParser(description="Run Table 3 (custom datasets + baselines + NSGK spectral_entropy).")
    p.add_argument("--run", action="store_true")
    p.add_argument("--embed-model", type=str, default=DEFAULT_EMBED_MODEL)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-per-class", type=int, default=-1, help="Cap per class per split (<=0 means no cap).")
    return p.parse_args()


def method_list() -> List[str]:
    # 2.1 untrained simple stats
    # 2.2 trained (one classifier per feature)
    # ours: spectral_entropy
    return [
        "len_chars (untrained)",
        "n_sents (untrained)",
        "repetition_rate (untrained)",
        "clf_mu (trained)",
        "clf_trSigma (trained)",
        "clf_mu_norm (trained)",
        "clf_mean_e_norm (trained)",
        "clf_mean_adj_cos (trained)",
        "NSGK spectral_entropy (ours)",
    ]


def evaluate_scores(scores_h: np.ndarray, scores_m: np.ndarray) -> Dict[str, float]:
    scores = np.concatenate([scores_h, scores_m])
    y = np.array([0] * len(scores_h) + [1] * len(scores_m), dtype=np.int32)
    auc = roc_auc_binary_max_symmetric(y, scores)
    # F1 with fixed direction (score>thr => machine)
    thr, f1 = best_f1_threshold(scores, y)
    return {"AUROC": float(auc), "F1": float(f1), "thr": float(thr)}


def run_one_dataset(
    dataset_name: str,
    det: NSGKDetector,
    human_train: List[str],
    human_test: List[str],
    machine_train: List[str],
    machine_test: List[str],
    seed: int,
) -> Dict[str, Dict[str, float]]:
    rng = random.Random(seed)
    # Precompute doc features for train/test
    print(f"Computing features: {dataset_name} (train_h={len(human_train)} train_m={len(machine_train)} "
          f"test_h={len(human_test)} test_m={len(machine_test)})")
    tr_h = [compute_doc_features(det, t) for t in tqdm(human_train, desc=f"{dataset_name} train human")]
    tr_m = [compute_doc_features(det, t) for t in tqdm(machine_train, desc=f"{dataset_name} train machine")]
    te_h = [compute_doc_features(det, t) for t in tqdm(human_test, desc=f"{dataset_name} test human")]
    te_m = [compute_doc_features(det, t) for t in tqdm(machine_test, desc=f"{dataset_name} test machine")]

    out: Dict[str, Dict[str, float]] = {}

    # ---- Untrained baselines ----
    out["len_chars (untrained)"] = evaluate_scores(
        np.array([f.n_chars for f in te_h], dtype=np.float64),
        np.array([f.n_chars for f in te_m], dtype=np.float64),
    )
    out["n_sents (untrained)"] = evaluate_scores(
        np.array([f.n_sents for f in te_h], dtype=np.float64),
        np.array([f.n_sents for f in te_m], dtype=np.float64),
    )
    out["repetition_rate (untrained)"] = evaluate_scores(
        np.array([f.rep_rate for f in te_h], dtype=np.float64),
        np.array([f.rep_rate for f in te_m], dtype=np.float64),
    )

    # ---- Trained baselines: one classifier per feature ----
    # Prepare X/y for training
    y_tr = np.array([0] * len(tr_h) + [1] * len(tr_m), dtype=np.float64)
    # mu vector
    X_mu = np.vstack([f.mu for f in tr_h] + [f.mu for f in tr_m]).astype(np.float64)
    w, b = train_logreg_sgd(X_mu, y_tr, lr=0.05, l2=1e-3, steps=800)
    scores_h = score_logreg(np.vstack([f.mu for f in te_h]), w, b)
    scores_m = score_logreg(np.vstack([f.mu for f in te_m]), w, b)
    out["clf_mu (trained)"] = evaluate_scores(scores_h, scores_m)

    # scalar helpers
    def _fit_scalar(name: str, tr_vals_h: Sequence[float], tr_vals_m: Sequence[float], te_vals_h: Sequence[float], te_vals_m: Sequence[float]):
        X = np.array(list(tr_vals_h) + list(tr_vals_m), dtype=np.float64).reshape(-1, 1)
        y = y_tr
        ww, bb = train_logreg_sgd(X, y, lr=0.2, l2=1e-3, steps=600)
        sh = score_logreg(np.array(list(te_vals_h), dtype=np.float64).reshape(-1, 1), ww, bb)
        sm = score_logreg(np.array(list(te_vals_m), dtype=np.float64).reshape(-1, 1), ww, bb)
        out[name] = evaluate_scores(sh, sm)

    _fit_scalar(
        "clf_trSigma (trained)",
        [f.tr_sigma for f in tr_h],
        [f.tr_sigma for f in tr_m],
        [f.tr_sigma for f in te_h],
        [f.tr_sigma for f in te_m],
    )
    _fit_scalar(
        "clf_mu_norm (trained)",
        [f.mu_norm for f in tr_h],
        [f.mu_norm for f in tr_m],
        [f.mu_norm for f in te_h],
        [f.mu_norm for f in te_m],
    )
    _fit_scalar(
        "clf_mean_e_norm (trained)",
        [f.mean_e_norm for f in tr_h],
        [f.mean_e_norm for f in tr_m],
        [f.mean_e_norm for f in te_h],
        [f.mean_e_norm for f in te_m],
    )
    # mean_adj_cos may have NaN for very short docs; filter them for training and eval
    def _filter_pair(vals_h, vals_m):
        vh = np.asarray(vals_h, dtype=np.float64)
        vm = np.asarray(vals_m, dtype=np.float64)
        mh = np.isfinite(vh)
        mm = np.isfinite(vm)
        return vh[mh], vm[mm]

    tr_adj_h = [f.mean_adj_cos for f in tr_h]
    tr_adj_m = [f.mean_adj_cos for f in tr_m]
    te_adj_h = [f.mean_adj_cos for f in te_h]
    te_adj_m = [f.mean_adj_cos for f in te_m]
    # For simplicity, replace NaN with split mean
    def _impute(vals):
        v = np.asarray(vals, dtype=np.float64)
        m = np.isfinite(v)
        if not np.any(m):
            return np.zeros_like(v)
        mean = float(np.mean(v[m]))
        v[~m] = mean
        return v

    _fit_scalar(
        "clf_mean_adj_cos (trained)",
        _impute(tr_adj_h),
        _impute(tr_adj_m),
        _impute(te_adj_h),
        _impute(te_adj_m),
    )

    # ---- Ours: spectral_entropy (training-free) ----
    out["NSGK spectral_entropy (ours)"] = evaluate_scores(
        np.array([f.spectral_entropy for f in te_h], dtype=np.float64),
        np.array([f.spectral_entropy for f in te_m], dtype=np.float64),
    )

    return out


def table_to_latex(df: pd.DataFrame) -> str:
    """
    Simple LaTeX table (can paste into paper).
    Columns: Dataset, Method, AUROC, F1
    """
    # Format floats as percentages with 2 decimals for AUROC/F1
    df2 = df.copy()
    for col in ["AUROC", "F1"]:
        df2[col] = (100.0 * df2[col]).map(lambda x: f"{x:.2f}")
    lines = []
    lines.append("\\begin{tabular}{llrr}")
    lines.append("\\toprule")
    lines.append("Dataset & Method & AUROC(\\%) & F1(\\%) \\\\")
    lines.append("\\midrule")
    for _, r in df2.iterrows():
        lines.append(f"{r['dataset']} & {r['method']} & {r['AUROC']} & {r['F1']} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines)

def main():
    args = parse_args()
    if not args.run:
        print("Use --run to execute Table 3.")
        return
    ensure_dir(OUTPUT_DIR)
    set_seed(args.seed)

    max_per_class = args.max_per_class if args.max_per_class and args.max_per_class > 0 else None
    det = NSGKDetector(embed_model_name=args.embed_model, device=args.device)

    # load datasets
    payloads: Dict[str, Tuple[List[str], List[str], List[str], List[str]]] = {}
    for ds, cfg in TABLE3_DATASETS.items():
        if cfg["kind"] == "iclr_reviews":
            payloads[ds] = load_iclr_reviews(args.seed, max_per_class)
        elif cfg["kind"] == "arxiv_collected":
            payloads[ds] = load_arxiv_collected(args.seed, max_per_class)
        else:
            raise ValueError(f"Unknown dataset kind: {cfg['kind']}")

    rows: List[Dict[str, object]] = []
    for ds_name, (h_tr, h_te, m_tr, m_te) in payloads.items():
        block = run_one_dataset(ds_name, det, h_tr, h_te, m_tr, m_te, args.seed)
        for method in method_list():
            met = block.get(method, {})
            rows.append(
                {
                    "dataset": ds_name,
                    "method": method,
                    "AUROC": float(met.get("AUROC", float("nan"))),
                    "F1": float(met.get("F1", float("nan"))),
                    "thr": float(met.get("thr", float("nan"))),
                }
            )

    df = pd.DataFrame(rows)
    out_csv = OUTPUT_DIR / "results_table3_custom.csv"
    out_tex = OUTPUT_DIR / "table3_custom.tex"
    df.to_csv(out_csv, index=False)
    out_tex.write_text(table_to_latex(df), encoding="utf-8")
    print(f"Saved CSV: {out_csv}")
    print(f"Saved TEX: {out_tex}")

if __name__ == '__main__':
    main()
