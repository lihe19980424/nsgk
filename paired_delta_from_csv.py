#!/usr/bin/env python3
"""
Compute paired-delta (scheme B) statistics + plots from existing per-document feature CSVs.

This avoids re-running embedding/NSGK extraction. It assumes the CSVs were produced by
per_document_feature_analysis.py and that human and machine rows can be aligned by order
after sorting by `doc_id` within each label.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


FEATURE_COLS = [
    "kappa_lvn_mean",
    "kappa_lvn_std",
    "kappa_lvn_var",
    "spectral_entropy",
    "low_freq_energy_ratio",
]


def quantile_bins(values: np.ndarray, n_buckets: int) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    qs = np.linspace(0, 1, n_buckets + 1)
    edges = np.quantile(v, qs)
    edges[0] = -np.inf
    edges[-1] = np.inf
    return np.searchsorted(edges[1:-1], v, side="right").clip(0, n_buckets - 1)


def paired_delta_metrics(h: np.ndarray, m: np.ndarray, eps: float = 1e-12) -> Dict[str, float]:
    h = np.asarray(h, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    mask = np.isfinite(h) & np.isfinite(m)
    h = h[mask]
    m = m[mask]
    delta = m - h
    win = float(np.mean(delta > eps)) if delta.size else float("nan")
    tie = float(np.mean(np.abs(delta) <= eps)) if delta.size else float("nan")
    sign_acc = float(win + 0.5 * tie) if delta.size else float("nan")
    mean_delta = float(np.mean(delta)) if delta.size else float("nan")
    std_delta = float(np.std(delta, ddof=1)) if delta.size >= 2 else float("nan")
    return {
        "win_rate": win,
        "tie_rate": tie,
        "sign_acc": sign_acc,
        "mean_delta": mean_delta,
        "std_delta": std_delta,
    }


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def plot_paired_delta_histogram(
    deltas_by_feat: Dict[str, np.ndarray],
    out_path: Path,
    dataset_title: str,
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()
    y0 = np.zeros(1)
    deltas_items = list(deltas_by_feat.items())
    for idx, (feat, d) in enumerate(deltas_items):
        ax = axes_flat[idx]
        d = d[np.isfinite(d)]
        lo = float(np.nanmin(d))
        hi = float(np.nanmax(d))
        if hi - lo < 1e-12:
            lo, hi = lo - 1.0, hi + 1.0
        ax.hist(d, bins=40, range=(lo, hi), alpha=0.65, density=True, color="#3c6e9b")
        ax.axvline(0.0, color="black", linewidth=1.0, alpha=0.6)
        ax.set_title(feat)
        ax.set_xlabel("delta(feature) = machine - human")
        ax.set_ylabel("density")
        ax.grid(True, alpha=0.25)
    for k in range(len(deltas_items), len(axes_flat)):
        axes_flat[k].axis("off")
    fig.suptitle(f"{dataset_title}: paired-delta histograms", fontsize=14, y=1.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_paired_delta_box_by_bucket(
    deltas_by_feat: Dict[str, np.ndarray],
    bucket_ids: np.ndarray,
    out_path: Path,
    dataset_title: str,
    bucket_title: str,
    feat_names: Sequence[str] = ("spectral_entropy", "low_freq_energy_ratio"),
) -> None:
    import matplotlib.pyplot as plt

    n_buckets = int(np.max(bucket_ids)) + 1 if bucket_ids.size else 0
    fig, axes = plt.subplots(1, len(feat_names), figsize=(12, 3.4))
    if len(feat_names) == 1:
        axes = [axes]

    for j, feat in enumerate(feat_names):
        ax = axes[j]
        boxes: List[np.ndarray] = []
        for b in range(n_buckets):
            idx = np.where(bucket_ids == b)[0]
            d = deltas_by_feat[feat][idx]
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


def main() -> None:
    p = argparse.ArgumentParser(description="Paired-delta (machine-human) from per-document feature CSV.")
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--prefix", type=str, required=True, help="Used for output filenames.")
    p.add_argument("--out-dir", type=Path, default=None, help="Default: same as CSV parent.")
    p.add_argument("--dataset-title", type=str, default=None)
    p.add_argument("--n-buckets", type=int, default=3)
    p.add_argument("--bucket-metric", choices=["avg_chars", "avg_sents"], default="avg_chars")
    p.add_argument("--bucket-title", type=str, default=None)
    args = p.parse_args()

    csv_path = args.csv
    out_dir = args.out_dir if args.out_dir is not None else csv_path.parent
    dataset_title = args.dataset_title if args.dataset_title is not None else args.prefix
    bucket_title = args.bucket_title if args.bucket_title is not None else ("avg n_chars" if args.bucket_metric == "avg_chars" else "avg n_sents_orig")

    rows = read_csv_rows(csv_path)
    # Split by label and sort by doc_id
    human_rows = [r for r in rows if r["label"] == "human"]
    machine_rows = [r for r in rows if r["label"] == "machine"]
    human_rows.sort(key=lambda r: int(r["doc_id"]))
    machine_rows.sort(key=lambda r: int(r["doc_id"]))
    n_pairs = min(len(human_rows), len(machine_rows))
    human_rows = human_rows[:n_pairs]
    machine_rows = machine_rows[:n_pairs]

    # Build feature arrays aligned by order
    human_feat: Dict[str, np.ndarray] = {}
    machine_feat: Dict[str, np.ndarray] = {}
    deltas_by_feat: Dict[str, np.ndarray] = {}
    for feat in FEATURE_COLS:
        h_arr = np.array([float(r[feat]) for r in human_rows], dtype=np.float64)
        m_arr = np.array([float(r[feat]) for r in machine_rows], dtype=np.float64)
        human_feat[feat] = h_arr
        machine_feat[feat] = m_arr
        deltas_by_feat[feat] = m_arr - h_arr

    # Bucket metric from pair
    human_chars = np.array([float(r["n_chars"]) for r in human_rows], dtype=np.float64)
    machine_chars = np.array([float(r["n_chars"]) for r in machine_rows], dtype=np.float64)
    human_sents = np.array([float(r["n_sents_orig"]) for r in human_rows], dtype=np.float64)
    machine_sents = np.array([float(r["n_sents_orig"]) for r in machine_rows], dtype=np.float64)
    if args.bucket_metric == "avg_chars":
        pair_metric = 0.5 * (human_chars + machine_chars)
    else:
        pair_metric = 0.5 * (human_sents + machine_sents)
    bucket_ids = quantile_bins(pair_metric, args.n_buckets)

    # Write report
    report_path = out_dir / f"{args.prefix}_paired_delta_report.txt"
    lines: List[str] = [
        "Paired-delta (scheme B) feature report",
        "=" * len("Paired-delta (scheme B) feature report"),
        f"n_pairs={n_pairs}",
        "",
        "Overall (all pairs)",
        "---------------------",
    ]

    for feat in FEATURE_COLS:
        mt = paired_delta_metrics(human_feat[feat], machine_feat[feat])
        lines.append(
            f"  {feat}: win_rate={mt['win_rate']:.4f} tie_rate={mt['tie_rate']:.4f} "
            f"sign_acc={mt['sign_acc']:.4f} mean_delta={mt['mean_delta']:.4f} std_delta={mt['std_delta']:.4f}"
        )

    lines.append("")
    lines.append(f"Stratified by {bucket_title} (quantile buckets) ({args.n_buckets} buckets)")
    lines.append("--------------------------------------------------")
    for b in range(args.n_buckets):
        idx = np.where(bucket_ids == b)[0]
        lines.append(f"  bucket {b}: n_pairs={idx.size}")
        for feat in FEATURE_COLS:
            mt = paired_delta_metrics(human_feat[feat][idx], machine_feat[feat][idx])
            lines.append(
                f"    {feat}: win_rate={mt['win_rate']:.4f} sign_acc={mt['sign_acc']:.4f} mean_delta={mt['mean_delta']:.4f}"
            )
        lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    # Write delta csv (optional but useful)
    delta_csv_path = out_dir / f"{args.prefix}_paired_delta_features.csv"
    delta_fieldnames = ["pair_id", "human_doc_id", "machine_doc_id", "pair_metric"]
    for feat in FEATURE_COLS:
        delta_fieldnames.append(f"delta_{feat}")
    delta_rows: List[Dict[str, object]] = []
    for i in range(n_pairs):
        delta_rows.append(
            {
                "pair_id": i,
                "human_doc_id": human_rows[i]["doc_id"],
                "machine_doc_id": machine_rows[i]["doc_id"],
                "pair_metric": float(pair_metric[i]),
                **{f"delta_{feat}": float(deltas_by_feat[feat][i]) for feat in FEATURE_COLS},
            }
        )
    write_csv(delta_csv_path, delta_fieldnames, delta_rows)

    # Plots
    plot_hist_path = out_dir / f"{args.prefix}_paired_delta_hist_overview.png"
    plot_paired_delta_histogram(deltas_by_feat, plot_hist_path, dataset_title=dataset_title)
    plot_box_path = out_dir / f"{args.prefix}_paired_delta_box_by_avg_chars.png"
    if args.bucket_metric == "avg_sents":
        plot_box_path = out_dir / f"{args.prefix}_paired_delta_box_by_avg_sents.png"
    plot_paired_delta_box_by_bucket(
        deltas_by_feat=deltas_by_feat,
        bucket_ids=bucket_ids,
        out_path=plot_box_path,
        dataset_title=dataset_title,
        bucket_title=bucket_title,
    )

    print(f"Wrote: {report_path}")
    print(f"Wrote: {delta_csv_path}")
    print(f"Wrote: {plot_hist_path}")
    print(f"Wrote: {plot_box_path}")


if __name__ == "__main__":
    main()

