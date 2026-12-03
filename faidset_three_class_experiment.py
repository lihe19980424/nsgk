#!/usr/bin/env python3
"""
FAIDSet 三分类：Human / LLM-generated / Human–LLM collaborative

新思路（替代此前的「三重 RBF 原型 / NSGK-3C」）—— SEP-LR
----------------------------------------
- **前端不变**：仍用 `NSGKDetector._extract`：句嵌入 → 曲率 → LVN → 固定长度归一化功率谱 + `spectral_entropy`（与仓库里 NSGK 几何管线一致）。
- **后端全新**：不再使用参考集、核相似度或「哪类更近」的原型投票。将 **整条归一化谱** 与 **谱熵**、以及 **低频能量占比**（谱前 K 个 bin 之和）拼成一条固定维向量，称为 **Spectrum–Entropy Profile (SEP)**，再训练 **一项** 多项式逻辑回归做三分类（SEP-LR）。

这样「方法」是：**显式轨迹指纹（频域形状 + 熵 + 低频集中度）+ 线性可分器**，与 `LR(μ)` 等基线同属监督线性头，但输入专门来自曲率谱几何，而不是句向量均值。

输出（outputs/，前缀默认 faidset_threeclass，可用 --prefix 修改）：
  - {prefix}_results.csv
  - {prefix}_table.tex
  - {prefix}_spectral_entropy_hist.{png,pdf}
  - {prefix}_metrics_bar.{png,pdf}
  - {prefix}_confusion_sep_lr.{png,pdf}

示例：
  source ~/anaconda3/etc/profile.d/conda.sh && conda activate python3.11
  cd /path/to/nsgk && python faidset_three_class_experiment.py --run --device cuda
  # 与 likelihood / entropy / logrank / DetectGPT / FastDetectGPT / Binoculars 对比（标量+LR）：
  python faidset_three_class_experiment.py --run --device cuda --with-lm-baselines
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from detector_interface import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_OBSERVER_LM,
    DEFAULT_SCORING_LM,
    DetectGPTDetector,
    NSGKDetector,
    OUTPUT_DIR,
    build_detector,
    clean_text,
    get_cached_lm_scorer,
    simple_sentence_split,
)

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.preprocessing import StandardScaler
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "需要 sklearn：请使用与 detector_interface 相同的环境（如 conda python3.11）。\n"
        f"原始错误: {e}"
    ) from e

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_BASE = Path(__file__).resolve().parent
FAID_DIR = _BASE / "Data" / "FAIDSet"

CLASS_NAMES = ("Human", "LLM", "Human–LLM")


def normalize_label(raw: str) -> Optional[int]:
    s = (raw or "").strip().lower().replace("–", "-").replace("—", "-")
    if s in ("human-written", "human written"):
        return 0
    if s in ("llm-generated", "llm generated", "ai-generated", "ai generated", "machine-generated"):
        return 1
    if s in (
        "human-llm collaborative",
        "human–llm collaborative",
        "human-llm collaboration",
        "collaborative",
    ):
        return 2
    return None


def repetition_rate(text: str) -> float:
    toks = clean_text(text).split()
    if len(toks) < 2:
        return 0.0
    grams = [tuple(toks[i : i + 2]) for i in range(len(toks) - 1)]
    if not grams:
        return 0.0
    return float(1.0 - len(set(grams)) / len(grams))


def load_jsonl_stratified(
    path: Path,
    max_per_class: int,
    seed: int,
) -> Tuple[List[str], List[int]]:
    rng = random.Random(seed)
    buckets: Dict[int, List[str]] = {0: [], 1: [], 2: []}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get("text") or ""
            lab = normalize_label(str(obj.get("label", "")))
            if lab is None:
                continue
            buckets[lab].append(clean_text(text) or "[EMPTY]")

    out_x: List[str] = []
    out_y: List[int] = []
    for c in (0, 1, 2):
        xs = buckets[c]
        rng.shuffle(xs)
        if max_per_class > 0:
            xs = xs[:max_per_class]
        out_x.extend(xs)
        out_y.extend([c] * len(xs))
    idx = list(range(len(out_x)))
    rng.shuffle(idx)
    return [out_x[i] for i in idx], [out_y[i] for i in idx]


def sep_profile_matrix(feats: list, low_freq_bins: int) -> np.ndarray:
    """
    Spectrum–Entropy Profile: [p(1..B), H, E_low]  per row.
    p 为 NSGK _extract 中已 L1 归一化的曲率功率谱；H 为 spectral_entropy；E_low 为前 K 个频率 bin 的能量和。
    """
    rows = []
    for f in feats:
        p = np.asarray(f.spectrum, dtype=np.float64).ravel()
        k = max(0, min(low_freq_bins, p.size))
        low_e = float(np.sum(p[:k])) if k > 0 else 0.0
        rows.append(np.concatenate([p, np.array([float(f.entropy), low_e], dtype=np.float64)]))
    return np.vstack(rows)


def mean_pool_embeddings_fixed(det: NSGKDetector, text: str) -> np.ndarray:
    raw = clean_text(text) or "[EMPTY]"
    sents = simple_sentence_split(raw)
    if len(sents) < det.min_sentences:
        sents = det._expand_short(sents)
    emb = det._load_embedder().encode(sents)
    return np.mean(emb, axis=0).astype(np.float64)


def extract_mu_batch(det: NSGKDetector, texts: List[str], desc: str) -> np.ndarray:
    out = []
    for t in tqdm(texts, desc=desc, leave=False):
        out.append(mean_pool_embeddings_fixed(det, t))
    return np.vstack(out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FAIDSet 三分类：SEP-LR（新）+ 基线")
    p.add_argument("--run", action="store_true", help="执行实验并写结果")
    p.add_argument("--data-dir", type=str, default=str(FAID_DIR))
    p.add_argument("--train-file", type=str, default="train.jsonl")
    p.add_argument("--test-file", type=str, default="test.jsonl")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--embed-model", type=str, default=DEFAULT_EMBED_MODEL)
    p.add_argument("--max-train-per-class", type=int, default=600, help="每类最多取多少条参与训练")
    p.add_argument("--max-test-per-class", type=int, default=400, help="每类最多取多少条测试")
    p.add_argument(
        "--low-freq-bins",
        type=int,
        default=16,
        help="在归一化曲率谱上，前多少个 bin 的能量和作为低频集中度标量",
    )
    p.add_argument("--prefix", type=str, default="faidset_threeclass")
    p.add_argument(
        "--skip-lr-mu",
        action="store_true",
        help="跳过「句向量均值 μ + LR」强基线（省一次全量句向量编码）",
    )
    p.add_argument(
        "--with-lm-baselines",
        action="store_true",
        help="额外跑 likelihood / entropy / logrank / DetectGPT / FastDetectGPT / Binoculars："
        "各方法标量分数 + StandardScaler + 多项式 LR（三分类，与「谱熵-only LR」同一设定）",
    )
    p.add_argument(
        "--scoring-model",
        type=str,
        default=DEFAULT_SCORING_LM,
        help="LM 基线打分模型（与 generated_run_table1 一致，需本地权重）",
    )
    p.add_argument(
        "--observer-model",
        type=str,
        default=DEFAULT_OBSERVER_LM,
        help="Binoculars 的 observer LM；FastDetectGPT 仍只用 --scoring-model",
    )
    p.add_argument(
        "--detectgpt-perturbations",
        type=int,
        default=6,
        help="DetectGPT 每条的扰动次数（越大越慢；论文常用 10–20）",
    )
    return p.parse_args()


def lm_score_column(
    detector,
    texts: List[str],
    desc: str,
) -> np.ndarray:
    """每条文本一个标量分数，形状 (n, 1)，供三分类 LR 使用。"""
    vals = [float(detector.score_text(t)) for t in tqdm(texts, desc=desc, leave=False)]
    return np.asarray(vals, dtype=np.float64).reshape(-1, 1)


def lm_baseline_rows(
    texts_tr: List[str],
    texts_te: List[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
    args: argparse.Namespace,
    fit_eval_lr,
) -> List[Dict[str, float]]:
    """
    与 Table1 同名的检测器：标量 score + 多项式 LR（三分类）。
    不调用 fit/calibrate（那是二分类 human/machine 阈值）；此处仅用原始分数作监督特征。
    """
    scoring = args.scoring_model
    observer = args.observer_model
    embed = args.embed_model
    dev = args.device
    rows: List[Dict[str, float]] = []

    specs: List[Tuple[str, object]] = [
        ("likelihood", build_detector("likelihood", scoring, observer, embed, dev)),
        ("entropy", build_detector("entropy", scoring, observer, embed, dev)),
        ("logrank", build_detector("logrank", scoring, observer, embed, dev)),
        (
            "DetectGPT",
            DetectGPTDetector(
                get_cached_lm_scorer(scoring, dev),
                n_perturbations=max(1, int(args.detectgpt_perturbations)),
            ),
        ),
        ("FastDetectGPT", build_detector("FastDetectGPT", scoring, observer, embed, dev)),
        ("Binoculars", build_detector("Binoculars", scoring, observer, embed, dev)),
    ]

    for short_name, det in specs:
        Xtr = lm_score_column(det, texts_tr, f"LM {short_name} train")
        Xte = lm_score_column(det, texts_te, f"LM {short_name} test")
        label = f"LR (scalar: {short_name})"
        rows.append(fit_eval_lr(label, Xtr, Xte))
    return rows


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    f1_each = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_human": float(f1_each[0]),
        "f1_llm": float(f1_each[1]),
        "f1_collab": float(f1_each[2]),
    }


def plot_entropy_histogram(
    ent_by_class: Dict[int, np.ndarray],
    out_png: Path,
    out_pdf: Path,
) -> None:
    plt.figure(figsize=(9, 5.5))
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    for c, name in enumerate(CLASS_NAMES):
        v = ent_by_class.get(c)
        if v is None or v.size == 0:
            continue
        plt.hist(
            v,
            bins=40,
            density=True,
            alpha=0.45,
            label=name,
            color=colors[c],
            edgecolor="white",
            linewidth=0.3,
        )
    plt.xlabel("Spectral entropy (curvature spectrum, NSGK pipeline)")
    plt.ylabel("Density")
    plt.title("FAIDSet (test subset): spectral entropy by authorship class")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.savefig(out_pdf)
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_png: Path,
    out_pdf: Path,
    title: str,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    row_sum = cm.sum(axis=1, keepdims=True) + 1e-12
    cm_n = cm.astype(np.float64) / row_sum
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm_n, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n({cm_n[i, j]:.2f})", ha="center", va="center", color="black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.savefig(out_pdf)
    plt.close()


def plot_metrics_bar(df: pd.DataFrame, out_png: Path, out_pdf: Path) -> None:
    methods = df["method"].tolist()
    x = np.arange(len(methods))
    w = 0.35
    plt.figure(figsize=(max(10, len(methods) * 1.2), 5))
    plt.bar(x - w / 2, df["accuracy"] * 100.0, width=w, label="Accuracy (%)", color="#4C78A8")
    plt.bar(x + w / 2, df["macro_f1"] * 100.0, width=w, label="Macro-F1 (%)", color="#F58518")
    plt.xticks(x, methods, rotation=25, ha="right")
    plt.ylim(0, 105)
    plt.ylabel("Score (%)")
    plt.title("FAIDSet three-class: method comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.savefig(out_pdf)
    plt.close()


def latex_table(df: pd.DataFrame) -> str:
    d = df.copy()
    for col in ["accuracy", "macro_f1"]:
        d[col] = (100.0 * d[col]).map(lambda v: f"{v:.2f}")
    lines = [
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "Method & Accuracy (\\%) & Macro-F1 (\\%) \\\\",
        "\\midrule",
    ]
    for _, r in d.iterrows():
        lines.append(f"{r['method']} & {r['accuracy']} & {r['macro_f1']} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if not args.run:
        print("使用 --run 执行 FAIDSet 三分类实验。")
        return

    data_dir = Path(args.data_dir)
    train_path = data_dir / args.train_file
    test_path = data_dir / args.test_file
    if not train_path.is_file() or not test_path.is_file():
        raise FileNotFoundError(f"未找到 {train_path} 或 {test_path}")

    random.seed(args.seed)
    np.random.seed(args.seed)

    print("加载数据 …")
    texts_tr, y_tr_list = load_jsonl_stratified(train_path, args.max_train_per_class, args.seed)
    texts_te, y_te_list = load_jsonl_stratified(test_path, args.max_test_per_class, args.seed + 1)
    y_train = np.asarray(y_tr_list, dtype=np.int64)
    y_test = np.asarray(y_te_list, dtype=np.int64)
    print(f"Train: n={len(texts_tr)}  per-class={np.bincount(y_train, minlength=3).tolist()}")
    print(f"Test:  n={len(texts_te)}  per-class={np.bincount(y_test, minlength=3).tolist()}")

    det = NSGKDetector(embed_model_name=args.embed_model, device=args.device)

    print("提取曲率谱特征（NSGKDetector._extract）…")
    feats_train = [det._extract(t) for t in tqdm(texts_tr, desc="train _extract")]
    feats_test = [det._extract(t) for t in tqdm(texts_te, desc="test _extract")]

    ent_tr = np.array([f.entropy for f in feats_train], dtype=np.float64)
    ent_te = np.array([f.entropy for f in feats_test], dtype=np.float64).reshape(-1, 1)

    # --- SEP-LR（新方法）：谱向量 + 熵 + 低频能量，一项多项式 LR ---
    Xtr_sep = sep_profile_matrix(feats_train, args.low_freq_bins)
    Xte_sep = sep_profile_matrix(feats_test, args.low_freq_bins)
    scaler_sep = StandardScaler()
    Xtr_s = scaler_sep.fit_transform(Xtr_sep)
    Xte_s = scaler_sep.transform(Xte_sep)
    clf_sep = LogisticRegression(max_iter=600, solver="lbfgs", random_state=args.seed)
    clf_sep.fit(Xtr_s, y_train)
    y_pred_sep = clf_sep.predict(Xte_s)
    row_sep = {
        "method": "SEP-LR (Spectrum–Entropy Profile, ours)",
        **metrics_dict(y_test, y_pred_sep),
    }

    def scalar_feats(texts: List[str]) -> np.ndarray:
        rows = []
        for t in texts:
            raw = clean_text(t) or ""
            rows.append(
                [
                    math.log1p(max(len(raw), 0)),
                    float(len(re.split(r"[.!?。！？]+", raw))),
                    repetition_rate(raw),
                ]
            )
        return np.asarray(rows, dtype=np.float64)

    Xtr_basic = scalar_feats(texts_tr)
    Xte_basic = scalar_feats(texts_te)
    ent_tr_col = ent_tr.reshape(-1, 1)

    rows: List[Dict[str, float]] = [row_sep]

    def fit_eval_lr(name: str, Xtr: np.ndarray, Xte: np.ndarray) -> Dict[str, float]:
        scaler = StandardScaler()
        Xtrs = scaler.fit_transform(Xtr)
        Xtes = scaler.transform(Xte)
        clf = LogisticRegression(max_iter=400, solver="lbfgs", random_state=args.seed)
        clf.fit(Xtrs, y_train)
        pred = clf.predict(Xtes)
        return {"method": name, **metrics_dict(y_test, pred)}

    rows.append(fit_eval_lr("LR (length log, n_sents, repetition)", Xtr_basic, Xte_basic))
    rows.append(fit_eval_lr("LR (spectral_entropy only)", ent_tr_col, ent_te))
    Xtr_mix = np.hstack([Xtr_basic, ent_tr_col])
    Xte_mix = np.hstack([Xte_basic, ent_te])
    rows.append(fit_eval_lr("LR (basic + spectral_entropy)", Xtr_mix, Xte_mix))

    if args.with_lm_baselines:
        print("LM 检测器标量 + LR（likelihood / entropy / logrank / DetectGPT / FastDetectGPT / Binoculars）…")
        rows.extend(lm_baseline_rows(texts_tr, texts_te, y_train, y_test, args, fit_eval_lr))

    if not args.skip_lr_mu:
        print("提取句向量均值 μ（强基线）…")
        Mu_tr = extract_mu_batch(det, texts_tr, "train μ")
        Mu_te = extract_mu_batch(det, texts_te, "test μ")
        rows.append(fit_eval_lr("LR (mean sentence embedding μ)", Mu_tr, Mu_te))

    # 与「仅用谱、不用熵与低频标量」的对照：纯谱向量 LR（非论文主方法，作消融对照）
    Xtr_spec_only = np.vstack([np.asarray(f.spectrum, dtype=np.float64).ravel() for f in feats_train])
    Xte_spec_only = np.vstack([np.asarray(f.spectrum, dtype=np.float64).ravel() for f in feats_test])
    rows.append(fit_eval_lr("LR (curvature spectrum only, ablation)", Xtr_spec_only, Xte_spec_only))

    df = pd.DataFrame(rows)

    out_dir = OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix
    csv_path = out_dir / f"{prefix}_results.csv"
    tex_path = out_dir / f"{prefix}_table.tex"
    png_hist = out_dir / f"{prefix}_spectral_entropy_hist.png"
    pdf_hist = out_dir / f"{prefix}_spectral_entropy_hist.pdf"
    png_bar = out_dir / f"{prefix}_metrics_bar.png"
    pdf_bar = out_dir / f"{prefix}_metrics_bar.pdf"
    png_cm = out_dir / f"{prefix}_confusion_sep_lr.png"
    pdf_cm = out_dir / f"{prefix}_confusion_sep_lr.pdf"

    df.to_csv(csv_path, index=False)
    tex_path.write_text(latex_table(df), encoding="utf-8")

    ent_by_class: Dict[int, List[float]] = {0: [], 1: [], 2: []}
    for f, y in zip(feats_test, y_test):
        ent_by_class[int(y)].append(float(f.entropy))
    ent_arr = {c: np.asarray(v, dtype=np.float64) for c, v in ent_by_class.items()}
    plot_entropy_histogram(ent_arr, png_hist, pdf_hist)
    plot_metrics_bar(df, png_bar, pdf_bar)
    plot_confusion_matrix(
        y_test,
        y_pred_sep,
        png_cm,
        pdf_cm,
        title="SEP-LR confusion (row-normalized)",
    )

    print(f"Saved CSV: {csv_path}")
    print(f"Saved TEX: {tex_path}")
    print(f"Saved figures: {png_hist}, {pdf_hist}, {png_bar}, {pdf_bar}, {png_cm}, {pdf_cm}")
    print("\nAccuracy / macro-F1:")
    print(df[["method", "accuracy", "macro_f1"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
