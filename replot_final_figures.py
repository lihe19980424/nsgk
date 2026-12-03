"""Re-plot main-text Figures 3--5 at their final printed size.

The original panels were drawn on very large canvases (20x5, 22x4.8, 18x12 in)
and then shrunk to a column/text width in LaTeX, which scaled every font down
by 5--7x.  Here each figure is drawn natively at the width it will occupy in
the camera-ready PDF so that font sizes are true points.

Data sources (unchanged):
  Figure 3  nsgk/outputs/nsgk_real_visualization_data_multidomain.npz
  Figure 4  nsgk/outputs/results_table2.json  (time_seconds_per_sample)
  Figure 5  nsgk/outputs/attack_eval_results.json  (Claude 3.7 Sonnet)

Run with the Bion env (numpy 2 / matplotlib 3.9 / seaborn 0.13):
  /home/lihe/anaconda3/envs/Bion/bin/python nsgk/replot_final_figures.py
"""
from pathlib import Path

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "paper" / "Figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756",
          "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D"]

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7.4,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 6.0,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "hatch.linewidth": 0.25,
})


def _save(fig, stem):
    for ext in (".pdf", ".png"):
        fig.savefig(OUT_DIR / f"{stem}{ext}", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"saved {OUT_DIR / stem}.pdf/.png")


# ----------------------------------------------------------------------------
# Figure 3: curvature / spectrum / entropy on DetectRL Multi-Domain
# ----------------------------------------------------------------------------
def figure3():
    d = np.load(ROOT / "outputs" / "nsgk_real_visualization_data_multidomain.npz")
    h_curv, h_spec, h_ent = d["h_curv"], d["h_spec"], d["h_ent"]
    m_curv, m_spec, m_ent = d["m_curv"], d["m_spec"], d["m_ent"]

    c_h, c_m = "#1f77b4", "#ff7f0e"
    fig, axes = plt.subplots(1, 3, figsize=(3.3, 1.2),
                             gridspec_kw={"wspace": 0.52})
    ax_a, ax_b, ax_c = axes

    # (a) normalized curvature
    sns.histplot(h_curv, bins=40, color=c_h, stat="density", element="step",
                 fill=True, alpha=0.30, linewidth=0.5, kde=True,
                 line_kws={"linewidth": 0.8}, ax=ax_a)
    sns.histplot(m_curv, bins=40, color=c_m, stat="density", element="step",
                 fill=True, alpha=0.45, linewidth=0.5, kde=True,
                 line_kws={"linewidth": 0.8}, ax=ax_a)
    lo, hi = np.percentile(np.concatenate([h_curv, m_curv]), [1, 99])
    ax_a.set_xlim(lo, hi)
    ax_a.set_ylim(0, ax_a.get_ylim()[1] * 1.28)
    ax_a.set_xlabel("Curvature")
    ax_a.set_ylabel("Density")
    ax_a.set_title("(a) Curvature", pad=3)
    ax_a.legend(handles=[Patch(facecolor=c_h, alpha=0.5, label="Human"),
                         Patch(facecolor=c_m, alpha=0.6, label="Machine")],
                loc="upper right", frameon=False, handlelength=1.1,
                handletextpad=0.35, borderaxespad=0.1, labelspacing=0.2)
    ax_a.grid(axis="y", linestyle="--", linewidth=0.35, alpha=0.4)

    # (b) curvature spectrum
    n_bins = h_spec.shape[1]
    freq = np.arange(n_bins)
    for spec, color, alpha in ((h_spec, c_h, 0.15), (m_spec, c_m, 0.25)):
        mu, sd = spec.mean(0), spec.std(0) * 0.15
        ax_b.plot(freq, mu, color=color, linewidth=1.0)
        ax_b.fill_between(freq, mu - sd, mu + sd, color=color, alpha=alpha,
                          linewidth=0)
    ax_b.set_xlim(0, 15)
    ax_b.set_ylim(bottom=0)
    ax_b.set_xticks([0, 5, 10, 15])
    ax_b.set_xlabel("Frequency")
    ax_b.set_ylabel("Energy")
    ax_b.set_title("(b) Spectrum", pad=3)
    ax_b.grid(axis="y", linestyle="--", linewidth=0.35, alpha=0.4)

    # (c) spectral entropy
    sns.boxplot(data=[h_ent, m_ent], palette=[c_h, c_m], width=0.42,
                showfliers=False, linewidth=0.6,
                medianprops=dict(color="white", linewidth=0.9),
                boxprops=dict(alpha=0.75, edgecolor="black"),
                whiskerprops=dict(linewidth=0.6),
                capprops=dict(linewidth=0.6),
                ax=ax_c)
    sns.stripplot(data=[h_ent, m_ent], palette=["#104060", "#804000"],
                  size=0.9, jitter=0.22, alpha=0.35, ax=ax_c)
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Human", "Machine"])
    ax_c.set_ylabel("Entropy")
    ax_c.set_ylim(bottom=max(0, min(h_ent.min(), m_ent.min()) - 0.2))
    ax_c.set_title("(c) Entropy", pad=3)
    ax_c.grid(axis="y", linestyle="--", linewidth=0.35, alpha=0.4)

    _save(fig, "fig3_features_large")


# ----------------------------------------------------------------------------
# Figure 4: runtime on DetectRL Multi-LLM and RealDet
# ----------------------------------------------------------------------------
def figure4():
    data = json.loads((ROOT / "outputs" / "results_table2.json").read_text())
    timing = data["time_seconds_per_sample"]
    short = {"likelihood": "Likelihood", "entropy": "Entropy",
             "logrank": "LogRank", "DetectGPT": "DetectGPT",
             "FastDetectGPT": "FastDetectGPT", "Binoculars": "Binoculars",
             "NSGK(ours)": "NSGK"}
    panels = ["DetectRL Multi-LLM", "RealDet"]

    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.3),
                             gridspec_kw={"wspace": 0.20}, sharey=True)
    fig.subplots_adjust(bottom=0.24)
    for ax, ds in zip(axes, panels):
        block = timing[ds]
        labels = [short.get(k, k) for k in block]
        vals = list(block.values())
        ax.barh(range(len(vals)), vals, color=COLORS[:len(vals)],
                edgecolor="black", linewidth=0.35, height=0.75)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(labels)
        ax.tick_params(labelsize=7.2)
        ax.set_title(ds.replace("DetectRL ", ""), pad=2, fontsize=8.0)
        ax.grid(axis="x", linestyle="--", linewidth=0.35, alpha=0.4)
        ax.set_axisbelow(True)
    axes[0].set_ylim(len(labels) - 0.5, -0.5)
    axes[1].tick_params(labelleft=False)
    fig.text(0.5, 0.0, "sec/sample", ha="center", va="bottom")

    _save(fig, "fig4_runtime_large")


# ----------------------------------------------------------------------------
# Figure 5: attack ROC curves for Claude 3.7 Sonnet
# ----------------------------------------------------------------------------
def figure5():
    data = json.loads((ROOT / "outputs" / "attack_eval_results.json").read_text())
    block = data["Claude 3.7 Sonnet"]
    attacks = ["Insertion", "Deletion", "Substitution", "Paraphrase"]
    methods = list(block["Insertion"].keys())
    display = {"likelihood": "Likelihood", "entropy": "Entropy",
               "logrank": "LogRank", "DetectGPT": "DetectGPT",
               "FastDetectGPT": "FastDetectGPT", "Binoculars": "Binoculars",
               "NSGK(ours)": "NSGK"}

    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.45),
                             gridspec_kw={"wspace": 0.30})
    fig.subplots_adjust(bottom=0.35)
    for j, (ax, attack) in enumerate(zip(axes, attacks)):
        for k, method in enumerate(methods):
            met = block[attack][method]
            ours = method.startswith("NSGK")
            color = "#222222" if ours else COLORS[k % len(COLORS)]
            ax.plot(met["fpr"], met["tpr"], color=color,
                    linewidth=1.7 if ours else 1.0,
                    zorder=10 if ours else 2,
                    label=display.get(method, method))
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.5, alpha=0.6)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("FPR")
        ax.set_title(f"({chr(97 + j)}) {attack}", pad=3)
        ax.grid(True, linestyle="--", linewidth=0.3, alpha=0.35)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("TPR")

    handles = [plt.Line2D([], [],
                          color="#222222" if methods[k].startswith("NSGK") else COLORS[k % len(COLORS)],
                          linewidth=1.7 if methods[k].startswith("NSGK") else 1.0,
                          label=display.get(methods[k], methods[k]))
               for k in range(len(methods))]
    fig.legend(handles=handles, ncol=7, loc="lower center",
               bbox_to_anchor=(0.5, 0.01), frameon=False,
               handlelength=1.4, handletextpad=0.35, columnspacing=1.1)

    _save(fig, "fig5_attack_large")


if __name__ == "__main__":
    figure3()
    figure4()
    figure5()
