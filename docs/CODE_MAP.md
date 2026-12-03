# Code map

`detector_interface.py` is the single core module: sentence embeddings →
trajectory curvature → local variance normalization → power spectrum → spectral
entropy, plus the baselines (likelihood, entropy, LogRank, DetectGPT,
Fast-DetectGPT, Binoculars), data adapters, threshold selection, and metrics.
Every other script reads data, calls this interface, and writes `outputs/`.

## Scripts and paper artifacts

| Script | Purpose | Main output |
|---|---|---|
| `detector_interface.py` | NSGK + baselines + evaluation framework | — |
| `generated_run_table1.py` | Table 1: collected corpus × source models | `outputs/table1*` |
| `generated_run_table2.py` | Table 2: DetectRL / M4 / RealDet | `outputs/table2*` |
| `generated_run_table3.py` | Cross-domain / cross-model supplementary table | `outputs/table3*` |
| `generated_run_ablation.py` | Component ablation (LVN, relative entropy) | `outputs/ablation*` |
| `generated_run_attack_eval.py` | Insertion / deletion / substitution / paraphrase | `outputs/attack_eval*` |
| `generated_run_length_eval.py` | Input-length sensitivity | `outputs/length*` |
| `generated_run_visualization.py` | Curvature / spectrum / entropy visualizations | `outputs/figure3_*` |
| `generated_run_embedding.py` | Sentence-embedder sweep | `outputs/embedding*` |
| `generated_run_kernel.py` | Kernel sweep | `outputs/kernel*` |
| `generated_run_window.py` | Window-size sweep | `outputs/window*` |
| `revision_experiments.py` | HAWT-Acad 509 and cleaned-protocol analyses | `outputs/revision_20261130/results/` |
| `make_revision_tables.py` | LaTeX table fragments from revision results | `outputs/revision_20261130/tables/` |
| `multiscale_nsgk_experiment.py` | NSGK-MultiScale feature extraction and rank fusion | `outputs/multiscale_nsgk/` |
| `multiscale_nsgk_selfbuilt_experiment.py` | MultiScale on the internal 800/5,000-paper corpora | `outputs/multiscale_nsgk_selfbuilt/` |
| `per_document_feature_analysis.py` | Per-document feature export | CSV |
| `paired_delta_from_csv.py` | Paired-difference statistics from those CSVs | statistics + plots |
| `faidset_three_class_experiment.py` | FAIDSet Human / LLM / collaborative SEP-LR | console + `outputs/` |
| `replot_final_figures.py` | Figures 3–5 at native print size | `paper/Figures/` |

## Paths

| Variable | Default | Meaning |
|---|---|---|
| `NSGK_EMBED_MODEL` | local BERT-large checkpoint | sentence embedder |
| `NSGK_SCORING_LM` | local GPT-2 XL checkpoint | likelihood baseline |
| `NSGK_OBSERVER_LM` | local Qwen2.5-0.5B checkpoint | Fast-DetectGPT observer |
| `NSGK_HAWT_ROOT` | `data/hawt_acad_509/restricted` | 509-paper paired corpus |
| `NSGK_HAWT_INTERNAL` | `data/hawt_acad_509/internal` | 800/5,000-paper internal corpora |
| `Data/` | symlink to the public datasets | DetectRL / M4 / RealDet / Text_attack |

## Environment

Python 3.10+ with NumPy 1.26 (NumPy 2 can break old Matplotlib builds), PyTorch
and Transformers for the embedder and baseline LMs. The paper used an NVIDIA
A100; FlashAttention-based baselines do not run on V100.
