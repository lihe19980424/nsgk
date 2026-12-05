# NSGK: Semantic Trajectory Spectra for AI-Generated Text Detection

Official code and paper source for **“Semantic Trajectory Spectra for AI-Generated
Text Detection”** (AAAI 2027).

NSGK compares the normalized spectra of sentence-embedding trajectories against a
labeled development split. It is **reference-calibrated**, not fully
reference-free: directions, weights, and thresholds come from the calibration
split, and no neural parameters are optimized. `NSGK-MultiScale` combines ten
trajectory statistics. Its directions, weights, and percentile anchors come
from the calibration split.

## Repository layout

```
.
├── detector_interface.py          # core: features, baselines, evaluation
├── generated_run_*.py             # Table 1/2, ablation, attack, length, figures
├── revision_experiments.py        # HAWT-Acad 509 + cleaned-protocol analyses
├── make_revision_tables.py        # LaTeX fragments from revision results
├── multiscale_nsgk_experiment.py  # NSGK-MultiScale
├── replot_final_figures.py        # Figures 3--5 at native print size
├── paper/                         # camera-ready source, figures, supplement
├── data/                          # dataset documentation + release scripts
├── outputs/                       # small result files used by the paper
└── scripts/                       # release preparation / verification
```

## Environment

Python 3.10+ with PyTorch. A CUDA GPU is recommended; the paper used an A100.

```bash
conda create -n nsgk python=3.11 -y
conda activate nsgk
pip install -r requirements.txt
```

Download the sentence embedder and the baseline LMs locally, then point the code
at them (the defaults are the author's local paths):

```bash
export NSGK_EMBED_MODEL=/path/to/bert-large-uncased
export NSGK_SCORING_LM=/path/to/gpt2-xl
export NSGK_OBSERVER_LM=/path/to/Qwen2.5-0.5B
```

## Public datasets

`Data/` is intentionally not tracked. Create a symlink or copy containing the
third-party corpora used in the paper:

```
Data/
├── Collected data/
├── DetectRL/
├── M4/
├── RealDet/
└── Text_attack/
```

See `data/README.md` for the expected files and sources. These datasets keep
their original licenses.

## HAWT-Acad 509

The paper's academic benchmark contains 509 open-access papers, three sections
per paper, and two generators (Llama-3-8B-Instruct and gpt-5-codex agent):
3,054 paired samples, paper-disjoint 402/107 split.

The source text is **not redistributed**: the corpus metadata marks the human
sections as not redistributable, and the idea cards / reconstructions contain
verbatim spans. The public release therefore contains:

- `metadata.jsonl` — per-sample source metadata, split, labels, similarity
  diagnostics, and SHA-256 fingerprints plus length statistics for the human
  section, the AI reconstruction, and the idea card;
- `paper_index.jsonl` — one row per paper with venue, year, field, split, URL;
- `splits/paper_split.jsonl` — paper-level calibration/test assignment;
- `release_manifest.json` and `SHA256SUMS`.

Download [`data/hawt_acad_509/hawt_acad_509_public_metadata.zip`](data/hawt_acad_509/hawt_acad_509_public_metadata.zip)
(or the archive on the Releases page) and unzip it under
`data/hawt_acad_509/release/`. To check locally extracted human
sections against the release:

```bash
python scripts/verify_human_sections.py \
    --metadata data/hawt_acad_509/release/metadata.jsonl \
    --texts my_human_sections.jsonl
```

Texts are not recoverable from a hash; the fingerprints only let you confirm
that your own copy matches the benchmark.

The cleaned text removes the parser token `[EQUATION]`, which occurs in 75.3% of
human sections and 0.1% of machine sections. Numbers in the paper's revision
tables use this cleaned protocol.

The 800-paper batch and the 5,000-paper batch built from 900 source papers are
**not** part of this repository or release. `multiscale_nsgk_selfbuilt_experiment.py`
documents that internal evaluation; it requires those corpora and cannot be
reproduced from the public release.

## Reproducing the paper

```bash
python generated_run_table1.py --run        # Table 1
python generated_run_table2.py --run        # Table 2
python generated_run_ablation.py --run      # component ablation
python generated_run_attack_eval.py --run   # perturbation robustness
python generated_run_length_eval.py --run   # length sensitivity
python replot_final_figures.py        # Figures 3--5
```

Table 4 combines the original component results with the controls and fusion
variants run under the original 50/50 split:

```bash
python scripts/run_controlled_ablation_extra.py
python scripts/make_ablation_table.py
```

`generated_run_visualization.py` produces the trajectory diagnostics, and
`generated_run_embedding.py`, `generated_run_kernel.py`, and
`generated_run_window.py` run the sensitivity sweeps. The additional analyses
are available from `generated_run_table3.py`, `faidset_three_class_experiment.py`,
`per_document_feature_analysis.py`, and `paired_delta_from_csv.py`.

HAWT-Acad analyses are staged and cached:

```bash
python revision_experiments.py --stage extract --corpus hawt_llama --device cuda:0
python revision_experiments.py --stage analyze --corpus hawt_llama
python make_revision_tables.py
```

Set `NSGK_HAWT_ROOT` if the 509 corpus lives outside
`data/hawt_acad_509/restricted`.

## Paper and supplement

`paper/` holds the camera-ready AAAI 2027 source and the supplementary material.
The supplement is not part of the AAAI submission; it is posted here for
reference only.

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error AnonymousSubmission2027.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error SupplementaryMaterial.tex
```

## Citation

```bibtex
@inproceedings{li2027nsgk,
  title     = {Semantic Trajectory Spectra for AI-Generated Text Detection},
  author    = {Li, He and Chen, Xiaojun and He, Jingcheng and Zhao, Zhendong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Code is released under the MIT License (see `LICENSE`). Benchmark metadata and
fingerprints are released under CC BY 4.0 (see `data/hawt_acad_509/DATA_CARD.md`).
Human section text, idea cards, and reconstructions are not included; the
original paper licenses apply.

## Responsible use

HAWT-Acad and NSGK are for detector development and auditing, not automated
adjudication. A score should not be the sole evidence for rejection, discipline,
or a misconduct finding. Combine detector output with provenance, disclosed
writing context, calibrated uncertainty, human review, and an opportunity for
authors to respond.
