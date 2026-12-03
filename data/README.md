# Data

## Third-party corpora (`Data/`)

The scripts expect a `Data/` directory in the repository root. It is not
tracked. Link or copy the corpora you have obtained under their own licenses:

```
Data/
├── Collected data/      # author-collected corpus (Table 1)
├── DetectRL/            # DetectRL benchmark
├── M4/                  # M4 benchmark
├── RealDet/             # RealDet benchmark
└── Text_attack/         # perturbed text for the robustness analysis
```

Each adapter in `detector_interface.py` documents the exact file names it reads
(`load_human_json`, `load_machine_json`, and `load_benchmark_adapter`). The
datasets are not redistributed here; cite their original papers and follow
their terms.

## HAWT-Acad 509 (`data/hawt_acad_509/`)

| Path | Contents | Tracked |
|---|---|---|
| `release/` | public metadata + SHA-256 fingerprints | manifest, paper index, split |
| `restricted/` | raw human/AI text for local experiments | no |
| `internal` | symlink to the 800/5,000-paper internal corpora | no |

Download the public archive from
`data/hawt_acad_509/hawt_acad_509_public_metadata.zip` (or the **Releases**
page):

```
hawt_acad_509_public_metadata.zip
├── metadata.jsonl
├── paper_index.jsonl
├── splits/paper_split.jsonl
├── release_manifest.json
└── SHA256SUMS
```

Unzip it into `data/hawt_acad_509/release/`. See `hawt_acad_509/DATA_CARD.md`
for composition, licensing, and intended use, and
`scripts/verify_human_sections.py` for checking a local extraction.

To run the paper's HAWT-Acad analyses, the raw paired JSONL must be placed under
the original layout:

```
data/hawt_acad_509/restricted/releases/staging_ready_v21/final_dual_generator/
├── papers_schema_v2_1_dual_accepted.jsonl
└── detection/
    ├── by_generator/{llama3_8b_instruct,gpt5_codex_agent}.jsonl
    └── splits/paper_80_20_seed42/paper_split.jsonl
```

These files contain human text and are not redistributable; keep them local.
Set `NSGK_HAWT_ROOT` to use a different location.

## Internal corpora

`multiscale_nsgk_selfbuilt_experiment.py` reads the 800-paper batch and the
5,000-paper batch (built from 900 source papers). Those corpora are outside this
repository; set `NSGK_HAWT_INTERNAL` to their root if you have access.
