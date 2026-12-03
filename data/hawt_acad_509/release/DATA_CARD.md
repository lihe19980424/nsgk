# HAWT-Acad 509 — Data Card

## Summary

HAWT-Acad 509 is a paper-disjoint benchmark for AI-generated academic text. Each
of 509 open-access papers contributes its introduction, method, and experiments
sections. Every section is paired with two reconstructions generated from the
same idea card:

- `llama3_8b_instruct` — Meta Llama-3-8B-Instruct, temperature 0.35, top-p 0.9,
  seed 42, at most 1,536 new tokens;
- `gpt5_codex_agent` — gpt-5-codex with the
  `codex_app_template_assisted` backend on the same cards and targets.

Holding the research content fixed through the idea card isolates the writing
process. The corpus covers 13 fields and publication years 2015–2022.

## Composition

| Item | Value |
|---|---|
| Papers | 509 |
| Sections per paper | 3 (`introduction`, `method`, `experiments`) |
| Generators | 2 |
| Paired samples | 3,054 |
| Human sections | 3,054 |
| AI reconstructions | 3,054 |
| Test papers / sections | 107 / 642 |
| Calibration papers / sections | 402 / 2,412 |

Split: paper-disjoint, field-stratified, seed 42. The benchmark's own
calibration/test roles are preserved; the 402 calibration papers are further
divided into 268 reference and 134 threshold-calibration papers for the kernel
detector.

## Public release contents

The public archive contains **no source text**. Per sample it provides:

- `paper_id`, title, venue, year, field, section type and title, generator id;
- arXiv abstract/PDF URLs and the license fields recorded at collection time;
- paper-level split role, task labels, and similarity diagnostics;
- SHA-256 of the exact UTF-8 text and of an NFKC/whitespace-normalized copy,
  plus character, word, and sentence counts, for the human section, the AI
  reconstruction, and the idea card.

A cryptographic hash is a one-way fingerprint: it cannot reconstruct the text.
It lets a user who obtains the papers independently confirm that their
extraction matches the benchmark.

## Why the text is not included

The source metadata for every sample records:

```json
"release_info": {
  "contains_internal_human_text": true,
  "public_human_text_release_allowed": false,
  "recommended_public_release_mode": "metadata_plus_hash_only"
}
```

All 509 papers are arXiv items whose recorded license does not permit
redistributing the human section text. The idea cards are largely extractive,
and some reconstructions contain long verbatim spans, so they are not released
either. PDF URLs are included because the recorded license permits PDF
redistribution, but users must follow the license of each paper.

## Known issue: parser placeholder

The released human sections contain the literal token `[EQUATION]` where the PDF
parser dropped a display formula. It occurs in 75.3% of human sections and 0.1%
of machine sections; a presence test alone reaches about 0.88 AUROC on the
held-out sections. The revision analyses remove the token and any empty
parenthesis it leaves behind from both classes before feature extraction.
Numbers computed on the raw released text include this shortcut and are not
comparable to the cleaned-protocol numbers.

## Intended use

Detector development, benchmarking, and auditing of AI-text detectors on
academic writing. Any deployment requires local validation and monitoring of
false-positive disparities across fields, languages, and writing styles.

## Prohibited use

Do not use a detector score as the sole evidence for rejection, discipline, or a
finding of misconduct. Combine it with provenance, disclosed writing context,
calibrated uncertainty, human review, and an opportunity for authors to respond.

## Licensing

- Metadata and fingerprints: CC BY 4.0.
- Human section text, idea cards, reconstructions: not included; the original
  paper licenses apply.
- Code: MIT (see the repository `LICENSE`).

## Verification

```bash
python scripts/verify_human_sections.py \
    --metadata data/hawt_acad_509/release/metadata.jsonl \
    --texts my_human_sections.jsonl
```

`my_human_sections.jsonl` contains one object per section:
`{"sample_id": "...", "text": "..."}`. Exact and normalized matches are
reported separately.

## Citation

See `CITATION.cff` in the repository root.
