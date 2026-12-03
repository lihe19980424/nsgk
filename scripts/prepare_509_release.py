#!/usr/bin/env python3
"""Build the redistributable HAWT-Acad 509-paper metadata release.

The released corpus contains arXiv source text.  Its own ``release_info`` marks
``public_human_text_release_allowed: false`` for every sample, and the
idea-card / reconstruction tracks can contain long verbatim spans, so this
script publishes **no text at all**.  It emits, per paired sample:

  * source metadata (paper id, title, venue, year, field, URL, license),
  * the paper-disjoint split role,
  * the task labels and similarity diagnostics,
  * SHA-256 fingerprints and length statistics for the human section, the AI
    reconstruction, and the idea card.

Users who obtain the papers under their own licenses can run
``verify_human_sections.py`` to check that their local extraction matches the
fingerprints in this release.

Usage:
    python scripts/prepare_509_release.py
    python scripts/prepare_509_release.py --restricted data/hawt_acad_509/restricted \
        --out data/hawt_acad_509/release
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DEFAULT_RESTRICTED = BASE / "data" / "hawt_acad_509" / "restricted"
DEFAULT_OUT = BASE / "data" / "hawt_acad_509" / "release"
GENERATORS = ("llama3_8b_instruct", "gpt5_codex_agent")
CARD_FIELDS = (
    "problem", "motivation", "main_idea", "method_summary",
    "experimental_setup", "limitations", "metrics", "claimed_contributions",
    "datasets", "baselines",
)


def text_stats(text: str) -> dict:
    """Hashes and counts for one text; the text itself is never stored."""
    exact = text.encode("utf-8")
    normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    return {
        "sha256": hashlib.sha256(exact).hexdigest(),
        "sha256_normalized": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        "n_chars": len(text),
        "n_words": len(text.split()),
        "n_sentences": len(sents),
        "included": False,
    }


def card_stats(card: dict) -> dict:
    joined = "\n".join(str(card.get(k, "")) for k in CARD_FIELDS)
    out = text_stats(joined)
    out["n_fields"] = sum(1 for k in CARD_FIELDS if str(card.get(k, "")).strip())
    out["field_words"] = {k: len(str(card.get(k, "")).split()) for k in CARD_FIELDS}
    return out


def public_record(d: dict) -> dict:
    versions = {v.get("actor"): v.get("text", "") for v in d.get("versions", [])}
    source = d.get("source") or {}
    license_info = source.get("license") or {}
    return {
        "schema_version": "1.0-public-metadata",
        "sample_id": d["sample_id"],
        "paper_id": d["paper_id"],
        "paper_title": d.get("paper_title"),
        "venue": d.get("venue"),
        "year": d.get("year"),
        "field": d.get("field"),
        "section_type": d.get("section_type"),
        "section_title": d.get("section_title"),
        "generator_id": d.get("generator_id"),
        "source": {
            "paper_url": source.get("paper_url"),
            "pdf_url": source.get("pdf_url"),
            "paper_source": source.get("paper_source"),
            "source_type": source.get("source_type"),
            "open_access": source.get("open_access"),
            "license": {
                "id": license_info.get("id"),
                "oa_status": license_info.get("oa_status"),
                "can_redistribute_human_text": license_info.get("can_redistribute_human_text"),
                "can_redistribute_pdf": license_info.get("can_redistribute_pdf"),
            },
        },
        "split": d.get("split"),
        "labels": d.get("labels"),
        "tasks": d.get("tasks"),
        "similarity_info": d.get("similarity_info"),
        "texts": {
            "human": text_stats(versions.get("human", "")),
            "ai": text_stats(versions.get("ai", "")),
        },
        "idea_card": card_stats(d.get("idea_card") or {}),
        "redistribution": {
            "human_text_included": False,
            "ai_text_included": False,
            "idea_card_included": False,
            "reason": (
                "The source metadata marks the human section as not "
                "redistributable, and the idea cards / reconstructions contain "
                "verbatim spans of that section; only fingerprints and "
                "statistics are released."
            ),
        },
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--restricted", type=Path, default=DEFAULT_RESTRICTED)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--zip", type=Path, default=None)
    args = ap.parse_args()

    root = args.restricted / "releases" / "staging_ready_v21" / "final_dual_generator"
    out = args.out
    (out / "splits").mkdir(parents=True, exist_ok=True)

    records = []
    for gen in GENERATORS:
        path = root / "detection" / "by_generator" / f"{gen}.jsonl"
        with path.open(encoding="utf-8") as f:
            for line in f:
                records.append(public_record(json.loads(line)))
    records.sort(key=lambda r: r["sample_id"])

    meta_path = out / "metadata.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    papers = {}
    for r in records:
        p = papers.setdefault(r["paper_id"], {
            "paper_id": r["paper_id"],
            "paper_title": r["paper_title"],
            "venue": r["venue"],
            "year": r["year"],
            "field": r["field"],
            "split": r["split"].get("role") if r.get("split") else None,
            "paper_url": r["source"].get("paper_url"),
            "pdf_url": r["source"].get("pdf_url"),
            "license": r["source"].get("license", {}).get("id"),
            "sections": 0,
        })
        p["sections"] += 1
    paper_path = out / "paper_index.jsonl"
    with paper_path.open("w", encoding="utf-8") as f:
        for pid in sorted(papers):
            f.write(json.dumps(papers[pid], ensure_ascii=False) + "\n")

    src_split = root / "detection" / "splits" / "paper_80_20_seed42" / "paper_split.jsonl"
    split_path = out / "splits" / "paper_split.jsonl"
    split_path.write_bytes(src_split.read_bytes())

    counts = {
        "papers": len(papers),
        "samples": len(records),
        "by_generator": dict(Counter(r["generator_id"] for r in records)),
        "by_section": dict(Counter(r["section_type"] for r in records)),
        "by_field": dict(Counter(r["field"] for r in records)),
        "by_split_role": dict(Counter(
            (r.get("split") or {}).get("role") for r in records)),
        "papers_by_split_role": dict(Counter(p["split"] for p in papers.values())),
    }
    manifest = {
        "name": "HAWT-Acad 509",
        "release": "1.0-public-metadata",
        "description": (
            "Paper-disjoint paired benchmark of 509 open-access papers "
            "(3 sections each, two generators). This public release contains "
            "metadata and SHA-256 fingerprints only; the source text is not "
            "redistributed."
        ),
        "license": {
            "metadata": "CC BY 4.0",
            "source_text": "not included; original paper licenses apply",
        },
        "counts": counts,
        "files": {
            "metadata.jsonl": sha256_file(meta_path),
            "paper_index.jsonl": sha256_file(paper_path),
            "splits/paper_split.jsonl": sha256_file(split_path),
        },
        "verification": (
            "Each record stores sha256 (exact UTF-8 bytes) and "
            "sha256_normalized (NFKC + collapsed whitespace + stripped) for the "
            "human section, AI reconstruction, and idea card. Run "
            "scripts/verify_human_sections.py against locally extracted text."
        ),
    }
    manifest_path = out / "release_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    card_path = out / "DATA_CARD.md"
    card_src = BASE / "data" / "hawt_acad_509" / "DATA_CARD.md"
    card_path.write_bytes(card_src.read_bytes())

    readme_path = out / "README.md"
    readme_path.write_text(
        "# HAWT-Acad 509 — public metadata release\n\n"
        "This archive contains no source text. `metadata.jsonl` stores one row\n"
        "per paired sample with source URLs, split, labels, similarity\n"
        "diagnostics, and SHA-256 fingerprints plus length statistics for the\n"
        "human section, the AI reconstruction, and the idea card.\n\n"
        "Verify a local extraction with `scripts/verify_human_sections.py` from\n"
        "the NSGK repository. See `DATA_CARD.md` for licensing and intended use.\n",
        encoding="utf-8",
    )

    sums = out / "SHA256SUMS"
    files = [meta_path, paper_path, split_path, manifest_path, card_path, readme_path]
    with sums.open("w", encoding="utf-8") as f:
        for p in files:
            f.write(f"{sha256_file(p)}  {p.relative_to(out)}\n")

    zip_path = args.zip
    if zip_path is None:
        zip_path = out.parent / "hawt_acad_509_public_metadata.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files + [sums]:
            z.write(p, p.relative_to(out))
    print(f"wrote {out}")
    print(f"  samples={len(records)} papers={len(papers)}")
    print(f"  archive={zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
