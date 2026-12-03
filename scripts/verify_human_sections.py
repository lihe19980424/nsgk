#!/usr/bin/env python3
"""Verify locally extracted human sections against the released fingerprints.

The public release does not contain the human text.  If you obtain the papers
under their own licenses and extract the sections yourself, this script tells
you whether your copy matches the benchmark that produced the paper's numbers.

Input is a JSONL file with one object per section::

    {"sample_id": "arxiv:1512.01984v2|introduction|llama3_8b_instruct", "text": "..."}

Both the exact SHA-256 and a whitespace/Unicode-normalized SHA-256 are checked;
a normalized match means the words agree even if line breaks or PDF spacing
differs.

Usage:
    python scripts/verify_human_sections.py \
        --metadata data/hawt_acad_509/release/metadata.jsonl \
        --texts my_human_sections.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path


def hashes(text: str) -> tuple[str, str]:
    exact = hashlib.sha256(text.encode("utf-8")).hexdigest()
    normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()
    return exact, hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--texts", type=Path, required=True)
    ap.add_argument("--strict", action="store_true",
                    help="fail unless every fingerprint matches exactly")
    args = ap.parse_args()

    expected = {}
    with args.metadata.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            expected[r["sample_id"]] = r["texts"]["human"]

    exact = normalized = missing = 0
    total = 0
    with args.texts.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            sid = r.get("sample_id")
            if sid not in expected:
                missing += 1
                continue
            total += 1
            exact_hash, norm_hash = hashes(r.get("text", ""))
            if exact_hash == expected[sid]["sha256"]:
                exact += 1
            if norm_hash == expected[sid]["sha256_normalized"]:
                normalized += 1

    print(f"checked {total} sections")
    print(f"  exact matches:      {exact}")
    print(f"  normalized matches: {normalized}")
    if missing:
        print(f"  unknown sample_ids: {missing}")
    if args.strict and (exact != len(expected) or missing):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
