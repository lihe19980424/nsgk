#!/usr/bin/env python3
"""Add fusion/control rows to the controlled-corpus component ablation.

The original ablation (``generated_run_ablation.py``) uses a 50/50
reference/evaluation split per dataset and generator, with the calibration
subset taken from the last third of the reference half.  This script keeps that
split exactly and evaluates the additional MultiScale fusion and
reference-matched control variants on the same held-out texts.

The embedding model defaults to the model used by the original ablation
(Qwen2.5-0.5B), so the new rows are comparable to the existing SGK rows.  The
existing numbers in ``outputs/results_ablation.json`` are never modified.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import revision_experiments as R  # noqa: E402
from detector_interface import (  # noqa: E402
    DEFAULT_OBSERVER_LM,
    TABLE1_MACHINE_DATASET_ORDER,
    TABLE1_MODEL_ORDER,
    Table1CollectedAdapter,
    get_cached_embedder,
    percent,
    set_seed,
)

OUT = BASE / 'outputs' / 'controlled_ablation_extra.json'
CACHE = BASE / 'outputs' / 'controlled_ablation_extra_cache.pkl'


def split_indices(n: int, ref_ratio: float = 0.5):
    """Indices used by generated_run_ablation.py."""
    n_ref = max(1, int(n * ref_ratio))
    ref = list(range(n_ref))
    ev = list(range(n_ref, n))
    n_cal = max(1, len(ref) // 3)
    cal = ref[-n_cal:]
    return ref, cal, ev


def add_meta(rec: Dict, rid: str, role: str) -> Dict:
    out = dict(rec)
    out['id'] = rid
    out['role'] = role
    return out


def extract_all(embedder, max_per_dataset: int | None, seed: int, cache_path: Path):
    if cache_path.exists():
        with cache_path.open('rb') as f:
            return pickle.load(f)
    adapter = Table1CollectedAdapter()
    humans = adapter.load_humans(max_per_dataset, seed)
    machines = adapter.load_machines({k: len(v) for k, v in humans.items()}, max_per_dataset, seed)
    cache: Dict[str, Dict] = {'human': {}, 'machine': {}}
    for d in TABLE1_MACHINE_DATASET_ORDER:
        print(f'[extract] human {d}', flush=True)
        cache['human'][d] = [
            add_meta(R.extract_record(embedder, t), f'{d}|human|{i}', 'human')
            for i, t in enumerate(humans[d])
        ]
    for g in TABLE1_MODEL_ORDER:
        cache['machine'][g] = {}
        for d in TABLE1_MACHINE_DATASET_ORDER:
            print(f'[extract] {g} {d}', flush=True)
            cache['machine'][g][d] = [
                add_meta(R.extract_record(embedder, t), f'{d}|{g}|{i}', 'ai')
                for i, t in enumerate(machines[g][d])
            ]
    with cache_path.open('wb') as f:
        pickle.dump(cache, f)
    return cache


def cell_records(human: List[Dict], machine: List[Dict], ref_ratio: float = 0.5):
    h_ref, h_cal, h_ev = split_indices(len(human), ref_ratio)
    m_ref, m_cal, m_ev = split_indices(len(machine), ref_ratio)
    recs: List[Dict] = []
    for split, idx, block in (
        ('ref', h_ref, human), ('ref', m_ref, machine),
        ('cal', h_cal, human), ('cal', m_cal, machine),
        ('test', h_ev, human), ('test', m_ev, machine),
    ):
        for i in idx:
            r = dict(block[i])
            r['split'] = split
            recs.append(r)
    test = [r for r in recs if r['split'] == 'test']
    y = np.asarray([1 if r['role'] == 'ai' else 0 for r in test])
    return recs, test, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--embed-model', default=DEFAULT_OBSERVER_LM)
    p.add_argument('--device', default=None)
    p.add_argument('--max-per-dataset', type=int, default=-1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--cache', type=Path, default=CACHE)
    args = p.parse_args()
    max_per = None if args.max_per_dataset <= 0 else args.max_per_dataset
    set_seed(args.seed)
    embedder = get_cached_embedder(args.embed_model, args.device)
    cache = extract_all(embedder, max_per, args.seed, args.cache)

    methods = ['ms_rank', 'ms_vote', 'adjacent', 'length_only']
    results = {m: {} for m in methods}
    for d in TABLE1_MACHINE_DATASET_ORDER:
        for g in TABLE1_MODEL_ORDER:
            recs, test, y = cell_records(cache['human'][d], cache['machine'][g][d])
            scores, _ = R.build_scores(recs, seed=args.seed)
            test_mask = [r['split'] == 'test' for r in recs]
            for m in methods:
                s = np.asarray(scores[m])[np.asarray(test_mask)]
                results[m][f'{d}|{g}'] = float(roc_auc_score(y, s))
            print(f'[cell] {d} | {g}: ' + ', '.join(f'{m}={results[m][f"{d}|{g}"]:.4f}' for m in methods), flush=True)

    payload = {
        'protocol': {
            'source': 'generated_run_ablation.py split',
            'ref_ratio': 0.5,
            'calibration': 'last third of reference half',
            'embed_model': args.embed_model,
            'max_per_dataset': max_per,
            'seed': args.seed,
        },
        'results_auroc_percent': {
            m: {k: percent(v) for k, v in block.items()} for m, block in results.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
