from __future__ import annotations
import argparse, json
from detector_interface import (
    OUTPUT_DIR, DEFAULT_EMBED_MODEL, DEFAULT_OBSERVER_LM, DEBUG_MAX_PER_DATASET, DEBUG_SMALL_RUN,
    TABLE1_MACHINE_DATASET_ORDER, TABLE1_MODEL_ORDER, Table1CollectedAdapter,
    build_ablation_specs, AblationDetector, build_ablation_dataframe, ablation_dataframe_to_latex,
    ensure_dir, evaluate_detector, percent, set_seed, clear_model_caches,
)

def parse_args():
    p = argparse.ArgumentParser(description='Run NSGK ablation')
    p.add_argument('--run', action='store_true')
    p.add_argument('--embed-model', type=str, default=DEFAULT_EMBED_MODEL)
    p.add_argument('--observer-model', type=str, default=DEFAULT_OBSERVER_LM)
    p.add_argument('--max-per-dataset', type=int, default=DEBUG_MAX_PER_DATASET if DEBUG_SMALL_RUN else -1)
    p.add_argument('--ref-ratio', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default=None)
    return p.parse_args()

def main():
    args = parse_args()
    if not args.run:
        print('Use --run to execute ablation.')
        return
    max_per_dataset = None if args.max_per_dataset is None or args.max_per_dataset <= 0 else args.max_per_dataset
    ensure_dir(OUTPUT_DIR)
    set_seed(args.seed)
    adapter = Table1CollectedAdapter()
    human_by_dataset = adapter.load_humans(max_per_dataset=max_per_dataset, seed=args.seed)
    machine_by_model = adapter.load_machines({k: len(v) for k,v in human_by_dataset.items()}, max_per_dataset=max_per_dataset, seed=args.seed)
    specs = build_ablation_specs()
    results = {cfg.name:{d:{} for d in TABLE1_MACHINE_DATASET_ORDER} for cfg in specs}
    for cfg in specs:
        det = AblationDetector(cfg, embed_model_name=args.observer_model, device=args.device)
        for dataset_name in TABLE1_MACHINE_DATASET_ORDER:
            human = human_by_dataset[dataset_name]
            split_h = max(1, int(len(human) * args.ref_ratio))
            human_ref, human_eval = human[:split_h], human[split_h:]
            human_calib = human_ref[-max(1, len(human_ref)//3):]
            for model_name in TABLE1_MODEL_ORDER:
                machine = machine_by_model[model_name][dataset_name]
                split_m = max(1, int(len(machine) * args.ref_ratio))
                machine_ref, machine_eval = machine[:split_m], machine[split_m:]
                machine_calib = machine_ref[-max(1, len(machine_ref)//3):]
                print(f'[{det.name}] {dataset_name} | {model_name}')
                res = evaluate_detector(det, human_ref, machine_ref, human_eval, machine_eval, human_calib, machine_calib)
                results[cfg.name][dataset_name][model_name] = res.auroc
        clear_model_caches()
    suffix = '_debug' if max_per_dataset is not None else ''
    out_json = OUTPUT_DIR / f'results_ablation{suffix}.json'
    out_csv = OUTPUT_DIR / f'results_ablation{suffix}.csv'
    out_tex = OUTPUT_DIR / f'table_ablation{suffix}.tex'
    with out_json.open('w', encoding='utf-8') as f:
        json.dump({'results_auroc_percent': {m:{d:{k:percent(v) for k,v in block.items()} for d, block in ds.items()} for m, ds in results.items()}}, f, indent=2, ensure_ascii=False)
    df = build_ablation_dataframe(results)
    df.to_csv(out_csv, index=False)
    ablation_dataframe_to_latex(df, out_tex)
    print(f'Saved JSON: {out_json}')
    print(f'Saved CSV: {out_csv}')
    print(f'Saved TEX: {out_tex}')

if __name__ == '__main__':
    main()
