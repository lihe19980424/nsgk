from __future__ import annotations
import argparse, json
from detector_interface import (
    OUTPUT_DIR, TABLE2_BENCHMARKS, DEFAULT_SCORING_LM, DEFAULT_OBSERVER_LM, DEFAULT_EMBED_MODEL,
    DEBUG_MAX_PER_DATASET, DEBUG_SMALL_RUN, build_table2_method_names, build_detector,
    build_table2_dataframe, ensure_dir, evaluate_detector, load_benchmark_adapter,
    plot_time_grid, set_seed, table2_to_latex, split_three_way, percent, clear_model_caches,
)

def parse_args():
    p = argparse.ArgumentParser(description='Run Table 2 with timing')
    p.add_argument('--run', action='store_true')
    p.add_argument('--scoring-model', type=str, default=DEFAULT_SCORING_LM)
    p.add_argument('--observer-model', type=str, default=DEFAULT_OBSERVER_LM)
    p.add_argument('--embed-model', type=str, default=DEFAULT_EMBED_MODEL)
    p.add_argument('--max-per-dataset', type=int, default=DEBUG_MAX_PER_DATASET if DEBUG_SMALL_RUN else -1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--ref-ratio', type=float, default=0.4)
    p.add_argument('--calib-ratio', type=float, default=0.2)
    return p.parse_args()

def main():
    args = parse_args()
    if not args.run:
        print('Use --run to execute Table 2.')
        return
    ensure_dir(OUTPUT_DIR)
    set_seed(args.seed)
    method_names = build_table2_method_names()
    results_by_dataset = {ds:{} for ds in TABLE2_BENCHMARKS}
    time_grid = {}
    for method_name in method_names:
        det = build_detector(method_name, args.scoring_model, args.observer_model, args.embed_model, args.device)
        for dataset_name, paths in TABLE2_BENCHMARKS.items():
            print(f'Running benchmark: {dataset_name} | {method_name}')
            payload = load_benchmark_adapter(paths['human'], paths['machine'], args.max_per_dataset if args.max_per_dataset > 0 else None, args.seed)
            human_ref, human_calib, human_eval = split_three_way(payload['human_texts'], ref_ratio=args.ref_ratio, calib_ratio=args.calib_ratio, seed=args.seed)
            machine_all = []
            for _, texts in payload['machine_texts_by_model'].items():
                machine_all.extend(texts)
            machine_ref, machine_calib, machine_eval = split_three_way(machine_all, ref_ratio=args.ref_ratio, calib_ratio=args.calib_ratio, seed=args.seed)
            res = evaluate_detector(det, human_ref, machine_ref, human_eval, machine_eval, human_calib, machine_calib, measure_time=True)
            results_by_dataset[dataset_name][method_name] = {'AUROC': res.auroc, 'F1': res.f1}
            time_grid.setdefault(dataset_name, {})[method_name] = res.seconds_per_sample
        clear_model_caches()
    suffix = '_debug' if args.max_per_dataset and args.max_per_dataset > 0 else ''
    out_json = OUTPUT_DIR / f'results_table2{suffix}.json'
    out_csv = OUTPUT_DIR / f'results_table2{suffix}.csv'
    out_tex = OUTPUT_DIR / f'table2{suffix}.tex'
    out_time = OUTPUT_DIR / f'table2_time_grid{suffix}.png'
    with out_json.open('w', encoding='utf-8') as f:
        json.dump({'results': {ds:{m:{'AUROC':percent(v['AUROC']), 'F1':percent(v['F1'])} for m,v in block.items()} for ds,block in results_by_dataset.items()}, 'time_seconds_per_sample': time_grid}, f, indent=2, ensure_ascii=False)
    df = build_table2_dataframe(results_by_dataset)
    df.to_csv(out_csv, index=False)
    table2_to_latex(df, out_tex)
    plot_time_grid(time_grid, 1, 4, [], list(TABLE2_BENCHMARKS.keys()), out_time, (22, 4.8))
    print(f'Saved JSON: {out_json}')
    print(f'Saved CSV: {out_csv}')
    print(f'Saved TEX: {out_tex}')
    print(f'Saved TIME FIG: {out_time} and {out_time.with_suffix(".pdf")}')

if __name__ == '__main__':
    main()
