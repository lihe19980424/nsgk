from __future__ import annotations
import argparse, json
import pandas as pd
from detector_interface import (
    OUTPUT_DIR, DEFAULT_SCORING_LM, DEFAULT_OBSERVER_LM, DEFAULT_EMBED_MODEL,
    DEBUG_MAX_PER_DATASET, DEBUG_SMALL_RUN, ATTACK_TYPES, ATTACK_MODEL_DISPLAY,
    build_table2_method_names, build_detector, ensure_dir, evaluate_detector,
    load_attack_payload, percent, plot_attack_roc_grid, set_seed, split_three_way, clear_model_caches,
)

def parse_args():
    p = argparse.ArgumentParser(description='Run attack robustness evaluation')
    p.add_argument('--run', action='store_true')
    p.add_argument('--scoring-model', type=str, default=DEFAULT_SCORING_LM)
    p.add_argument('--observer-model', type=str, default=DEFAULT_OBSERVER_LM)
    p.add_argument('--embed-model', type=str, default=DEFAULT_EMBED_MODEL)
    p.add_argument('--max-per-dataset', type=int, default=DEBUG_MAX_PER_DATASET if DEBUG_SMALL_RUN else -1)
    p.add_argument('--ref-ratio', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default=None)
    return p.parse_args()

def main():
    args = parse_args()
    if not args.run:
        print('Use --run to execute attack evaluation.')
        return
    max_per_dataset = None if args.max_per_dataset is None or args.max_per_dataset <= 0 else args.max_per_dataset
    ensure_dir(OUTPUT_DIR)
    set_seed(args.seed)
    payload = load_attack_payload(max_per_dataset=max_per_dataset, seed=args.seed)
    human_ref, human_calib, human_eval = split_three_way(payload['human_texts'], ref_ratio=args.ref_ratio, calib_ratio=0.2, seed=args.seed)
    method_names = build_table2_method_names()
    roc_curves = {m:{} for m in ATTACK_MODEL_DISPLAY}
    rows=[]
    for method_name in method_names:
        det = build_detector(method_name, args.scoring_model, args.observer_model, args.embed_model, args.device)
        for model_name in ATTACK_MODEL_DISPLAY:
            roc_curves[model_name].setdefault
            for attack_name in ATTACK_TYPES.keys():
                machine = payload['machine_texts_by_model'][model_name][attack_name]
                machine_ref, machine_calib, machine_eval = split_three_way(machine, ref_ratio=args.ref_ratio, calib_ratio=0.2, seed=args.seed)
                print(f'[{det.name}] {model_name} | {attack_name}')
                res = evaluate_detector(det, human_ref, machine_ref, human_eval, machine_eval, human_calib, machine_calib, return_curve=True)
                roc_curves[model_name].setdefault(attack_name, {})[method_name] = (res.fpr, res.tpr, percent(res.auroc))
                rows.append({'Model':model_name,'Attack':attack_name,'Method':method_name,'AUROC':percent(res.auroc),'F1':percent(res.f1)})
        clear_model_caches()
    suffix = '_debug' if max_per_dataset is not None else ''
    out_json = OUTPUT_DIR / f'attack_eval_results{suffix}.json'
    out_csv = OUTPUT_DIR / f'attack_eval_auroc{suffix}.csv'
    out_plot = OUTPUT_DIR / f'attack_robustness_plot{suffix}.png'
    serial = {m:{a:{k:{'fpr':v[0].tolist(),'tpr':v[1].tolist(),'auroc':v[2]} for k,v in blk.items()} for a,blk in attacks.items()} for m,attacks in roc_curves.items()}
    with out_json.open('w', encoding='utf-8') as f:
        json.dump(serial, f, indent=2, ensure_ascii=False)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    plot_attack_roc_grid(roc_curves, out_plot, method_names)
    print(f'Saved JSON: {out_json}')
    print(f'Saved CSV: {out_csv}')
    print(f'Saved PLOT: {out_plot} and {out_plot.with_suffix(".pdf")}')

if __name__ == '__main__':
    main()
