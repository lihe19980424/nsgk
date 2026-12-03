from __future__ import annotations
import argparse, json
from detector_interface import (
    OUTPUT_DIR, COLLECTED_DIR, DEFAULT_SCORING_LM, DEFAULT_OBSERVER_LM, DEFAULT_EMBED_MODEL,
    DEBUG_MAX_PER_DATASET, DEBUG_SMALL_RUN, ATTACK_MODEL_DISPLAY, LENGTH_GRID, ATTACK_MODEL_FILE_PREFIX,
    build_table2_method_names, build_detector, ensure_dir, evaluate_detector, get_cached_lm_scorer,
    load_human_json, load_machine_json, percent, plot_length_curves, set_seed, truncate_to_tokens, split_three_way,
    clear_model_caches,
)

def parse_args():
    p = argparse.ArgumentParser(description='Run length sensitivity evaluation')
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
        print('Use --run to execute length evaluation.')
        return
    max_per_dataset = None if args.max_per_dataset is None or args.max_per_dataset <= 0 else args.max_per_dataset
    ensure_dir(OUTPUT_DIR)
    set_seed(args.seed)
    scorer = get_cached_lm_scorer(args.scoring_model, args.device)
    tok = scorer.tokenizer
    human_x = load_human_json(COLLECTED_DIR / 'xsum_human.json')
    human_w = load_human_json(COLLECTED_DIR / 'wp_human.json')
    human_a = load_human_json(COLLECTED_DIR / 'arxiv_human.json')
    n = len(load_machine_json(COLLECTED_DIR / 'GPT4_machine_test.json')) // 3
    human = (human_x[:n] + human_w[:n] + human_a[:n])
    if max_per_dataset is not None:
        human = human[:max_per_dataset]
    machine_clean = {disp: load_machine_json(COLLECTED_DIR / f"{ATTACK_MODEL_FILE_PREFIX[disp]}_machine_test.json") for disp in ATTACK_MODEL_DISPLAY}
    if max_per_dataset is not None:
        machine_clean = {k:v[:max_per_dataset] for k,v in machine_clean.items()}
    method_names = build_table2_method_names()
    results = {model:{} for model in machine_clean.keys()}
    for method_name in method_names:
        det = build_detector(method_name, args.scoring_model, args.observer_model, args.embed_model, args.device)
        for model_name, machine in machine_clean.items():
            for L in LENGTH_GRID:
                human_L = [truncate_to_tokens(t, tok, L) for t in human]
                machine_L = [truncate_to_tokens(t, tok, L) for t in machine]
                h_ref, h_cal, h_eval = split_three_way(human_L, ref_ratio=args.ref_ratio, calib_ratio=0.2, seed=args.seed)
                m_ref, m_cal, m_eval = split_three_way(machine_L, ref_ratio=args.ref_ratio, calib_ratio=0.2, seed=args.seed)
                print(f'[{det.name}] {model_name} | {L} tokens')
                res = evaluate_detector(det, h_ref, m_ref, h_eval, m_eval, h_cal, m_cal)
                results[model_name].setdefault(L, {})[method_name] = percent(res.auroc)
        clear_model_caches()
    suffix = '_debug' if max_per_dataset is not None else ''
    out_json = OUTPUT_DIR / f'length_eval_results{suffix}.json'
    out_plot = OUTPUT_DIR / f'length_eval_plot{suffix}.png'
    with out_json.open('w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    plot_length_curves(results, out_plot, method_names)
    print(f'Saved JSON: {out_json}')
    print(f'Saved PLOT: {out_plot} and {out_plot.with_suffix(".pdf")}')

if __name__ == '__main__':
    main()
