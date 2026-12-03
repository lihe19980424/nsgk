from __future__ import annotations
import argparse, json, os
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from scipy.fft import rfft
from sklearn.metrics import roc_auc_score, f1_score
from tqdm import tqdm
import matplotlib.pyplot as plt

# Import necessary functions from detector_interface
from detector_interface import (
    OUTPUT_DIR, 
    ensure_dir, 
    set_seed, 
    load_human_json, 
    load_machine_json, 
    split_three_way, 
    percent, 
    clear_model_caches,
    l2_normalize,
    spectral_entropy,
    safe_mean,
    safe_std,
    choose_best_threshold,
    simple_sentence_split,
    clean_text,
    get_cached_embedder
)

# Define kernel function types
KERNEL_TYPES = [
    'rbf',
    'linear',
    'polynomial',
    'laplacian',
    'sigmoid',
    'cosine'
]

class KernelNSGKDetector:
    """NSGK detector with configurable kernel functions"""
    def __init__(self, embed_model_name: str, kernel_type: str = 'rbf', device=None, 
                 min_sentences: int = 4, max_spectrum_bins: int = 64, 
                 kernel_sigma: float = 1.0, local_window: int = 2, 
                 feature_alpha: float = 0.25):
        self.name = f'NSGK_{kernel_type}'
        self.embed_model_name = embed_model_name
        self.kernel_type = kernel_type
        self.device = device
        self.min_sentences = min_sentences
        self.max_spectrum_bins = max_spectrum_bins
        self.kernel_sigma = kernel_sigma
        self.local_window = local_window
        self.feature_alpha = feature_alpha
        self._embedder = None
        self.human_ref_features = []
        self.machine_ref_features = []
        self.human_entropy_mean = 0.0
        self.human_entropy_std = 1.0
        self.threshold = 0.0
        self.sign = +1

    def _load_embedder(self):
        if self._embedder is None:
            self._embedder = get_cached_embedder(self.embed_model_name, self.device)
        return self._embedder

    def _expand_short(self, sents: List[str]) -> List[str]:
        out = sents[:] if sents else ['[EMPTY]']
        while len(out) < self.min_sentences:
            out.append(out[-1])
        return out

    def _resize(self, x: np.ndarray) -> np.ndarray:
        if x.size >= self.max_spectrum_bins:
            return x[:self.max_spectrum_bins]
        out = np.zeros(self.max_spectrum_bins, dtype=np.float64)
        out[:x.size] = x
        return out

    def _curvature(self, emb: np.ndarray) -> np.ndarray:
        if emb.shape[0] < 3:
            return np.zeros(1, dtype=np.float64)
        v = np.diff(emb, axis=0)
        v_norm = l2_normalize(v)
        dots = np.sum(v_norm[:-1] * v_norm[1:], axis=1)
        dots = np.clip(dots, -1.0, 1.0)
        return np.arccos(dots).astype(np.float64)

    def _lvn(self, kappa: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        if kappa.size <= 1:
            return kappa.astype(np.float64)
        out = np.zeros_like(kappa, dtype=np.float64)
        for i in range(len(kappa)):
            l = max(0, i - self.local_window)
            r = min(len(kappa), i + self.local_window + 1)
            local = kappa[l:r]
            out[i] = (kappa[i] - np.mean(local)) / (np.std(local) + eps)
        return out

    def _extract(self, text: str):
        text = clean_text(text) or '[EMPTY]'
        sents = simple_sentence_split(text)
        sents = self._expand_short(sents) if len(sents) < self.min_sentences else sents
        emb = self._load_embedder().encode(sents)
        curv = self._lvn(self._curvature(emb))
        curv = curv - np.mean(curv)
        spec = np.abs(rfft(curv))
        spec = spec[1:] if spec.size > 1 else spec
        spec = self._resize(spec)
        spec = spec / (np.sum(spec) + 1e-12)
        entropy = spectral_entropy(spec)
        return spec.astype(np.float64), entropy

    def fit(self, human_ref_texts, machine_ref_texts):
        self.human_ref_features = [self._extract(t) for t in tqdm(human_ref_texts, desc=f'{self.name} human refs', leave=False)]
        self.machine_ref_features = [self._extract(t) for t in tqdm(machine_ref_texts, desc=f'{self.name} machine refs', leave=False)]
        self.human_entropy_mean = safe_mean([f[1] for f in self.human_ref_features])
        self.human_entropy_std = safe_std([f[1] for f in self.human_ref_features])

    def _norm(self, feat):
        return feat[0], float((feat[1] - self.human_entropy_mean) / self.human_entropy_std)

    def _kernel_function(self, a_s: np.ndarray, a_e: float, b_s: np.ndarray, b_e: float) -> float:
        # Compute distance
        dist_spec = float(np.sum((a_s - b_s) ** 2))
        dist_ent = float((a_e - b_e) ** 2)
        total_dist = dist_spec + self.feature_alpha * dist_ent
        
        if self.kernel_type == 'rbf':
            # Radial Basis Function kernel
            return float(np.exp(-total_dist / max(self.kernel_sigma ** 2, 1e-12)))
        elif self.kernel_type == 'linear':
            # Linear kernel
            spec_sim = np.dot(a_s, b_s)
            ent_sim = a_e * b_e
            return float(spec_sim + self.feature_alpha * ent_sim)
        elif self.kernel_type == 'polynomial':
            # Polynomial kernel (degree 2)
            c = 1.0
            return float((total_dist / max(self.kernel_sigma ** 2, 1e-12) + c) ** 2)
        elif self.kernel_type == 'laplacian':
            # Laplacian kernel
            return float(np.exp(-np.sqrt(total_dist) / max(self.kernel_sigma, 1e-12)))
        elif self.kernel_type == 'sigmoid':
            # Sigmoid kernel
            return float(np.tanh(total_dist / max(self.kernel_sigma ** 2, 1e-12) + 1.0))
        elif self.kernel_type == 'cosine':
            # Cosine similarity kernel
            norm_a_s = np.linalg.norm(a_s)
            norm_b_s = np.linalg.norm(b_s)
            if norm_a_s == 0 or norm_b_s == 0:
                spec_sim = 0.0
            else:
                spec_sim = np.dot(a_s, b_s) / (norm_a_s * norm_b_s)
            
            # For entropy, compute cosine-like similarity
            ent_sim = (a_e * b_e) / (abs(a_e) * abs(b_e) + 1e-12)
            return float(spec_sim + self.feature_alpha * ent_sim)
        else:
            raise ValueError(f"Unknown kernel type: {self.kernel_type}")

    def score_text(self, text: str) -> float:
        feat = self._extract(text)
        s, e = self._norm(feat)
        
        # Calculate similarities to reference sets
        h_similarities = [self._kernel_function(s, e, *self._norm(r)) for r in self.human_ref_features]
        m_similarities = [self._kernel_function(s, e, *self._norm(r)) for r in self.machine_ref_features]
        
        # Return difference between average similarities to machine and human references
        avg_m_sim = safe_mean(m_similarities)
        avg_h_sim = safe_mean(h_similarities)
        return float(avg_m_sim - avg_h_sim)

    def calibrate(self, human_calib_texts, machine_calib_texts):
        h_scores = [self.score_text(t) for t in tqdm(human_calib_texts, desc=f'{self.name} calib-human')]
        m_scores = [self.score_text(t) for t in tqdm(machine_calib_texts, desc=f'{self.name} calib-machine')]
        thr, sign = choose_best_threshold(h_scores + m_scores, [0] * len(h_scores) + [1] * len(m_scores))
        self.threshold = thr
        self.sign = sign

    def evaluate(self, human_eval_texts, machine_eval_texts):
        h_scores = [self.score_text(t) for t in tqdm(human_eval_texts, desc=f'{self.name} eval-human')]
        m_scores = [self.score_text(t) for t in tqdm(machine_eval_texts, desc=f'{self.name} eval-machine')]
        
        labels = np.array([0] * len(h_scores) + [1] * len(m_scores), dtype=np.int32)
        scores = np.array(h_scores + m_scores, dtype=np.float64)
        signed = self.sign * scores
        preds = (signed > self.threshold).astype(np.int32)
        
        auroc = float(roc_auc_score(labels, signed))
        f1 = float(f1_score(labels, preds, zero_division=0))
        return {'AUROC': auroc, 'F1': f1}


def parse_args():
    p = argparse.ArgumentParser(description='Compare different kernel functions for NSGK')
    p.add_argument('--run', action='store_true')
    p.add_argument('--embed-model', type=str,
                   default=os.environ.get('NSGK_EMBED_MODEL',
                                          '/home/lihe/models/compositional-bert-large-uncased'))
    p.add_argument('--max-per-dataset', type=int, default=200)  # Debug mode
    p.add_argument('--ref-ratio', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if not args.run:
        print('Use --run to execute kernel comparison.')
        return
    
    ensure_dir(OUTPUT_DIR)
    set_seed(args.seed)
    
    # Load the specific dataset
    human_path = str(Path(__file__).resolve().parent / "Data/DetectRL/DetectRL_multidomain_human_test.json")
    machine_path = str(Path(__file__).resolve().parent / "Data/DetectRL/DetectRL_multidomain_machine_test.json")
    
    human_texts = load_human_json(human_path)
    machine_texts = load_machine_json(machine_path)
    
    # Limit dataset size for debugging
    if args.max_per_dataset > 0:
        human_texts = human_texts[:args.max_per_dataset]
        machine_texts = machine_texts[:args.max_per_dataset]
    
    # Split the data
    human_ref, human_calib, human_eval = split_three_way(
        human_texts, ref_ratio=args.ref_ratio, calib_ratio=0.2, seed=args.seed
    )
    machine_ref, machine_calib, machine_eval = split_three_way(
        machine_texts, ref_ratio=args.ref_ratio, calib_ratio=0.2, seed=args.seed
    )
    
    # Evaluate different kernels
    results = {}
    for kernel_type in KERNEL_TYPES:
        print(f"Evaluating kernel: {kernel_type}")
        detector = KernelNSGKDetector(
            embed_model_name=args.embed_model,
            kernel_type=kernel_type,
            device=args.device
        )
        
        # Fit the detector
        detector.fit(human_ref, machine_ref)
        
        # Calibrate the detector
        detector.calibrate(human_calib, machine_calib)
        
        # Evaluate the detector
        eval_result = detector.evaluate(human_eval, machine_eval)
        results[kernel_type] = eval_result
        
        print(f"Kernel {kernel_type}: AUROC={eval_result['AUROC']:.4f}, F1={eval_result['F1']:.4f}")
        
        # Clear caches to save memory
        clear_model_caches()
    
    # Save results
    suffix = '_debug' if args.max_per_dataset > 0 else ''
    out_json = OUTPUT_DIR / f'results_kernel_comparison{suffix}.json'
    out_csv = OUTPUT_DIR / f'results_kernel_comparison{suffix}.csv'
    out_tex = OUTPUT_DIR / f'table_kernel_comparison{suffix}.tex'
    
    # Save JSON
    with out_json.open('w', encoding='utf-8') as f:
        json.dump({
            'results_auroc_percent': {k: {'AUROC': percent(v['AUROC']), 'F1': percent(v['F1'])} for k, v in results.items()},
            'kernel_types': KERNEL_TYPES
        }, f, indent=2, ensure_ascii=False)
    
    # Create DataFrame
    rows = []
    for kernel_type, result in results.items():
        rows.append({
            'Method': f'NSGK_{kernel_type}',
            'AUROC': percent(result['AUROC']),
            'F1': percent(result['F1'])
        })
    
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    
    # Generate LaTeX table
    df_sorted = df.sort_values(by='AUROC', ascending=False)
    with open(out_tex, 'w', encoding='utf-8') as f:
        f.write(r'\begin{table}[htbp]' + '\n')
        f.write(r'\centering' + '\n')
        f.write(r'\caption{Comparison of Different Kernel Functions for NSGK}' + '\n')
        f.write(r'\label{tab:kernel_comparison}' + '\n')
        f.write(r'\begin{tabular}{lcc}' + '\n')
        f.write(r'\toprule' + '\n')
        f.write(r'Method & AUROC (\%) & F1 (\%) \\ ' + '\n')
        f.write(r'\midrule' + '\n')
        
        for _, row in df_sorted.iterrows():
            f.write(f"{row['Method']} & {row['AUROC']:.2f} & {row['F1']:.2f} \\\\\n")
        
        f.write(r'\bottomrule' + '\n')
        f.write(r'\end{tabular}' + '\n')
        f.write(r'\end{table}' + '\n')
    
    print(f'Saved JSON: {out_json}')
    print(f'Saved CSV: {out_csv}')
    print(f'Saved TEX: {out_tex}')


if __name__ == '__main__':
    main()