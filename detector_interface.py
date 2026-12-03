from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.fft import rfft
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from tqdm import tqdm

try:
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
except Exception:  # pragma: no cover
    torch = None
    AutoModel = None
    AutoModelForCausalLM = None
    AutoTokenizer = None

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / 'outputs'
COLLECTED_DIR = BASE_DIR / 'Data' / 'Collected data'
DETECTRL_DIR = BASE_DIR / 'Data' / 'DetectRL'
M4_DIR = BASE_DIR / 'Data' / 'M4'
REALDET_DIR = BASE_DIR / 'Data' / 'RealDet'
ATTACK_DIR = BASE_DIR / 'Data' / 'Text_attack'

DEFAULT_SCORING_LM = os.environ.get('NSGK_SCORING_LM', '/home/lihe/models/gpt2-xl')
DEFAULT_OBSERVER_LM = os.environ.get('NSGK_OBSERVER_LM', '/home/lihe/models/Qwen2.5-0.5B')
DEFAULT_EMBED_MODEL = os.environ.get(
    'NSGK_EMBED_MODEL', '/home/lihe/models/compositional-bert-large-uncased')

DEBUG_SMALL_RUN = True
DEBUG_MAX_PER_DATASET = 200
TABLE1_MACHINE_DATASET_ORDER = ['XSum', 'WritingPrompts', 'ArXiv']
TABLE1_MODEL_ORDER = ['Claude', 'Gemini', 'GPT4']
TABLE2_BENCHMARKS = {
    'M4': {'human': M4_DIR / 'M4_human_test.json', 'machine': M4_DIR / 'M4_machine_test.json'},
    'DetectRL Multi-LLM': {'human': DETECTRL_DIR / 'DetectRL_multillm_human_test.json', 'machine': DETECTRL_DIR / 'DetectRL_multillm_machine_test.json'},
    'DetectRL Multi-Domain': {'human': DETECTRL_DIR / 'DetectRL_multidomain_human_test.json', 'machine': DETECTRL_DIR / 'DetectRL_multidomain_machine_test.json'},
    'RealDet': {'human': REALDET_DIR / 'RealDet_human_test.json', 'machine': REALDET_DIR / 'RealDet_machine_test.json'},
}
ATTACK_TYPES = {
    'Insertion': 'insert',
    'Deletion': 'delete',
    'Substitution': 'replace',
    'Paraphrase': 'dipper',
}
ATTACK_MODEL_DISPLAY = ['GPT 4 Turbo', 'Gemini 2.0 Flash', 'Claude 3.7 Sonnet']
ATTACK_MODEL_FILE_PREFIX = {'GPT 4 Turbo': 'GPT4', 'Gemini 2.0 Flash': 'Gemini', 'Claude 3.7 Sonnet': 'Claude'}
LENGTH_GRID = [50, 150, 250]
PLOT_METHOD_ORDER = ['likelihood', 'entropy', 'logrank', 'DetectGPT', 'FastDetectGPT', 'Binoculars', 'NSGK(ours)']
HATCHES = ['/', '\\\\', 'x', '-', '|', '.', '+', 'o']
_COLORS = ['#4C78A8', '#F58518', '#54A24B', '#E45756', '#72B7B2', '#B279A2', '#FF9DA6', '#9D755D']

_LM_SCORER_CACHE: Dict[Tuple[str, str], 'CausalLMScorer'] = {}
_EMBEDDER_CACHE: Dict[Tuple[str, str], 'LocalTextEmbedder'] = {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def clear_cuda() -> None:
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def clear_model_caches() -> None:
    global _LM_SCORER_CACHE, _EMBEDDER_CACHE
    _LM_SCORER_CACHE = {}
    _EMBEDDER_CACHE = {}
    clear_cuda()


def require_local_path(model_name: str) -> None:
    if not os.path.exists(model_name):
        raise FileNotFoundError(f'Local model path does not exist: {model_name}')


def clean_text(text: str) -> str:
    text = str(text).replace('\x00', ' ')
    return re.sub(r'\s+', ' ', text).strip()


def maybe_truncate_texts(texts: Sequence[str], max_n: Optional[int], seed: int = 42) -> List[str]:
    texts = [clean_text(t) for t in texts if clean_text(t)]
    if max_n is None or max_n <= 0 or len(texts) <= max_n:
        return texts
    rng = random.Random(seed)
    texts = list(texts)
    rng.shuffle(texts)
    return texts[:max_n]


def split_three_way(texts: Sequence[str], ref_ratio: float = 0.4, calib_ratio: float = 0.2, seed: int = 42) -> Tuple[List[str], List[str], List[str]]:
    texts = [clean_text(t) for t in texts if clean_text(t)]
    rng = random.Random(seed)
    texts = list(texts)
    rng.shuffle(texts)
    n = len(texts)
    n_ref = max(1, int(n * ref_ratio))
    n_cal = max(1, int(n * calib_ratio))
    if n_ref + n_cal >= n:
        n_ref = max(1, n // 3)
        n_cal = max(1, n // 3)
    ref = texts[:n_ref]
    cal = texts[n_ref:n_ref + n_cal]
    eva = texts[n_ref + n_cal:]
    if not eva:
        eva = cal[-1:] if cal else ref[-1:]
    return ref, cal, eva


def simple_sentence_split(text: str) -> List[str]:
    text = clean_text(text)
    if not text:
        return []
    parts = re.split(r'(?<=[.!?])\s+', text)
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) <= 1:
        parts = re.split(r'[;:]\s*', text)
        parts = [p.strip() for p in parts if p.strip()]
    return parts if parts else [text]


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(norm, eps, None)


def spectral_entropy(prob: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(prob, dtype=np.float64)
    p = p / (np.sum(p) + eps)
    p = np.clip(p, eps, 1.0)
    return float(-np.sum(p * np.log(p)))


def percent(x: float) -> float:
    return 100.0 * float(x)


def safe_mean(xs: Sequence[float]) -> float:
    return float(np.mean([float(x) for x in xs])) if xs else 0.0


def safe_std(xs: Sequence[float], eps: float = 1e-12) -> float:
    return float(np.std([float(x) for x in xs])) + eps if xs else 1.0


def choose_best_threshold(scores: Sequence[float], labels: Sequence[int]) -> Tuple[float, int]:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    uniq = np.unique(scores)
    if len(uniq) == 1:
        uniq = np.array([uniq[0] - 1e-6, uniq[0], uniq[0] + 1e-6])
    best = (-1.0, 0.0, +1)
    for sign in (+1, -1):
        signed = sign * scores
        for thr in uniq:
            pred = (signed > thr).astype(int)
            f1 = f1_score(labels, pred, zero_division=0)
            if f1 > best[0]:
                best = (float(f1), float(thr), sign)
    return best[1], best[2]


def load_human_json(path: str | Path) -> List[str]:
    with Path(path).open('r', encoding='utf-8') as f:
        d = json.load(f)
    return [clean_text(t) for t in d.get('human_text', []) if clean_text(t)]


def load_machine_json(path: str | Path) -> List[str]:
    with Path(path).open('r', encoding='utf-8') as f:
        d = json.load(f)
    return [clean_text(t) for t in d.get('machine_text', []) if clean_text(t)]


def truncate_to_tokens(text: str, tokenizer, target_tokens: int) -> str:
    ids = tokenizer.encode(clean_text(text), add_special_tokens=False)[:target_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True) if ids else ''


class Table1CollectedAdapter:
    HUMAN_FILES = {
        'XSum': COLLECTED_DIR / 'xsum_human.json',
        'WritingPrompts': COLLECTED_DIR / 'wp_human.json',
        'ArXiv': COLLECTED_DIR / 'arxiv_human.json',
    }
    MACHINE_FILES = {
        'Claude': COLLECTED_DIR / 'Claude_machine_test.json',
        'Gemini': COLLECTED_DIR / 'Gemini_machine_test.json',
        'GPT4': COLLECTED_DIR / 'GPT4_machine_test.json',
    }

    def load_humans(self, max_per_dataset: Optional[int], seed: int) -> Dict[str, List[str]]:
        return {k: maybe_truncate_texts(load_human_json(v), max_per_dataset, seed) for k, v in self.HUMAN_FILES.items()}

    def load_machines(self, dataset_lengths: Dict[str, int], max_per_dataset: Optional[int], seed: int) -> Dict[str, Dict[str, List[str]]]:
        out: Dict[str, Dict[str, List[str]]] = {}
        for model_name, path in self.MACHINE_FILES.items():
            all_texts = load_machine_json(path)
            start = 0
            out[model_name] = {}
            for d in TABLE1_MACHINE_DATASET_ORDER:
                n = dataset_lengths[d]
                out[model_name][d] = maybe_truncate_texts(all_texts[start:start+n], max_per_dataset, seed)
                start += n
        return out


def load_benchmark_adapter(human_path: str | Path, machine_path: str | Path, max_per_dataset: Optional[int], seed: int = 42) -> Dict[str, Any]:
    human_texts = maybe_truncate_texts(load_human_json(human_path), max_per_dataset, seed)
    with Path(machine_path).open('r', encoding='utf-8') as f:
        machine_raw = json.load(f)
    if 'machine_text' in machine_raw and isinstance(machine_raw['machine_text'], list):
        machine_texts_by_model = {'all': maybe_truncate_texts(machine_raw['machine_text'], max_per_dataset, seed)}
    else:
        machine_texts_by_model = {}
        for k, v in machine_raw.items():
            if isinstance(v, list):
                machine_texts_by_model[k] = maybe_truncate_texts(v, max_per_dataset, seed)
    return {'human_texts': human_texts, 'machine_texts_by_model': machine_texts_by_model}


def load_attack_payload(max_per_dataset: Optional[int], seed: int = 42) -> Dict[str, Any]:
    human_x = load_human_json(COLLECTED_DIR / 'xsum_human.json')
    human_w = load_human_json(COLLECTED_DIR / 'wp_human.json')
    human_a = load_human_json(COLLECTED_DIR / 'arxiv_human.json')
    n = len(load_machine_json(COLLECTED_DIR / 'GPT4_machine_test.json')) // 3
    human = human_x[:n] + human_w[:n] + human_a[:n]
    human = maybe_truncate_texts(human, max_per_dataset, seed)
    machine_texts_by_model: Dict[str, Dict[str, List[str]]] = {}
    for disp_name in ATTACK_MODEL_DISPLAY:
        prefix = ATTACK_MODEL_FILE_PREFIX[disp_name]
        machine_texts_by_model[disp_name] = {}
        for attack_name, suffix in ATTACK_TYPES.items():
            path = ATTACK_DIR / f'{prefix}_machine_test_{suffix}.json'
            machine_texts_by_model[disp_name][attack_name] = maybe_truncate_texts(load_machine_json(path), max_per_dataset, seed)
    return {'human_texts': human, 'machine_texts_by_model': machine_texts_by_model}


class LocalTextEmbedder:
    def __init__(self, model_name: str, device: Optional[str] = None) -> None:
        require_local_path(model_name)
        self.model_name = model_name
        self.device = device or ('cuda' if torch is not None and torch.cuda.is_available() else 'cpu')
        if AutoTokenizer is None or AutoModel is None or torch is None:
            raise ImportError('transformers + torch are required for embeddings')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=True, legacy=False)
        
        # pad_token
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            elif self.tokenizer.unk_token is not None:
                self.tokenizer.pad_token = self.tokenizer.unk_token
            else:
                self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})        
        
        self.encoder = AutoModel.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)
        self.encoder.to(self.device)
        self.encoder.eval()

    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        all_vecs: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i:i+batch_size])
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors='pt')
                enc = {k: v.to(self.device) for k, v in enc.items()}
                outputs = self.encoder(**enc)
                last_hidden = outputs.last_hidden_state
                mask = enc['attention_mask'].unsqueeze(-1).expand(last_hidden.size()).float()
                pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                all_vecs.append(pooled.cpu().numpy().astype(np.float64))
        return np.concatenate(all_vecs, axis=0)


def get_cached_embedder(model_name: str, device: Optional[str] = None) -> LocalTextEmbedder:
    resolved_device = device or ('cuda' if torch is not None and torch.cuda.is_available() else 'cpu')
    key = (model_name, resolved_device)
    if key not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[key] = LocalTextEmbedder(model_name, resolved_device)
    return _EMBEDDER_CACHE[key]


class CausalLMScorer:
    def __init__(self, model_name: str, device: Optional[str] = None) -> None:
        require_local_path(model_name)
        if AutoTokenizer is None or AutoModelForCausalLM is None or torch is None:
            raise ImportError('transformers + torch are required for LM scoring')
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)
        self.model.to(self.device)
        self.model.eval()

    def _encode(self, text: str):
        text = clean_text(text) or '[EMPTY]'
        enc = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=1024, add_special_tokens=True)
        input_ids = enc['input_ids']
        mask = enc['attention_mask']
        if input_ids.shape[-1] < 2:
            eos = self.tokenizer.eos_token_id or 0
            extra = torch.tensor([[eos]], dtype=input_ids.dtype)
            input_ids = torch.cat([input_ids, extra], dim=-1)
            mask = torch.cat([mask, torch.ones_like(extra)], dim=-1)
        return input_ids.to(self.device), mask.to(self.device)

    @torch.no_grad()
    def score_text(self, text: str) -> Dict[str, float]:
        input_ids, mask = self._encode(text)
        logits = self.model(input_ids=input_ids, attention_mask=mask).logits[:, :-1, :]
        labels = input_ids[:, 1:]
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        entropy = -(probs * log_probs).sum(dim=-1)
        gold_logits = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        ranks = (logits > gold_logits.unsqueeze(-1)).sum(dim=-1).float() + 1.0
        return {
            'likelihood': float(token_log_probs.mean().item()),
            'entropy': float(entropy.mean().item()),
            'logrank': float(torch.log(ranks).mean().item()),
        }

    @torch.no_grad()
    def detailed_stats(self, text: str) -> Dict[str, Any]:
        input_ids, mask = self._encode(text)
        logits = self.model(input_ids=input_ids, attention_mask=mask).logits[:, :-1, :]
        labels = input_ids[:, 1:]
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        expected_logp = (probs * log_probs).sum(dim=-1)
        expected_logp2 = (probs * (log_probs ** 2)).sum(dim=-1)
        var_logp = (expected_logp2 - expected_logp ** 2).clamp(min=1e-12)
        return {
            'token_log_probs': token_log_probs.squeeze(0).cpu().numpy(),
            'expected_logp': expected_logp.squeeze(0).cpu().numpy(),
            'var_logp': var_logp.squeeze(0).cpu().numpy(),
            'likelihood': float(token_log_probs.mean().item()),
            'entropy': float((-(probs * log_probs).sum(dim=-1)).mean().item()),
        }


def get_cached_lm_scorer(model_name: str, device: Optional[str] = None) -> CausalLMScorer:
    resolved_device = device or ('cuda' if torch is not None and torch.cuda.is_available() else 'cpu')
    key = (model_name, resolved_device)
    if key not in _LM_SCORER_CACHE:
        _LM_SCORER_CACHE[key] = CausalLMScorer(model_name, resolved_device)
    return _LM_SCORER_CACHE[key]


class BaseDetector:
    def __init__(self, name: str) -> None:
        self.name = name
        self.threshold = 0.0
        self.sign = +1

    def fit(self, human_ref_texts: Sequence[str], machine_ref_texts: Sequence[str]) -> None:
        return

    def score_text(self, text: str) -> float:
        raise NotImplementedError

    def score_many(self, texts: Sequence[str], desc: str = '') -> List[float]:
        return [self.score_text(t) for t in tqdm(texts, desc=desc, leave=False)]

    def calibrate(self, human_calib_texts: Sequence[str], machine_calib_texts: Sequence[str]) -> None:
        h = self.score_many(human_calib_texts, f'{self.name} calib-human')
        m = self.score_many(machine_calib_texts, f'{self.name} calib-machine')
        thr, sign = choose_best_threshold(h + m, [0] * len(h) + [1] * len(m))
        self.threshold = thr
        self.sign = sign

    def evaluate(self, human_eval_texts: Sequence[str], machine_eval_texts: Sequence[str]) -> Dict[str, float]:
        h = self.score_many(human_eval_texts, f'{self.name} eval-human')
        m = self.score_many(machine_eval_texts, f'{self.name} eval-machine')
        labels = np.array([0] * len(h) + [1] * len(m), dtype=np.int32)
        scores = np.array(h + m, dtype=np.float64)
        signed = self.sign * scores
        preds = (signed > self.threshold).astype(np.int32)
        return {'AUROC': float(roc_auc_score(labels, signed)), 'F1': float(f1_score(labels, preds, zero_division=0))}


class StatisticDetector(BaseDetector):
    def __init__(self, name: str, scorer: CausalLMScorer, key: str) -> None:
        super().__init__(name)
        self.scorer = scorer
        self.key = key

    def score_text(self, text: str) -> float:
        return float(self.scorer.score_text(text)[self.key])


class DetectGPTDetector(BaseDetector):
    def __init__(self, scorer: CausalLMScorer, n_perturbations: int = 12, perturb_frac: float = 0.12, seed: int = 42) -> None:
        super().__init__('DetectGPT')
        self.scorer = scorer
        self.n_perturbations = n_perturbations
        self.perturb_frac = perturb_frac
        self.rng = random.Random(seed)

    def _perturb(self, text: str) -> str:
        words = clean_text(text).split()
        if len(words) < 8:
            return text
        words = words[:]
        n_ops = max(1, int(len(words) * self.perturb_frac))
        for _ in range(n_ops):
            op = self.rng.choice(['delete', 'swap', 'duplicate'])
            if op == 'delete' and len(words) > 5:
                del words[self.rng.randrange(len(words))]
            elif op == 'swap' and len(words) > 5:
                i = self.rng.randrange(len(words) - 1)
                words[i], words[i + 1] = words[i + 1], words[i]
            else:
                idx = self.rng.randrange(len(words))
                words.insert(idx, words[idx])
        return ' '.join(words)

    def score_text(self, text: str) -> float:
        base = self.scorer.score_text(text)['likelihood']
        pert = [self.scorer.score_text(self._perturb(text))['likelihood'] for _ in range(self.n_perturbations)]
        return float((base - np.mean(pert)) / (np.std(pert) + 1e-6))


class FastDetectGPTDetector(BaseDetector):
    def __init__(self, scorer: CausalLMScorer) -> None:
        super().__init__('FastDetectGPT')
        self.scorer = scorer

    def score_text(self, text: str) -> float:
        st = self.scorer.detailed_stats(text)
        obs = np.asarray(st['token_log_probs'])
        exp = np.asarray(st['expected_logp'])
        var = np.asarray(st['var_logp'])
        return float((obs.sum() - exp.sum()) / math.sqrt(var.sum() + 1e-12))


class BinocularsDetector(BaseDetector):
    def __init__(self, observer: CausalLMScorer, performer: CausalLMScorer) -> None:
        super().__init__('Binoculars')
        self.observer = observer
        self.performer = performer

    def score_text(self, text: str) -> float:
        return float(self.observer.score_text(text)['likelihood'] - self.performer.score_text(text)['likelihood'])


@dataclass
class NSGKFeature:
    spectrum: np.ndarray
    entropy: float


class NSGKDetector(BaseDetector):
    def __init__(self, embed_model_name: str, device: Optional[str] = None, min_sentences: int = 4, max_spectrum_bins: int = 64, kernel_sigma: float = 1.0, local_window: int = 2, feature_alpha: float = 0.25, kernel_type: str = 'rbf') -> None:
        super().__init__('NSGK(ours)')
        self.embed_model_name = embed_model_name
        self.device = device
        self.min_sentences = min_sentences
        self.max_spectrum_bins = max_spectrum_bins
        self.kernel_sigma = kernel_sigma
        self.local_window = local_window
        self.feature_alpha = feature_alpha
        self.kernel_type = kernel_type  # 添加这一行
        self._embedder = None
        self.human_ref_features: List[NSGKFeature] = []
        self.machine_ref_features: List[NSGKFeature] = []
        self.human_entropy_mean = 0.0
        self.human_entropy_std = 1.0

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

    def _extract(self, text: str) -> NSGKFeature:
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
        return NSGKFeature(spec.astype(np.float64), spectral_entropy(spec))

    def fit(self, human_ref_texts: Sequence[str], machine_ref_texts: Sequence[str]) -> None:
        self.human_ref_features = [self._extract(t) for t in tqdm(human_ref_texts, desc='NSGK human refs', leave=False)]
        self.machine_ref_features = [self._extract(t) for t in tqdm(machine_ref_texts, desc='NSGK machine refs', leave=False)]
        self.human_entropy_mean = safe_mean([f.entropy for f in self.human_ref_features])
        self.human_entropy_std = safe_std([f.entropy for f in self.human_ref_features])

    def _norm(self, feat: NSGKFeature) -> Tuple[np.ndarray, float]:
        return feat.spectrum, float((feat.entropy - self.human_entropy_mean) / self.human_entropy_std)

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

    _kernel = _kernel_function

    def _kernel(self, a_s: np.ndarray, a_e: float, b_s: np.ndarray, b_e: float) -> float:
        dist = float(np.sum((a_s - b_s) ** 2)) + self.feature_alpha * float((a_e - b_e) ** 2)
        return float(np.exp(-dist / max(self.kernel_sigma ** 2, 1e-12)))

    def score_text(self, text: str) -> float:
        feat = self._extract(text)
        s,e = self._norm(feat)
        h = [self._kernel(s,e,*self._norm(r)) for r in self.human_ref_features]
        m = [self._kernel(s,e,*self._norm(r)) for r in self.machine_ref_features]
        return float(safe_mean(m) - safe_mean(h))



@dataclass
class AblationConfig:
    name: str
    use_curvature: bool = True
    use_spectrum: bool = True
    use_kernel: bool = True
    use_lvn: bool = False
    use_relent: bool = False


class AblationDetector(BaseDetector):
    def __init__(self, config: AblationConfig, embed_model_name: str, device: Optional[str] = None, max_spectrum_bins: int = 64):
        super().__init__(config.name)
        self.cfg = config
        self.embed_model_name = embed_model_name
        self.device = device
        self.max_spectrum_bins = max_spectrum_bins
        self._embedder = None
        self.human_ref_features: List[Tuple[np.ndarray,float]] = []
        self.machine_ref_features: List[Tuple[np.ndarray,float]] = []
        self.human_entropy_mean = 0.0
        self.human_entropy_std = 1.0

    def _embed(self):
        if self._embedder is None:
            self._embedder = get_cached_embedder(self.embed_model_name, self.device)
        return self._embedder

    def _feat(self, text: str) -> Tuple[np.ndarray,float]:
        sents = simple_sentence_split(clean_text(text) or '[EMPTY]')
        if len(sents) < 4:
            sents = sents + [sents[-1] if sents else '[EMPTY]'] * (4-len(sents))
        emb = self._embed().encode(sents)
        if self.cfg.use_curvature:
            v = np.diff(emb, axis=0)
            v_norm = l2_normalize(v)
            dots = np.sum(v_norm[:-1] * v_norm[1:], axis=1)
            sig = np.arccos(np.clip(dots,-1,1)) if len(dots)>0 else np.zeros(1)
        else:
            sig = np.linalg.norm(np.diff(emb, axis=0), axis=1) if emb.shape[0] > 1 else np.zeros(1)
        if self.cfg.use_lvn and sig.size>1:
            out = np.zeros_like(sig)
            for i in range(len(sig)):
                l=max(0,i-2); r=min(len(sig),i+3)
                local=sig[l:r]
                out[i]=(sig[i]-np.mean(local))/(np.std(local)+1e-12)
            sig = out
        sig = sig - np.mean(sig)
        if self.cfg.use_spectrum:
            rep = np.abs(rfft(sig))
            rep = rep[1:] if rep.size>1 else rep
        else:
            rep = sig
        rep = rep[:self.max_spectrum_bins] if rep.size>=self.max_spectrum_bins else np.pad(rep,(0,self.max_spectrum_bins-rep.size))
        rep = rep / (np.sum(np.abs(rep)) + 1e-12)
        ent = spectral_entropy(np.abs(rep))
        return rep.astype(np.float64), float(ent)

    def fit(self, human_ref_texts, machine_ref_texts):
        self.human_ref_features=[self._feat(t) for t in tqdm(human_ref_texts,desc=f'{self.name} human refs',leave=False)]
        self.machine_ref_features=[self._feat(t) for t in tqdm(machine_ref_texts,desc=f'{self.name} machine refs',leave=False)]
        self.human_entropy_mean = safe_mean([e for _,e in self.human_ref_features])
        self.human_entropy_std = safe_std([e for _,e in self.human_ref_features])

    def _norm(self, feat):
        rep, ent = feat
        if self.cfg.use_relent:
            ent = (ent - self.human_entropy_mean) / self.human_entropy_std
        return rep, float(ent)

    def score_text(self, text):
        feat=self._feat(text)
        rep, ent=self._norm(feat)
        if not self.cfg.use_kernel:
            return float(-ent if self.cfg.use_relent else -feat[1])
        hs=[]; ms=[]
        for r in self.human_ref_features:
            rr,re=self._norm(r)
            d=float(np.sum((rep-rr)**2)) + (0.25*float((ent-re)**2) if self.cfg.use_relent else 0.0)
            hs.append(math.exp(-d))
        for r in self.machine_ref_features:
            rr,re=self._norm(r)
            d=float(np.sum((rep-rr)**2)) + (0.25*float((ent-re)**2) if self.cfg.use_relent else 0.0)
            ms.append(math.exp(-d))
        return float(safe_mean(ms)-safe_mean(hs))


@dataclass
class EvalResult:
    auroc: float
    f1: float
    seconds_per_sample: float
    fpr: Optional[np.ndarray] = None
    tpr: Optional[np.ndarray] = None


def build_detector(name: str, scoring_model: str, observer_model: str, embed_model: str, device: Optional[str] = None) -> BaseDetector:
    if name == 'likelihood':
        return StatisticDetector('likelihood', get_cached_lm_scorer(scoring_model, device), 'likelihood')
    if name == 'entropy':
        return StatisticDetector('entropy', get_cached_lm_scorer(scoring_model, device), 'entropy')
    if name == 'logrank':
        return StatisticDetector('logrank', get_cached_lm_scorer(scoring_model, device), 'logrank')
    if name == 'DetectGPT':
        return DetectGPTDetector(get_cached_lm_scorer(scoring_model, device))
    if name == 'FastDetectGPT':
        return FastDetectGPTDetector(get_cached_lm_scorer(scoring_model, device))
    if name == 'Binoculars':
        return BinocularsDetector(get_cached_lm_scorer(observer_model, device), get_cached_lm_scorer(scoring_model, device))
    if name == 'NSGK(ours)':
        return NSGKDetector(embed_model_name=observer_model or embed_model, device=device)
    raise ValueError(name)


def build_table1_method_names() -> List[str]:
    return ['likelihood','entropy','logrank','DetectGPT','FastDetectGPT','Binoculars','NSGK(ours)']


def build_table2_method_names() -> List[str]:
    return ['likelihood','entropy','logrank','DetectGPT','FastDetectGPT','Binoculars','NSGK(ours)']


def build_ablation_specs() -> List[AblationConfig]:
    return [
        AblationConfig('SGK w/o Curvature', use_curvature=False, use_spectrum=True, use_kernel=True, use_lvn=False, use_relent=False),
        AblationConfig('SGK w/o Spectrum', use_curvature=True, use_spectrum=False, use_kernel=True, use_lvn=False, use_relent=False),
        AblationConfig('SGK w/o Kernel', use_curvature=True, use_spectrum=True, use_kernel=False, use_lvn=False, use_relent=False),
        AblationConfig('SGK', use_curvature=True, use_spectrum=True, use_kernel=True, use_lvn=False, use_relent=False),
        AblationConfig('SGK + LVN', use_curvature=True, use_spectrum=True, use_kernel=True, use_lvn=True, use_relent=False),
        AblationConfig('SGK + RelEnt', use_curvature=True, use_spectrum=True, use_kernel=True, use_lvn=False, use_relent=True),
        AblationConfig('NSGK(SGK + LVN + RelEnt)', use_curvature=True, use_spectrum=True, use_kernel=True, use_lvn=True, use_relent=True),
    ]


def evaluate_detector(detector: BaseDetector, human_ref: Sequence[str], machine_ref: Sequence[str], human_eval: Sequence[str], machine_eval: Sequence[str], human_calib: Sequence[str], machine_calib: Sequence[str], measure_time: bool = False, return_curve: bool = False) -> EvalResult:
    detector.fit(human_ref, machine_ref)
    detector.calibrate(human_calib, machine_calib)
    t0 = time.perf_counter()
    human_scores = detector.score_many(human_eval, desc=f'{detector.name} eval-human')
    machine_scores = detector.score_many(machine_eval, desc=f'{detector.name} eval-machine')
    dt = time.perf_counter() - t0
    labels = np.array([0] * len(human_scores) + [1] * len(machine_scores), dtype=np.int32)
    raw = np.array(human_scores + machine_scores, dtype=np.float64)
    signed = detector.sign * raw
    preds = (signed > detector.threshold).astype(np.int32)
    au = float(roc_auc_score(labels, signed))
    f1 = float(f1_score(labels, preds, zero_division=0))
    fpr = tpr = None
    if return_curve:
        fpr, tpr, _ = roc_curve(labels, signed)
    return EvalResult(auroc=au, f1=f1, seconds_per_sample=dt / max(1, len(labels)), fpr=fpr, tpr=tpr)


def _top_two(vals: Sequence[float]) -> Tuple[float,float]:
    uniq = sorted(set(float(v) for v in vals), reverse=True)
    if len(uniq)==1:
        return uniq[0], uniq[0]
    return uniq[0], uniq[1]


def build_table1_dataframe(results: Dict[str, Dict[str, Dict[str, float]]]) -> pd.DataFrame:
    rows=[]
    methods=list(results.keys())
    for m in methods:
        row={'Method':m}
        vals=[]
        for d in TABLE1_MACHINE_DATASET_ORDER:
            for mdl in TABLE1_MODEL_ORDER:
                col=f'{d} | {mdl}'
                row[col]=percent(results[m][d][mdl])
                vals.append(percent(results[m][d][mdl]))
        row['Avg.']=float(np.mean(vals))
        rows.append(row)
    return pd.DataFrame(rows)


def table1_dataframe_to_latex(df: pd.DataFrame, out_path: str | Path) -> None:
    ordered_cols=['XSum | Claude','XSum | Gemini','XSum | GPT4','WritingPrompts | Claude','WritingPrompts | Gemini','WritingPrompts | GPT4','ArXiv | Claude','ArXiv | Gemini','ArXiv | GPT4','Avg.']
    top={col:_top_two(df[col]) for col in ordered_cols}
    lines=[r'\begin{table*}[t]',r'\centering',r'\caption{\textbf{AUROC (\%) of detectors on human-written vs. AI-generated text across datasets and source LLMs.} Best results are bolded and second-best are underlined.}',r'\label{tab:main_auroc}',r'\setlength{\tabcolsep}{3mm}',r'\renewcommand{\arraystretch}{1.15}',r'\resizebox{1\linewidth}{!}{',r'\begin{tabular}{lcccccccccc}',r'\toprule',r'& \multicolumn{3}{c}{XSum} & \multicolumn{3}{c}{WritingPrompts} & \multicolumn{3}{c}{ArXiv} & \multirow{2}{*}{Avg.} \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',r'Method & Claude & Gemini & GPT4 & Claude & Gemini & GPT4 & Claude & Gemini & GPT4 & \\',r'\midrule']
    for _,row in df.iterrows():
        cells=[str(row['Method'])]
        for col in ordered_cols:
            v=float(row[col]); s=f'{v:.2f}'; best,second=top[col]
            if abs(v-best)<1e-9: s=rf'\textbf{{{s}}}'
            elif abs(v-second)<1e-9: s=rf'\underline{{{s}}}'
            cells.append(s)
        lines.append(' & '.join(cells)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'}',r'\end{table*}']
    Path(out_path).write_text('\n'.join(lines), encoding='utf-8')


def build_table2_dataframe(results_by_dataset: Dict[str, Dict[str, Dict[str, float]]]) -> pd.DataFrame:
    methods=list(next(iter(results_by_dataset.values())).keys())
    rows=[]
    for m in methods:
        row={'Method':m}
        aurocs=[]; f1s=[]
        for ds, block in results_by_dataset.items():
            au=percent(block[m]['AUROC']); f1=percent(block[m]['F1'])
            row[f'{ds} AUROC']=au; row[f'{ds} F1']=f1
            aurocs.append(au); f1s.append(f1)
        row['Avg. AUROC']=float(np.mean(aurocs)); row['Avg. F1']=float(np.mean(f1s))
        rows.append(row)
    return pd.DataFrame(rows)


def table2_to_latex(df: pd.DataFrame, out_path: str | Path) -> None:
    datasets=list(TABLE2_BENCHMARKS.keys())
    cols=[]
    for ds in datasets:
        cols += [f'{ds} AUROC', f'{ds} F1']
    cols += ['Avg. AUROC','Avg. F1']
    top={col:_top_two(df[col]) for col in cols}
    lines=[r'\begin{table*}[t]',r'\centering',r'\caption{\textbf{Detection performance on public benchmark datasets.} Each dataset reports AUROC and F1 separately. Best results are bolded and second-best are underlined.}',r'\label{tab:public_benchmarks}',r'\setlength{\tabcolsep}{3mm}',r'\renewcommand{\arraystretch}{1.12}',r'\resizebox{1\linewidth}{!}{',r'\begin{tabular}{l' + 'c' * len(cols) + '}',r'\toprule']
    header1=['Method']+[rf'\multicolumn{{2}}{{c}}{{{ds}}}' for ds in datasets]+[r'\multicolumn{2}{c}{Avg.}']
    lines.append(' & '.join(header1)+r' \\')
    cm=[]; start=2
    for _ in datasets+[None]:
        cm.append(rf'\cmidrule(lr){{{start}-{start+1}}}')
        start += 2
    lines.append(''.join(cm))
    header2=['Method']+['AUROC','F1']* (len(datasets)+1)
    lines.append(' & '.join(header2)+r' \\')
    lines.append(r'\midrule')
    for _,row in df.iterrows():
        cells=[str(row['Method'])]
        for col in cols:
            v=float(row[col]); s=f'{v:.2f}'; best,second=top[col]
            if abs(v-best)<1e-9: s=rf'\textbf{{{s}}}'
            elif abs(v-second)<1e-9: s=rf'\underline{{{s}}}'
            cells.append(s)
        lines.append(' & '.join(cells)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'}',r'\end{table*}']
    Path(out_path).write_text('\n'.join(lines), encoding='utf-8')


def build_ablation_dataframe(results: Dict[str, Dict[str, Dict[str, float]]]) -> pd.DataFrame:
    order=[cfg.name for cfg in build_ablation_specs()]
    rows=[]
    for m in order:
        row={'Method':m}; vals=[]
        for d in TABLE1_MACHINE_DATASET_ORDER:
            for mdl in TABLE1_MODEL_ORDER:
                col=f'{d} | {mdl}'
                row[col]=percent(results[m][d][mdl]); vals.append(percent(results[m][d][mdl]))
        row['Avg.']=float(np.mean(vals)); rows.append(row)
    return pd.DataFrame(rows)


def ablation_dataframe_to_latex(df: pd.DataFrame, out_path: str | Path) -> None:
    ordered_cols=['XSum | Claude','XSum | Gemini','XSum | GPT4','WritingPrompts | Claude','WritingPrompts | Gemini','WritingPrompts | GPT4','ArXiv | Claude','ArXiv | Gemini','ArXiv | GPT4','Avg.']
    top={col:_top_two(df[col]) for col in ordered_cols}
    lines=[r'\begin{table*}[t]',r'\centering',r'\caption{\textbf{Ablation study of SGK normalization and architecture choices.} Best results are bolded and second-best are underlined.}',r'\label{tab:ablation_nsgk}',r'\setlength{\tabcolsep}{3mm}',r'\renewcommand{\arraystretch}{1.15}',r'\resizebox{1\linewidth}{!}{',r'\begin{tabular}{lcccccccccc}',r'\toprule',r'& \multicolumn{3}{c}{XSum} & \multicolumn{3}{c}{WritingPrompts} & \multicolumn{3}{c}{ArXiv} & \multirow{2}{*}{Avg.} \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',r'Method & Claude & Gemini & GPT4 & Claude & Gemini & GPT4 & Claude & Gemini & GPT4 & \\',r'\midrule']
    for _,row in df.iterrows():
        cells=[str(row['Method'])]
        for col in ordered_cols:
            v=float(row[col]); s=f'{v:.2f}'; best,second=top[col]
            if abs(v-best)<1e-9: s=rf'\textbf{{{s}}}'
            elif abs(v-second)<1e-9: s=rf'\underline{{{s}}}'
            cells.append(s)
        lines.append(' & '.join(cells)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'}',r'\end{table*}']
    Path(out_path).write_text('\n'.join(lines), encoding='utf-8')


def plot_time_grid(time_grid: Dict[str, Dict[str, float]], nrows: int, ncols: int, row_labels: Sequence[str], col_labels: Sequence[str], out_path: str | Path, figsize=(18, 12)) -> None:
    fig, axs = plt.subplots(nrows, ncols, figsize=figsize)
    axs = np.array(axs).reshape(nrows, ncols)
    method_names = list(next(iter(time_grid.values())).keys())
    for idx, key in enumerate(time_grid.keys()):
        ax = axs[idx // ncols, idx % ncols]
        vals = [time_grid[key][m] for m in method_names]
        bars = ax.bar(range(len(method_names)), vals, color=[_COLORS[i % len(_COLORS)] for i in range(len(method_names))], edgecolor='black')
        for i, b in enumerate(bars):
            b.set_hatch(HATCHES[i % len(HATCHES)])
        ax.set_xticks(range(len(method_names)))
        ax.set_xticklabels(method_names, rotation=45, ha='right', fontsize=8)
        ax.set_title(key, fontsize=10)
        ax.set_ylabel('sec/sample')
    for j in range(len(time_grid), nrows * ncols):
        axs[j // ncols, j % ncols].axis('off')
    plt.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    fig.savefig(out_path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_attack_roc_grid(roc_curves: Dict[str, Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, float]]]], out_path: str | Path, method_order: Sequence[str]) -> None:
    fig, axs = plt.subplots(3, 4, figsize=(18, 12))
    for i, model_name in enumerate(ATTACK_MODEL_DISPLAY):
        for j, attack_name in enumerate(ATTACK_TYPES.keys()):
            ax = axs[i, j]
            for k, method in enumerate(method_order):
                fpr, tpr, auc = roc_curves[model_name][attack_name][method]
                ax.plot(fpr, tpr, label=f'{method} ({auc:.2f})', color=_COLORS[k % len(_COLORS)], linewidth=1.8)
            ax.plot([0,1],[0,1],'k--',linewidth=0.8)
            ax.set_title(f'{model_name} | {attack_name}')
            ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
            ax.legend(fontsize=7)
    plt.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    fig.savefig(out_path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_length_curves(results: Dict[str, Dict[int, Dict[str, float]]], out_path: str | Path, method_order: Sequence[str]) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    for i, model_name in enumerate(ATTACK_MODEL_DISPLAY):
        ax = axs[i]
        for k, method in enumerate(method_order):
            xs = sorted(results[model_name].keys())
            ys = [results[model_name][x][method] for x in xs]
            ax.plot(xs, ys, marker='o', label=method, color=_COLORS[k % len(_COLORS)])
        ax.set_title(model_name)
        ax.set_xlabel('Target token length')
        ax.set_ylabel('AUROC (%)')
        ax.legend(fontsize=8)
    plt.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    fig.savefig(out_path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)