from __future__ import annotations
import json
import os
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# 确保在导入transformers前设置内存配置
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# 忽略特定警告
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")

# 导入需要的模块
from detector_interface import NSGKDetector, load_human_json, load_machine_json

# 设置路径
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / 'outputs'
HUMAN_FILE = BASE_DIR / 'Data' / 'DetectRL' / 'DetectRL_multidomain_human_test.json'
MACHINE_FILE = BASE_DIR / 'Data' / 'DetectRL' / 'DetectRL_multidomain_machine_test.json'

# 确保输出目录存在
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 要测试的embedding模型（包含本地路径配置）
EMBEDDING_MODELS = [
    "compositional-bert-large-uncased",  # 本地路径: /home/lihe/models/compositional-bert-large-uncased
    "gpt2-xl",
    "llama-7b-hf",
    "opt-1.3b",
    "t5-v1_1-xxl",
    "chinese-roberta-wwm-ext"
]

# 默认 embedding 模型存放目录（NSGKDetector 期望的是“本地路径”）
MODELS_DIR = Path(os.environ.get("NSGK_MODELS_DIR", "/home/lihe/models"))

# 设置参数
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE}")

def clean_cuda_cache():
    """清理CUDA缓存，释放显存"""
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    print(f"Cleaned CUDA cache. Memory used: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

def evaluate_model(model_name: str) -> Dict[str, float]:
    """评估特定embedding模型，处理模型路径问题"""
    print(f"\n{'='*50}")
    print(f"Evaluating embedding model: {model_name}")
    print(f"{'='*50}")
    
    # 为compositional-bert-large-uncased设置本地路径
    if model_name == "compositional-bert-large-uncased":
        model_path = str(MODELS_DIR / model_name)
    else:
        candidate_path = MODELS_DIR / model_name
        # 只有当本地目录存在时才传入路径；否则退回模型名（让下游自己报错/处理）
        model_path = str(candidate_path) if candidate_path.exists() else model_name
    
    try:
        # 初始化检测器
        detector = NSGKDetector(
            embed_model_name=model_path,
            device=DEVICE,
            min_sentences=4,
            max_spectrum_bins=64,
            kernel_sigma=1.0,
            local_window=2,
            feature_alpha=0.25,
            kernel_type='rbf'
        )
        
        # 加载数据
        human_texts = load_human_json(HUMAN_FILE)
        machine_texts = load_machine_json(MACHINE_FILE)
        
        # 确保数据不为空
        if not human_texts:
            raise ValueError("Human texts are empty")
        if not machine_texts:
            raise ValueError("Machine texts are empty")
        
        # 清理显存
        clean_cuda_cache()
        
        # 训练检测器
        print("Fitting detector...")
        start_time = time.time()
        detector.fit(human_texts, machine_texts)
        fit_time = time.time() - start_time
        print(f"Detector fitted in {fit_time:.2f} seconds")
        
        # 评估
        print("Evaluating...")
        start_time = time.time()
        eval_result = detector.evaluate(human_texts, machine_texts)
        eval_time = time.time() - start_time
        print(f"Evaluation completed in {eval_time:.2f} seconds")
        
        # 清理显存
        clean_cuda_cache()
        
        return {
            'model_name': model_name,
            'AUROC': eval_result['AUROC'],
            'F1': eval_result['F1'],
            'fit_time': fit_time,
            'eval_time': eval_time
        }
    
    except Exception as e:
        print(f"Error evaluating model {model_name}: {str(e)}")
        print("Skipping this model and proceeding to next.")
        return None

def save_results(results: List[Dict[str, float]]):
    """保存结果到JSON和CSV文件，处理空结果情况"""
    if not results:
        print("No valid results to save. Skipping file creation.")
        return
    
    # 转换为DataFrame
    df = pd.DataFrame(results)
    
    # 保存JSON
    json_path = OUTPUT_DIR / 'embedding_results.json'
    with open(json_path, 'w') as f:
        json.dump(df.to_dict(orient='records'), f, indent=2)
    
    # 保存CSV
    csv_path = OUTPUT_DIR / 'embedding_results.csv'
    df.to_csv(csv_path, index=False)
    
    print(f"\nResults saved to:")
    print(f"- JSON: {json_path}")
    print(f"- CSV: {csv_path}")
    
    # 生成LaTeX表格
    if not df.empty:
        latex_table = generate_latex_table(df)
        latex_path = OUTPUT_DIR / 'embedding_results.tex'
        with open(latex_path, 'w') as f:
            f.write(latex_table)
        print(f"- LaTeX: {latex_path}")
    else:
        print("No results to generate LaTeX table.")

def generate_latex_table(df: pd.DataFrame) -> str:
    """生成LaTeX表格格式的字符串"""
    # 排序
    df = df.sort_values('AUROC', ascending=False)
    
    # 创建LaTeX表格
    latex_table = r"""
\begin{table}[ht]
\centering
\caption{Performance comparison of different embedding models}
\begin{tabular}{lcc}
\toprule
Embedding Model & AUROC & F1 \\
\midrule
"""

    # 添加行，效果最好的加粗，次优的用下划线
    auroc_series = df['AUROC'].dropna().astype(float)
    best_auroc = auroc_series.max() if not auroc_series.empty else None

    # 只有 1 个唯一 AUROC 时没有“次优”，避免 IndexError
    unique_auroc = sorted(auroc_series.unique(), reverse=True)
    second_best_auroc = unique_auroc[1] if len(unique_auroc) >= 2 else None

    for _, row in df.iterrows():
        model_name = row['model_name']
        auroc = row['AUROC']
        f1 = row['F1']
        
        auroc_str = f"\\textbf{{{auroc:.4f}}}" if (best_auroc is not None and auroc == best_auroc) else f"{auroc:.4f}"
        f1_str = f"\\underline{{{f1:.4f}}}" if (second_best_auroc is not None and auroc == second_best_auroc) else f"{f1:.4f}"
        
        # 格式化模型名称
        if model_name == 'compositional-bert-large-uncased':
            model_name = 'Compositional-BERT'
        elif model_name == 'gpt2-xl':
            model_name = 'GPT-2 XL'
        elif model_name == 'llama-7b-hf':
            model_name = 'LLaMA-7B'
        elif model_name == 'opt-1.3b':
            model_name = 'OPT-1.3B'
        elif model_name == 't5-v1_1-xxl':
            model_name = 'T5-XL'
        elif model_name == 'chinese-roberta-wwm-ext':
            model_name = 'Chinese-RoBERTa'
        
        latex_table += f"{model_name} & {auroc_str} & {f1_str} \\\\\n"

    latex_table += r"""
\bottomrule
\end{tabular}
\label{tab:embedding_models}
\end{table}
"""
    return latex_table

def main():
    """主函数，运行所有模型评估"""
    results = []
    
    try:
        for model_name in EMBEDDING_MODELS:
            try:
                # 评估模型
                result = evaluate_model(model_name)
                
                # 仅当结果有效时才添加
                if result is not None:
                    results.append(result)
                
                # 保存当前结果
                save_results(results)
                
                print(f"\n{model_name} evaluation completed successfully.")
                print(f"Current results: {result}")
                
                # 确保显存清理
                clean_cuda_cache()
                
            except Exception as e:
                print(f"Unexpected error with model {model_name}: {str(e)}")
                # 保存当前结果，避免丢失
                save_results(results)
                # 继续下一个模型
                continue
    
    finally:
        # 确保最终结果被保存
        save_results(results)
        print("\nAll evaluations completed. Results saved to outputs directory.")

if __name__ == "__main__":
    main()