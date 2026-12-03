from __future__ import annotations
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# 需要导入的模块
from detector_interface import NSGKDetector, load_human_json, load_machine_json

# 设置路径
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / 'outputs'
HUMAN_FILE = BASE_DIR / 'Data' / 'DetectRL' / 'DetectRL_multidomain_human_test.json'
MACHINE_FILE = BASE_DIR / 'Data' / 'DetectRL' / 'DetectRL_multidomain_machine_test.json'

# 确保输出目录存在
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 设置参数
EMBED_MODEL = os.environ.get(
    'NSGK_EMBED_MODEL', '/home/lihe/models/compositional-bert-large-uncased')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 要测试的local_window值（从2开始，选择连续整数）
LOCAL_WINDOWS = [2, 3, 4, 5, 6, 7]

# 加载数据
human_texts = load_human_json(HUMAN_FILE)
machine_texts = load_machine_json(MACHINE_FILE)

# 确保数据不为空
if not human_texts:
    raise ValueError("Human texts are empty")
if not machine_texts:
    raise ValueError("Machine texts are empty")

# 评估函数
def evaluate_detector(local_window: int) -> Dict[str, float]:
    detector = NSGKDetector(
        embed_model_name=EMBED_MODEL,
        device=DEVICE,
        min_sentences=4,
        max_spectrum_bins=64,
        kernel_sigma=1.0,
        local_window=local_window,
        feature_alpha=0.25,
        kernel_type='rbf'
    )
    
    # 使用全部数据进行fit
    detector.fit(human_texts, machine_texts)
    
    # 评估
    results = detector.evaluate(
        human_eval_texts=human_texts,
        machine_eval_texts=machine_texts
    )
    
    return {
        'local_window': local_window,
        'AUROC': results['AUROC'],
        'F1': results['F1']
    }

# 运行所有local_window值
results = []
for lw in LOCAL_WINDOWS:
    print(f"Running with local_window={lw}")
    start_time = time.time()
    result = evaluate_detector(lw)
    elapsed = time.time() - start_time
    print(f"Finished local_window={lw} in {elapsed:.2f} seconds")
    results.append(result)

# 转换为DataFrame
df = pd.DataFrame(results)
df = df.sort_values('AUROC', ascending=False)

# 保存为JSON
json_path = OUTPUT_DIR / 'window_results.json'
with open(json_path, 'w') as f:
    json.dump(df.to_dict(orient='records'), f, indent=2)

# 保存为CSV
csv_path = OUTPUT_DIR / 'window_results.csv'
df.to_csv(csv_path, index=False)

# 生成LaTeX表格
latex_table = r"""
\begin{table}[ht]
\centering
\caption{Effect of local window size on NSGK detector performance}
\begin{tabular}{lcc}
\toprule
Local Window Size & AUROC & F1 \\
\midrule
"""

# 添加行，效果最好的加粗，次优的用下划线
best_auroc = df['AUROC'].max()
second_best_auroc = sorted(df['AUROC'].unique(), reverse=True)[1]

for _, row in df.iterrows():
    lw = row['local_window']
    auroc = row['AUROC']
    f1 = row['F1']
    
    auroc_str = f"\\textbf{{{auroc:.4f}}}" if auroc == best_auroc else f"{auroc:.4f}"
    f1_str = f"\\underline{{{f1:.4f}}}" if auroc == second_best_auroc else f"{f1:.4f}"
    
    latex_table += f"{lw} & {auroc_str} & {f1_str} \\\\\n"

latex_table += r"""
\bottomrule
\end{tabular}
\label{tab:window_size}
\end{table}
"""

# 保存LaTeX
latex_path = OUTPUT_DIR / 'window_results.tex'
with open(latex_path, 'w') as f:
    f.write(latex_table)

print("Results saved to:")
print(f"- JSON: {json_path}")
print(f"- CSV: {csv_path}")
print(f"- LaTeX: {latex_path}")