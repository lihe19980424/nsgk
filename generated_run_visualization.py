import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from matplotlib.gridspec import GridSpec
from tqdm import tqdm

# 从你现有的接口中导入所需的类和函数
from detector_interface import (
    NSGKDetector,
    DEFAULT_EMBED_MODEL,
    load_benchmark_adapter,
    OUTPUT_DIR,
    DETECTRL_DIR,
    M4_DIR,
    REALDET_DIR,
    COLLECTED_DIR
)

def extract_real_features(human_texts, machine_texts, device=None):
    """
    调用 NSGKDetector 的内部方法，提取真实的曲率、频谱和熵。
    """
    print(f"Loading NSGKDetector and Embedding Model: {DEFAULT_EMBED_MODEL} ...")
    det = NSGKDetector(embed_model_name=DEFAULT_EMBED_MODEL, device=device)
    embedder = det._load_embedder()

    def process_texts(texts, desc):
        all_curvatures = []
        all_spectra = []
        all_entropies = []
        
        for text in tqdm(texts, desc=desc):
            # 复用 NSGKDetector._extract 的底层逻辑，以便获取中间变量 curv
            from detector_interface import clean_text, simple_sentence_split, spectral_entropy
            from scipy.fft import rfft
            
            cleaned_text = clean_text(text) or '[EMPTY]'
            sents = simple_sentence_split(cleaned_text)
            sents = det._expand_short(sents) if len(sents) < det.min_sentences else sents
            
            # 1. 提取 Embedding
            emb = embedder.encode(sents)
            
            # 2. 计算并归一化曲率
            curv = det._lvn(det._curvature(emb))
            all_curvatures.extend(curv.tolist()) # 收集用于画直方图的所有曲率点
            
            # 3. 计算频谱与熵
            curv_mean_sub = curv - np.mean(curv)
            spec = np.abs(rfft(curv_mean_sub))
            spec = spec[1:] if spec.size > 1 else spec
            spec = det._resize(spec)
            spec = spec / (np.sum(spec) + 1e-12)
            ent = spectral_entropy(spec)
            
            all_spectra.append(spec.tolist())
            all_entropies.append(ent)
            
        return np.array(all_curvatures), np.array(all_spectra), np.array(all_entropies)

    print("Processing Human Texts...")
    h_curv, h_spec, h_ent = process_texts(human_texts, "Human")
    print("Processing Machine Texts...")
    m_curv, m_spec, m_ent = process_texts(machine_texts, "Machine")
    
    return h_curv, h_spec, h_ent, m_curv, m_spec, m_ent


def plot_real_data(h_curv, h_spec, h_ent, m_curv, m_spec, m_ent, output_path, dataset_name=None):
    """
    根据提取出的真实数组数据，绘制三联子图（终极排版优化版）。
    """
    print("\nGenerating visualization based on real data...")
    
    # 样式配置：增大字体，强化顶会质感
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 13,
        'axes.labelsize': 15,
        'axes.titlesize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'savefig.dpi': 300,
        'figure.autolayout': True  # 替代 tight_layout，优雅消除警告
    })

    color_human = '#1f77b4'
    color_llm = '#ff7f0e'

    fig = plt.figure(figsize=(20, 5.5))
    if dataset_name:
        fig.suptitle(
            f"Features Extracted on {dataset_name} Dataset",
            fontsize=18,
            fontweight='bold',
            y=1.05,
        )
    gs = GridSpec(1, 3, figure=fig, wspace=0.25)

    # ------------------------------------------
    # (a) 曲率分布直方图
    # ------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_title('(a) Normalized Curvature Distribution', fontweight='bold', pad=15)

    # 画直方图
    sns.histplot(h_curv, bins=40, color=color_human, label='Human Text',
                 kde=True, stat="density", element="step", fill=True, alpha=0.3, ax=ax_a)
    sns.histplot(m_curv, bins=40, color=color_llm, label='LLM-generated Text',
                 kde=True, stat="density", element="step", fill=True, alpha=0.5, ax=ax_a)

    ax_a.set_xlabel(r'Normalized Curvature ($\tilde{\kappa}_i$)', fontsize=14)
    ax_a.set_ylabel('Density', fontsize=14)
    
    # 【优化1：解决图例重叠】获取当前Y轴最大值，并向上扩展 25%
    ymin, ymax = ax_a.get_ylim()
    ax_a.set_ylim(0, ymax * 1.25) 
    
    p_min = np.percentile(np.concatenate([h_curv, m_curv]), 1)
    p_max = np.percentile(np.concatenate([h_curv, m_curv]), 99)
    ax_a.set_xlim(p_min, p_max)
    
    ax_a.legend(loc='upper right', frameon=False)
    ax_a.grid(axis='y', linestyle='--', alpha=0.4)

    # ------------------------------------------
    # (b) 曲率频谱对比
    # ------------------------------------------
    ax_b = fig.add_subplot(gs[1])
    ax_b.set_title('(b) Curvature Spectrum Profile', fontweight='bold', pad=15)

    num_bins = h_spec.shape[1]
    frequencies = np.arange(num_bins)
    
    h_spec_mean = np.mean(h_spec, axis=0)
    h_spec_std = np.std(h_spec, axis=0) * 0.15 
    m_spec_mean = np.mean(m_spec, axis=0)
    m_spec_std = np.std(m_spec, axis=0) * 0.15

    ax_b.plot(frequencies, h_spec_mean, color=color_human, label='Human', linewidth=2.5)
    ax_b.fill_between(frequencies, h_spec_mean - h_spec_std, h_spec_mean + h_spec_std, color=color_human, alpha=0.15)

    ax_b.plot(frequencies, m_spec_mean, color=color_llm, label='LLM', linewidth=2.5)
    ax_b.fill_between(frequencies, m_spec_mean - m_spec_std, m_spec_mean + m_spec_std, color=color_llm, alpha=0.25)

    ax_b.set_xlabel(r'Frequency ($\omega$)', fontsize=14)
    ax_b.set_ylabel(r'Normalized Energy $|\tilde{F}(\omega)|$', fontsize=14)
    ax_b.grid(axis='y', linestyle='--', alpha=0.4)
    ax_b.set_ylim(bottom=0)
    
    # 【优化2：更极致的X轴截断】绝大多数有效能量在 0~15 之间
    ax_b.set_xlim(0, 15) 
    # 强制 X 轴刻度为整数
    from matplotlib.ticker import MaxNLocator
    ax_b.xaxis.set_major_locator(MaxNLocator(integer=True))
    
    ax_b.legend(loc='upper right', frameon=False)

    # ------------------------------------------
    # (c) 频谱熵箱线图
    # ------------------------------------------
    ax_c = fig.add_subplot(gs[2])
    ax_c.set_title('(c) Spectral Entropy Comparison', fontweight='bold', pad=15)

    entropy_data = [h_ent, m_ent]
    entropy_labels = ['Human Text', 'LLM-generated Text']

    sns.boxplot(data=entropy_data, palette=[color_human, color_llm],
                width=0.35, ax=ax_c, showfliers=False,
                medianprops=dict(color="white", alpha=0.9, linewidth=1.5),
                boxprops=dict(alpha=0.7, edgecolor='black', linewidth=1.2))
    
    sns.stripplot(data=entropy_data, palette=['#104060', '#804000'],
                  size=2.5, jitter=0.25, ax=ax_c, alpha=0.3)

    # 【优化3：解决 ticklabels 警告】显式设定 ticks
    ax_c.set_xticks(range(len(entropy_labels)))
    ax_c.set_xticklabels(entropy_labels, fontsize=13)
    
    ax_c.set_ylabel(r'Spectral Entropy ($S$)', fontsize=14)
    ax_c.grid(axis='y', linestyle='--', alpha=0.4)
    
    min_ent = min(np.min(h_ent), np.min(m_ent))
    ax_c.set_ylim(bottom=max(0, min_ent - 0.2))

    # 使用 bbox_inches='tight' 保存，移除显式的 plt.tight_layout() 调用以消除警告
    plt.savefig(output_path, bbox_inches='tight')
    print(f"Plot successfully saved to: {output_path}")
    print(f"Also saving PDF version to: {output_path.with_suffix('.pdf')}")
    plt.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')


def main():
    # 1. 配置文件路径
    # dataset_name = 'DetectRL_multidomain'
    # human_path = DETECTRL_DIR / 'DetectRL_multidomain_human_test_multidomain.json'
    # machine_path = DETECTRL_DIR / 'DetectRL_multidomain_machine_test_multidomain.json'
    # dataset_name = 'DetectRL_multillm'
    # human_path = DETECTRL_DIR / 'DetectRL_multillm_human_test.json'
    # machine_path = DETECTRL_DIR / 'DetectRL_multillm_machine_test.json'
    # dataset_name = 'M4'
    # human_path = M4_DIR / 'M4_human_test.json'
    # machine_path = M4_DIR / 'M4_machine_test.json'
    # dataset_name = 'RealDet'
    # human_path = REALDET_DIR / 'RealDet_human_test.json'
    # machine_path = REALDET_DIR / 'RealDet_machine_test.json'
    # dataset_name = 'arxiv_GPT4'
    # human_path = COLLECTED_DIR / 'arxiv_human.json'
    # machine_path = COLLECTED_DIR / 'GPT4_machine_arxiv.json'
    # dataset_name = 'WritingPrompts_GPT4'
    # human_path = COLLECTED_DIR / 'wp_human.json'
    # machine_path = COLLECTED_DIR / 'GPT4_machine_wp.json'
    dataset_name = 'xsum_GPT4'
    human_path = COLLECTED_DIR / 'xsum_human.json'
    machine_path = COLLECTED_DIR / 'GPT4_machine_xsum.json'
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # data_save_path = OUTPUT_DIR / 'nsgk_real_visualization_data_multidomain.npz'
    # plot_save_path = OUTPUT_DIR / 'figure3_Curvature_Spectrum_Visualization_multidomain.png'
    # data_save_path = OUTPUT_DIR / 'nsgk_real_visualization_data_multillm.npz'
    # plot_save_path = OUTPUT_DIR / 'figure3_Curvature_Spectrum_Visualization_multillm.png'
    # data_save_path = OUTPUT_DIR / 'nsgk_real_visualization_data_M4.npz'
    # plot_save_path = OUTPUT_DIR / 'figure3_Curvature_Spectrum_Visualization_M4.png'
    # data_save_path = OUTPUT_DIR / 'nsgk_real_visualization_data_RealDet.npz'
    # plot_save_path = OUTPUT_DIR / 'figure3_Curvature_Spectrum_Visualization_RealDet.png'
    # data_save_path = OUTPUT_DIR / 'nsgk_real_visualization_data_arxiv_GPT4.npz'
    # plot_save_path = OUTPUT_DIR / 'figure3_Curvature_Spectrum_Visualization_arxiv_GPT4.png'
    # data_save_path = OUTPUT_DIR / 'nsgk_real_visualization_data_wp_GPT4.npz'
    # plot_save_path = OUTPUT_DIR / 'figure3_Curvature_Spectrum_Visualization_wp_GPT4.png'
    data_save_path = OUTPUT_DIR / 'nsgk_real_visualization_data_xsum_GPT4.npz'
    plot_save_path = OUTPUT_DIR / 'figure3_Curvature_Spectrum_Visualization_xsum_GPT4.png'
    
    # 2. 读取数据 (使用你封装的适配器)
    print("Loading datasets...")
    benchmark_data = load_benchmark_adapter(human_path, machine_path, max_per_dataset=None)
    human_texts = benchmark_data['human_texts']
    
    # 提取所有机器生成的文本
    machine_texts = []
    for model_texts in benchmark_data['machine_texts_by_model'].values():
        machine_texts.extend(model_texts)
        
    print(f"Loaded {len(human_texts)} human texts and {len(machine_texts)} machine texts.")

    # 3. 提取特征或加载已有特征
    if data_save_path.exists():
        print(f"Found existing real data at {data_save_path}, loading directly...")
        data = np.load(data_save_path)
        h_curv, h_spec, h_ent = data['h_curv'], data['h_spec'], data['h_ent']
        m_curv, m_spec, m_ent = data['m_curv'], data['m_spec'], data['m_ent']
    else:
        print("Extracting features using Local Text Embedder. This may take a while depending on GPU...")
        # 建议此处传递 'cuda' 以加速推理
        h_curv, h_spec, h_ent, m_curv, m_spec, m_ent = extract_real_features(human_texts, machine_texts, device='cuda')
        
        # 保存真实数据至 outputs 目录
        np.savez_compressed(
            data_save_path, 
            h_curv=h_curv, h_spec=h_spec, h_ent=h_ent, 
            m_curv=m_curv, m_spec=m_spec, m_ent=m_ent
        )
        print(f"Real data successfully extracted and saved to {data_save_path}")

    # 4. 绘图
    plot_real_data(h_curv, h_spec, h_ent, m_curv, m_spec, m_ent, plot_save_path, dataset_name=dataset_name)

if __name__ == '__main__':
    main()
