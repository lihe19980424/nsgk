import json
import matplotlib.pyplot as plt

# 设置绘图基础样式
plt.style.use('default')

def plot_claude_attacks(json_path):
    # 读取包含 FPR、TPR 和 AUROC 的 JSON 数据
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 我们只需要提取 Claude 3.7 Sonnet 模型的数据
    model = "Claude 3.7 Sonnet"
    attacks = ['Insertion', 'Deletion', 'Substitution', 'Paraphrase']

    # 创建 1行4列 的横向画布，比例建议设置为 20:5
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    for i, attack in enumerate(attacks):
        ax = axes[i]
        attack_data = data[model][attack]
        
        # 遍历所有基线模型并绘图
        for method, metrics in attack_data.items():
            fpr = metrics['fpr']
            tpr = metrics['tpr']
            auroc = metrics['auroc']
            
            # 突出显示提出的 NSGK(ours) 方法（加粗线条）
            if 'NSGK' in method:
                ax.plot(fpr, tpr, label=f"{method} ({auroc:.2f})", linewidth=2.5, zorder=10)
            else:
                ax.plot(fpr, tpr, label=f"{method} ({auroc:.2f})", linewidth=1.5, alpha=0.8)
        
        # 绘制黑色的 y=x 对角参考线
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, linewidth=1.2)
        
        # 设置标题、坐标轴和标签
        ax.set_title(f"{model} | {attack}", fontsize=14)
        ax.set_xlabel("FPR", fontsize=12)
        ax.set_ylabel("TPR", fontsize=12)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        
        # 设置图例在右下角
        ax.legend(loc="lower right", fontsize=9)
        # 添加辅助网格
        ax.grid(True, linestyle='--', alpha=0.4)

    # 自动调整子图间距
    plt.tight_layout()
    
    # 保存为 300 dpi 的高清图片供论文直接使用
    plt.savefig("claude_3.7_attacks_row.pdf", dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # 执行绘图函数
    plot_claude_attacks("attack_eval_results.json")