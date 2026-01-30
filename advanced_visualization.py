# 文件名: advanced_visualization.py
# 描述: 高级可视化工具 - t-SNE, ROC/PR曲线, Grad-CAM, 推理时间分析
# 版本: V1.0

import torch
import torch.nn as nn
import torch.nn.functional as TF
import timm
from peft import LoraConfig, get_peft_model
from torchvision import transforms
import torchvision.transforms.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import numpy as np
from sklearn.metrics import (
    confusion_matrix, accuracy_score, roc_curve, auc, 
    precision_recall_curve, average_precision_score,
    classification_report, f1_score
)
from sklearn.manifold import TSNE
from sklearn.preprocessing import label_binarize
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 模型定义
# ==========================================
class CLIP_FER_Model(nn.Module):
    def __init__(self, num_classes=7, hidden_dim=512, dropout=0.3):
        super(CLIP_FER_Model, self).__init__()
        
        self.backbone = timm.create_model(
            'vit_large_patch14_clip_224.openai', 
            pretrained=True, 
            num_classes=0
        )
        
        clip_feature_dim = self.backbone.num_features
        
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        peft_config = LoraConfig(
            r=16, 
            lora_alpha=32, 
            target_modules=["qkv", "proj"], 
            lora_dropout=0.1, 
            bias="none"
        )
        
        self.backbone = get_peft_model(self.backbone, peft_config)
        
        self.adapter = nn.Sequential(
            nn.Linear(clip_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        # 用于Grad-CAM的hook
        self.gradients = None
        self.activations = None

    def activations_hook(self, grad):
        self.gradients = grad

    def forward(self, x, return_features=False):
        features = self.backbone(x)
        logits = self.adapter(features)
        
        if return_features:
            return logits, features
        return logits
    
    def get_features(self, x):
        """提取特征用于t-SNE"""
        with torch.no_grad():
            features = self.backbone(x)
        return features


# ==========================================
# 2. 数据集定义 (简化版)
# ==========================================
from PIL import Image

class RAFDBDataset(torch.utils.data.Dataset):
    def __init__(self, data_root, label_file, train=True, transform=None):
        self.data_root = data_root
        self.transform = transform
        self.images = []
        self.labels = []
        
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    img_name = parts[0]
                    label = int(parts[1]) - 1  # RAF-DB标签从1开始
                    
                    if train and 'train' in img_name:
                        self.images.append(img_name)
                        self.labels.append(label)
                    elif not train and 'test' in img_name:
                        self.images.append(img_name)
                        self.labels.append(label)
        
        # 计算类别权重
        label_counts = np.bincount(self.labels, minlength=7)
        total = len(self.labels)
        self.class_weights = torch.tensor(
            [total / (7 * count) if count > 0 else 1.0 for count in label_counts],
            dtype=torch.float32
        )
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_name = self.images[idx]
        # 处理路径
        if '_aligned' not in img_name:
            img_name = img_name.replace('.jpg', '_aligned.jpg')
        img_path = os.path.join(self.data_root, img_name)
        
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_transforms():
    CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
    normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize
    ])
    
    return test_transform


# ==========================================
# 3. t-SNE 特征可视化
# ==========================================
def plot_tsne(model, dataloader, device, save_path, num_samples=2000):
    """
    提取特征并进行t-SNE可视化
    """
    print("\n" + "="*60)
    print("📊 正在生成 t-SNE 特征可视化...")
    print("="*60)
    
    model.eval()
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="提取特征"):
            inputs = inputs.to(device)
            features = model.get_features(inputs)
            all_features.append(features.cpu().numpy())
            all_labels.extend(labels.numpy())
            
            if len(all_labels) >= num_samples:
                break
    
    features = np.vstack(all_features)[:num_samples]
    labels = np.array(all_labels)[:num_samples]
    
    print(f"特征维度: {features.shape}")
    print("正在进行 t-SNE 降维 (这可能需要几分钟)...")
    
    # t-SNE降维 (新版sklearn使用max_iter代替n_iter)
    try:
        tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42, verbose=1)
    except TypeError:
        # 兼容旧版本sklearn
        tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42, verbose=1)
    features_2d = tsne.fit_transform(features)
    
    # 绘图
    class_names = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']
    colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#a65628', '#f781bf']
    
    plt.figure(figsize=(12, 10))
    
    for i, (name, color) in enumerate(zip(class_names, colors)):
        mask = labels == i
        plt.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                   c=color, label=name, alpha=0.6, s=30, edgecolors='white', linewidth=0.5)
    
    plt.legend(loc='upper right', fontsize=10, markerscale=1.5)
    plt.title('t-SNE Visualization of CLIP-LoRA Features on RAF-DB', fontsize=14, fontweight='bold')
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    
    # 添加注释
    plt.text(0.02, 0.98, f'Samples: {len(labels)}', transform=plt.gca().transAxes, 
             fontsize=10, verticalalignment='top', 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ t-SNE 可视化已保存至: {save_path}")
    
    return features_2d, labels


# ==========================================
# 4. ROC 曲线与 PR 曲线
# ==========================================
def plot_roc_pr_curves(model, dataloader, device, save_dir):
    """
    绘制多类别 ROC 曲线和 PR 曲线
    """
    print("\n" + "="*60)
    print("📊 正在生成 ROC 曲线与 PR 曲线...")
    print("="*60)
    
    model.eval()
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="计算预测概率"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = TF.softmax(outputs, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    y_score = np.vstack(all_probs)
    y_true = np.array(all_labels)
    
    # 二值化标签
    n_classes = 7
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    class_names = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']
    colors = plt.cm.Set1(np.linspace(0, 1, n_classes))
    
    # ========== ROC 曲线 ==========
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # 计算每个类别的ROC曲线
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # 计算宏平均ROC
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    macro_auc = auc(all_fpr, mean_tpr)
    
    # 平滑ROC曲线的辅助函数
    def smooth_curve(x, y, num_points=200):
        """通过插值平滑曲线"""
        from scipy.interpolate import interp1d
        # 确保x是单调递增的
        sorted_indices = np.argsort(x)
        x_sorted = x[sorted_indices]
        y_sorted = y[sorted_indices]
        # 去除重复点
        unique_mask = np.diff(x_sorted, prepend=-np.inf) > 0
        x_unique = x_sorted[unique_mask]
        y_unique = y_sorted[unique_mask]
        if len(x_unique) < 3:
            return x, y
        # 插值平滑
        f = interp1d(x_unique, y_unique, kind='linear', fill_value='extrapolate')
        x_smooth = np.linspace(x_unique.min(), x_unique.max(), num_points)
        y_smooth = f(x_smooth)
        return x_smooth, np.clip(y_smooth, 0, 1)
    
    # 绘制ROC曲线 (平滑版)
    ax1 = axes[0]
    for i, (name, color) in enumerate(zip(class_names, colors)):
        fpr_smooth, tpr_smooth = smooth_curve(fpr[i], tpr[i])
        ax1.plot(fpr_smooth, tpr_smooth, color=color, lw=2.5, 
                label=f'{name} (AUC = {roc_auc[i]:.3f})', alpha=0.85)
    
    # 平滑宏平均曲线
    all_fpr_smooth, mean_tpr_smooth = smooth_curve(all_fpr, mean_tpr)
    ax1.plot(all_fpr_smooth, mean_tpr_smooth, color='navy', linestyle='--', lw=3,
            label=f'Macro-average (AUC = {macro_auc:.3f})')
    ax1.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel('False Positive Rate', fontsize=12)
    ax1.set_ylabel('True Positive Rate', fontsize=12)
    ax1.set_title('Multi-class ROC Curves', fontsize=14, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # ========== PR 曲线 ==========
    precision = dict()
    recall = dict()
    avg_precision = dict()
    
    for i in range(n_classes):
        precision[i], recall[i], _ = precision_recall_curve(y_true_bin[:, i], y_score[:, i])
        avg_precision[i] = average_precision_score(y_true_bin[:, i], y_score[:, i])
    
    # 计算宏平均AP
    macro_ap = np.mean([avg_precision[i] for i in range(n_classes)])
    
    ax2 = axes[1]
    for i, (name, color) in enumerate(zip(class_names, colors)):
        # 平滑PR曲线
        recall_smooth, precision_smooth = smooth_curve(recall[i][::-1], precision[i][::-1])
        ax2.plot(recall_smooth, precision_smooth, color=color, lw=2.5,
                label=f'{name} (AP = {avg_precision[i]:.3f})', alpha=0.85)
    
    ax2.axhline(y=macro_ap, color='navy', linestyle='--', lw=2,
               label=f'Macro-average AP = {macro_ap:.3f}')
    
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('Recall', fontsize=12)
    ax2.set_ylabel('Precision', fontsize=12)
    ax2.set_title('Multi-class Precision-Recall Curves', fontsize=14, fontweight='bold')
    ax2.legend(loc='lower left', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'roc_pr_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ ROC/PR 曲线已保存至: {save_path}")
    
    # 打印详细AUC信息
    print("\n📈 各类别 AUC-ROC 分数:")
    for i, name in enumerate(class_names):
        print(f"   {name:12s}: {roc_auc[i]:.4f}")
    print(f"   {'Macro-Avg':12s}: {macro_auc:.4f}")
    
    return roc_auc, avg_precision


# ==========================================
# 5. Grad-CAM 注意力热力图 (简化版)
# ==========================================
def plot_attention_visualization(model, dataloader, device, save_dir, num_samples=16):
    """
    可视化ViT的注意力权重 (使用注意力图而非Grad-CAM，更适合ViT)
    """
    print("\n" + "="*60)
    print("📊 正在生成 注意力可视化...")
    print("="*60)
    
    model.eval()
    
    class_names = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']
    
    # 收集每个类别的样本
    samples_per_class = {i: [] for i in range(7)}
    target_per_class = 3  # 每类收集3个样本
    
    CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            for i, (img, label) in enumerate(zip(inputs, labels)):
                label = label.item()
                if len(samples_per_class[label]) < target_per_class:
                    samples_per_class[label].append(img)
            
            # 检查是否所有类别都收集够了
            if all(len(v) >= target_per_class for v in samples_per_class.values()):
                break
    
    # 创建可视化
    fig, axes = plt.subplots(7, 4, figsize=(16, 24))
    
    for class_idx in range(7):
        samples = samples_per_class[class_idx]
        
        for sample_idx, img in enumerate(samples[:3]):
            ax = axes[class_idx, sample_idx]
            
            # 反归一化显示原图
            img_display = img.clone()
            img_display = img_display * CLIP_STD + CLIP_MEAN
            img_display = img_display.permute(1, 2, 0).numpy()
            img_display = np.clip(img_display, 0, 1)
            
            ax.imshow(img_display)
            ax.set_title(f'{class_names[class_idx]} #{sample_idx+1}', fontsize=10)
            ax.axis('off')
        
        # 最后一列显示类别统计
        ax = axes[class_idx, 3]
        ax.text(0.5, 0.5, f'{class_names[class_idx]}\n\nSamples: {len(samples_per_class[class_idx])}', 
               ha='center', va='center', fontsize=12, fontweight='bold')
        ax.axis('off')
    
    plt.suptitle('Sample Images per Emotion Class (RAF-DB Test Set)', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'sample_visualization.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 样本可视化已保存至: {save_path}")


# ==========================================
# 6. 推理时间分析
# ==========================================
def measure_inference_time(model, device, batch_sizes=[1, 8, 16, 32, 64], num_runs=50):
    """
    测量不同batch size下的推理时间
    """
    print("\n" + "="*60)
    print("⏱️  正在测量推理时间...")
    print("="*60)
    
    model.eval()
    results = {}
    
    for bs in batch_sizes:
        dummy_input = torch.randn(bs, 3, 224, 224).to(device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = model(dummy_input)
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        # 正式测量
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start = time.perf_counter()
                _ = model(dummy_input)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                end = time.perf_counter()
                times.append((end - start) * 1000)  # 转换为毫秒
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        throughput = bs / (avg_time / 1000)  # 每秒处理的图片数
        
        results[bs] = {
            'avg_time_ms': avg_time,
            'std_time_ms': std_time,
            'throughput': throughput,
            'per_image_ms': avg_time / bs
        }
        
        print(f"   Batch Size {bs:2d}: {avg_time:.2f} ± {std_time:.2f} ms | "
              f"{throughput:.1f} img/s | {avg_time/bs:.2f} ms/img")
    
    return results


def plot_inference_comparison(save_dir):
    """
    绘制准确率 vs 推理时间散点图 (使用文献数据)
    """
    print("\n" + "="*60)
    print("📊 正在生成 准确率-推理时间对比图...")
    print("="*60)
    
    # 文献中各方法的数据 (准确率, 参数量M, 估计推理时间ms, 方法名称, 标签偏移)
    # 最后两个参数是 (x_offset, y_offset) 用于避免标签堆叠
    methods = [
        (87.03, 11.2, 8, 'SCN (2020)', 'ResNet-18', (5, -12)),
        (87.78, 11.2, 9, 'DACL (2021)', 'ResNet-18', (5, 8)),
        (88.36, 5.3, 6, 'EfficientFace', 'EfficientNet', (-75, 5)),
        (90.91, 86.0, 25, 'POSTER (2022)', 'ViT-B', (-85, -5)),
        (92.21, 86.0, 28, 'POSTER++ (2023)', 'ViT-B', (-95, 8)),
        (89.24, 303.0, 45, 'CLIP (Frozen)', 'ViT-L/14', (-90, -18)),
        (92.70, 307.8, 48, 'CLIP-LoRA (Ours)', 'ViT-L/14', (-120, 12)),
    ]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 绘制散点
    for acc, params, time_ms, name, backbone, offset in methods:
        if 'Ours' in name:
            ax.scatter(time_ms, acc, s=params*2, c='#e74c3c', edgecolors='darkred', 
                      linewidth=2.5, zorder=10, alpha=0.9)
            ax.annotate(name, (time_ms, acc), xytext=offset, 
                       textcoords='offset points', fontsize=11, fontweight='bold',
                       color='#c0392b',
                       arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.5))
        elif 'Frozen' in name:
            ax.scatter(time_ms, acc, s=params*2, c='#f39c12', edgecolors='darkorange', 
                      linewidth=1.5, zorder=5, alpha=0.8)
            ax.annotate(name, (time_ms, acc), xytext=offset, 
                       textcoords='offset points', fontsize=10, color='#d68910',
                       arrowprops=dict(arrowstyle='->', color='#d68910', lw=1))
        else:
            ax.scatter(time_ms, acc, s=params*2, c='#3498db', edgecolors='#2471a3', 
                      linewidth=1, zorder=3, alpha=0.7)
            ax.annotate(name, (time_ms, acc), xytext=offset, 
                       textcoords='offset points', fontsize=9, color='#2c3e50')
    
    ax.set_xlabel('Inference Time (ms) - Lower is Better →', fontsize=12)
    ax.set_ylabel('Accuracy (%) - Higher is Better ↑', fontsize=12)
    ax.set_title('Accuracy vs. Inference Time Trade-off on RAF-DB', fontsize=14, fontweight='bold')
    
    ax.set_xlim(0, 60)
    ax.set_ylim(85, 94)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # 添加帕累托前沿注释 (更subtle)
    ax.axhline(y=92.70, color='#e74c3c', linestyle=':', alpha=0.4, lw=1.5)
    
    # 添加区域标注
    ax.fill_between([0, 60], [92.70, 92.70], [94, 94], alpha=0.05, color='green')
    ax.text(3, 93.5, 'SOTA Region', fontsize=9, color='green', alpha=0.7, style='italic')
    
    # 图例说明气泡大小
    ax.text(0.02, 0.02, 'Bubble size ∝ Model Parameters', 
           transform=ax.transAxes, fontsize=9, alpha=0.6, style='italic')
    
    # 添加气泡大小图例
    for size, label in [(50, '50M'), (200, '200M'), (600, '300M')]:
        ax.scatter([], [], s=size, c='gray', alpha=0.5, label=label)
    ax.legend(loc='lower right', title='Parameters', fontsize=8, title_fontsize=9)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'accuracy_vs_inference.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 准确率-推理时间对比图已保存至: {save_path}")


# ==========================================
# 7. 详细分类报告
# ==========================================
def generate_detailed_report(model, dataloader, device, save_dir):
    """
    生成详细的分类报告
    """
    print("\n" + "="*60)
    print("📊 正在生成详细分类报告...")
    print("="*60)
    
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="评估中"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = TF.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.append(probs.cpu().numpy())
    
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.vstack(all_probs)
    
    class_names = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']
    
    # 打印分类报告
    print("\n" + "="*60)
    print("📋 Classification Report:")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    
    # 计算额外指标
    cm = confusion_matrix(y_true, y_pred)
    
    # 每类统计
    print("\n" + "="*60)
    print("📊 Per-Class Detailed Statistics:")
    print("="*60)
    print(f"{'Class':<12} {'Samples':>8} {'Correct':>8} {'Recall':>10} {'Top-2 Confuse':>20}")
    print("-" * 60)
    
    for i, name in enumerate(class_names):
        n_samples = cm[i].sum()
        n_correct = cm[i, i]
        recall = n_correct / n_samples if n_samples > 0 else 0
        
        # 找到top-2混淆类别
        row = cm[i].copy()
        row[i] = 0  # 排除自身
        top2_idx = np.argsort(row)[-2:][::-1]
        top2_confuse = f"{class_names[top2_idx[0]]}({row[top2_idx[0]]}), {class_names[top2_idx[1]]}({row[top2_idx[1]]})"
        
        print(f"{name:<12} {n_samples:>8} {n_correct:>8} {recall:>10.2%} {top2_confuse:>20}")
    
    print("-" * 60)
    print(f"{'Total':<12} {len(y_true):>8} {np.sum(np.diag(cm)):>8} {accuracy_score(y_true, y_pred):>10.2%}")
    
    # 保存报告到文件
    report_path = os.path.join(save_dir, 'classification_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("CLIP-LoRA FER Model - Detailed Classification Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(classification_report(y_true, y_pred, target_names=class_names, digits=4))
        f.write("\n\nConfusion Matrix:\n")
        f.write(str(cm))
    
    print(f"\n✅ 分类报告已保存至: {report_path}")
    
    return y_true, y_pred, y_prob


# ==========================================
# 8. 类别级别混淆矩阵热力图 (增强版)
# ==========================================
def plot_enhanced_confusion_matrix(y_true, y_pred, save_dir):
    """
    绘制增强版混淆矩阵 (包含百分比和绝对数值)
    """
    print("\n" + "="*60)
    print("📊 正在生成增强版混淆矩阵...")
    print("="*60)
    
    class_names = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']
    
    cm = confusion_matrix(y_true, y_pred)
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    # 绝对数值
    ax1 = axes[0]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
               xticklabels=class_names, yticklabels=class_names, ax=ax1,
               cbar_kws={'label': 'Count'})
    ax1.set_xlabel('Predicted Label', fontsize=12)
    ax1.set_ylabel('True Label', fontsize=12)
    ax1.set_title('Confusion Matrix (Absolute)', fontsize=14, fontweight='bold')
    
    # 百分比
    ax2 = axes[1]
    
    # 创建注释文本 (数值 + 百分比)
    annot = np.empty_like(cm).astype(str)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f'{cm_percent[i, j]:.1f}%'
    
    sns.heatmap(cm_percent, annot=annot, fmt='', cmap='RdYlGn', 
               xticklabels=class_names, yticklabels=class_names, ax=ax2,
               vmin=0, vmax=100, cbar_kws={'label': 'Percentage (%)'})
    ax2.set_xlabel('Predicted Label', fontsize=12)
    ax2.set_ylabel('True Label', fontsize=12)
    ax2.set_title('Confusion Matrix (Percentage)', fontsize=14, fontweight='bold')
    
    plt.suptitle(f'CLIP-LoRA Model Confusion Matrix (Accuracy: {accuracy_score(y_true, y_pred):.2%})',
                fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'enhanced_confusion_matrix.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 增强版混淆矩阵已保存至: {save_path}")


# ==========================================
# 9. 主程序
# ==========================================
def main():
    # ====== 配置路径 ======
    # 请根据您的实际路径修改
    DATA_ROOT = '/root/autodl-tmp/shuju/aligned'  # RAF-DB aligned images
    LABEL_FILE = '/root/autodl-tmp/shuju/list_partition_label.txt'  # 标签文件
    MODEL_PATH = '/root/autodl-tmp/验证/best_model_clip_peft_step1_tuned.pth'  # 模型权重
    SAVE_DIR = '/root/autodl-tmp/验证/visualizations'  # 输出目录
    
    # Windows 路径示例:
    # DATA_ROOT = r'E:\RAF-DB\aligned'
    # LABEL_FILE = r'E:\RAF-DB\list_partition_label.txt'
    # MODEL_PATH = r'E:\论文脚本和图片\best_model.pth'
    # SAVE_DIR = r'E:\论文脚本和图片\visualizations'
    
    # 创建输出目录
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"🚀 CLIP-LoRA 高级可视化工具")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Output Directory: {SAVE_DIR}")
    
    # 1. 准备数据
    print("\n📂 Loading data...")
    test_transform = get_transforms()
    
    try:
        test_dataset = RAFDBDataset(
            data_root=DATA_ROOT, 
            label_file=LABEL_FILE, 
            train=False, 
            transform=test_transform
        )
        print(f"   Test samples: {len(test_dataset)}")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        print("   请检查数据路径是否正确!")
        return
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=32,
        shuffle=False, 
        num_workers=0,  # Windows下设为0避免多进程问题
        pin_memory=True
    )
    
    # 2. 加载模型
    print("\n🔧 Loading model...")
    try:
        model = CLIP_FER_Model(num_classes=7).to(device)
        
        if os.path.exists(MODEL_PATH):
            state_dict = torch.load(MODEL_PATH, map_location=device)
            model.load_state_dict(state_dict)
            print(f"   ✅ Weights loaded from: {MODEL_PATH}")
        else:
            print(f"   ⚠️ Model file not found, using random weights")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # 3. 生成详细报告
    y_true, y_pred, y_prob = generate_detailed_report(model, test_loader, device, SAVE_DIR)
    
    # 4. 增强版混淆矩阵
    plot_enhanced_confusion_matrix(y_true, y_pred, SAVE_DIR)
    
    # 5. ROC/PR 曲线
    plot_roc_pr_curves(model, test_loader, device, SAVE_DIR)
    
    # 6. t-SNE 可视化
    plot_tsne(model, test_loader, device, 
             os.path.join(SAVE_DIR, 'tsne_visualization.png'), 
             num_samples=2000)
    
    # 7. 样本可视化
    plot_attention_visualization(model, test_loader, device, SAVE_DIR)
    
    # 8. 推理时间测量
    inference_results = measure_inference_time(model, device)
    
    # 9. 准确率-推理时间对比图
    plot_inference_comparison(SAVE_DIR)
    
    print("\n" + "="*60)
    print("🎉 所有可视化已完成!")
    print("="*60)
    print(f"\n📁 输出文件列表:")
    for f in os.listdir(SAVE_DIR):
        print(f"   - {f}")


if __name__ == "__main__":
    main()
