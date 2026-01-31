# 文件名: extract_metrics_for_paper.py
# 描述: 提取模型评估的详细数值指标，用于论文撰写
# 输出: CSV/Excel 格式的数据表格

import torch
import torch.nn as nn
import torch.nn.functional as TF
import timm
from peft import LoraConfig, get_peft_model
from torchvision import transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, accuracy_score, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    classification_report, f1_score, precision_score, recall_score,
    balanced_accuracy_score, cohen_kappa_score, matthews_corrcoef
)
from sklearn.preprocessing import label_binarize
import os
import time
import json
import warnings
warnings.filterwarnings('ignore')

from PIL import Image


# ==========================================
# 1. 模型定义 (与原脚本相同)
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

    def forward(self, x):
        features = self.backbone(x)
        logits = self.adapter(features)
        return logits
    
    def get_features(self, x):
        with torch.no_grad():
            features = self.backbone(x)
        return features


# ==========================================
# 2. 数据集定义
# ==========================================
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
                    label = int(parts[1]) - 1
                    
                    if train and 'train' in img_name:
                        self.images.append(img_name)
                        self.labels.append(label)
                    elif not train and 'test' in img_name:
                        self.images.append(img_name)
                        self.labels.append(label)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_name = self.images[idx]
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
# 3. 核心指标提取函数
# ==========================================
def extract_all_metrics(model, dataloader, device):
    """
    提取所有评估指标
    """
    print("\n" + "="*70)
    print("📊 正在提取所有评估指标...")
    print("="*70)
    
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="模型推理中"):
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
    
    return y_true, y_pred, y_prob


def calculate_per_class_metrics(y_true, y_pred, y_prob, class_names):
    """
    计算每个类别的详细指标
    """
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    metrics = []
    
    for i, name in enumerate(class_names):
        # 基础指标
        class_mask = y_true == i
        n_samples = class_mask.sum()
        n_correct = ((y_true == i) & (y_pred == i)).sum()
        
        # Precision, Recall, F1 (针对该类别)
        tp = ((y_pred == i) & (y_true == i)).sum()
        fp = ((y_pred == i) & (y_true != i)).sum()
        fn = ((y_pred != i) & (y_true == i)).sum()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        # AUC-ROC
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        auc_roc = auc(fpr, tpr)
        
        # AP (Average Precision)
        ap = average_precision_score(y_true_bin[:, i], y_prob[:, i])
        
        # Specificity (特异性)
        tn = ((y_pred != i) & (y_true != i)).sum()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        metrics.append({
            'Class': name,
            'Samples': int(n_samples),
            'Correct': int(n_correct),
            'Precision': round(precision, 4),
            'Recall': round(recall, 4),
            'F1-Score': round(f1, 4),
            'Specificity': round(specificity, 4),
            'AUC-ROC': round(auc_roc, 4),
            'AP': round(ap, 4),
            'TP': int(tp),
            'FP': int(fp),
            'FN': int(fn),
            'TN': int(tn)
        })
    
    return pd.DataFrame(metrics)


def calculate_overall_metrics(y_true, y_pred, y_prob, class_names):
    """
    计算整体指标
    """
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    # 基础指标
    accuracy = accuracy_score(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    
    # Macro/Micro/Weighted 指标
    precision_macro = precision_score(y_true, y_pred, average='macro')
    precision_micro = precision_score(y_true, y_pred, average='micro')
    precision_weighted = precision_score(y_true, y_pred, average='weighted')
    
    recall_macro = recall_score(y_true, y_pred, average='macro')
    recall_micro = recall_score(y_true, y_pred, average='micro')
    recall_weighted = recall_score(y_true, y_pred, average='weighted')
    
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_micro = f1_score(y_true, y_pred, average='micro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')
    
    # Cohen's Kappa 和 MCC
    kappa = cohen_kappa_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    
    # Macro AUC
    auc_scores = []
    ap_scores = []
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        auc_scores.append(auc(fpr, tpr))
        ap_scores.append(average_precision_score(y_true_bin[:, i], y_prob[:, i]))
    
    macro_auc = np.mean(auc_scores)
    macro_ap = np.mean(ap_scores)
    
    overall = {
        'Metric': [
            'Accuracy', 'Balanced Accuracy',
            'Precision (Macro)', 'Precision (Micro)', 'Precision (Weighted)',
            'Recall (Macro)', 'Recall (Micro)', 'Recall (Weighted)',
            'F1-Score (Macro)', 'F1-Score (Micro)', 'F1-Score (Weighted)',
            "Cohen's Kappa", 'Matthews Corr. Coef. (MCC)',
            'Macro AUC-ROC', 'Macro Average Precision'
        ],
        'Value': [
            round(accuracy, 4), round(balanced_acc, 4),
            round(precision_macro, 4), round(precision_micro, 4), round(precision_weighted, 4),
            round(recall_macro, 4), round(recall_micro, 4), round(recall_weighted, 4),
            round(f1_macro, 4), round(f1_micro, 4), round(f1_weighted, 4),
            round(kappa, 4), round(mcc, 4),
            round(macro_auc, 4), round(macro_ap, 4)
        ],
        'Percentage': [
            f"{accuracy*100:.2f}%", f"{balanced_acc*100:.2f}%",
            f"{precision_macro*100:.2f}%", f"{precision_micro*100:.2f}%", f"{precision_weighted*100:.2f}%",
            f"{recall_macro*100:.2f}%", f"{recall_micro*100:.2f}%", f"{recall_weighted*100:.2f}%",
            f"{f1_macro*100:.2f}%", f"{f1_micro*100:.2f}%", f"{f1_weighted*100:.2f}%",
            f"{kappa*100:.2f}%", f"{mcc*100:.2f}%",
            f"{macro_auc*100:.2f}%", f"{macro_ap*100:.2f}%"
        ]
    }
    
    return pd.DataFrame(overall)


def calculate_roc_data(y_true, y_prob, class_names):
    """
    提取ROC曲线的详细数据点
    """
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    roc_data = []
    
    for i, name in enumerate(class_names):
        fpr, tpr, thresholds = roc_curve(y_true_bin[:, i], y_prob[:, i])
        auc_score = auc(fpr, tpr)
        
        # 采样关键点 (每隔一定间隔取点，保留首尾)
        n_points = len(fpr)
        if n_points > 50:
            indices = np.linspace(0, n_points-1, 50, dtype=int)
        else:
            indices = range(n_points)
        
        for idx in indices:
            roc_data.append({
                'Class': name,
                'FPR': round(fpr[idx], 4),
                'TPR': round(tpr[idx], 4),
                'Threshold': round(thresholds[idx], 4) if thresholds[idx] < 1e10 else 'inf',
                'AUC': round(auc_score, 4)
            })
    
    return pd.DataFrame(roc_data)


def calculate_pr_data(y_true, y_prob, class_names):
    """
    提取PR曲线的详细数据点
    """
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    pr_data = []
    
    for i, name in enumerate(class_names):
        precision, recall, thresholds = precision_recall_curve(y_true_bin[:, i], y_prob[:, i])
        ap_score = average_precision_score(y_true_bin[:, i], y_prob[:, i])
        
        # 采样关键点
        n_points = len(precision)
        if n_points > 50:
            indices = np.linspace(0, n_points-1, 50, dtype=int)
        else:
            indices = range(n_points)
        
        for idx in indices:
            threshold = thresholds[idx] if idx < len(thresholds) else 1.0
            pr_data.append({
                'Class': name,
                'Precision': round(precision[idx], 4),
                'Recall': round(recall[idx], 4),
                'Threshold': round(threshold, 4),
                'AP': round(ap_score, 4)
            })
    
    return pd.DataFrame(pr_data)


def calculate_confusion_matrix_data(y_true, y_pred, class_names):
    """
    提取混淆矩阵数据
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # 创建DataFrame格式
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_percent_df = pd.DataFrame(
        np.round(cm_percent, 2), 
        index=class_names, 
        columns=class_names
    )
    
    # 展开格式 (方便某些论文表格)
    cm_flat = []
    for i, true_class in enumerate(class_names):
        for j, pred_class in enumerate(class_names):
            cm_flat.append({
                'True Class': true_class,
                'Predicted Class': pred_class,
                'Count': int(cm[i, j]),
                'Percentage': round(cm_percent[i, j], 2)
            })
    
    return cm_df, cm_percent_df, pd.DataFrame(cm_flat)


def measure_inference_time_detailed(model, device, batch_sizes=[1, 8, 16, 32, 64], num_runs=50):
    """
    详细的推理时间测量
    """
    print("\n⏱️  测量推理时间...")
    
    model.eval()
    results = []
    
    for bs in batch_sizes:
        dummy_input = torch.randn(bs, 3, 224, 224).to(device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = model(dummy_input)
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        # 测量
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start = time.perf_counter()
                _ = model(dummy_input)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                end = time.perf_counter()
                times.append((end - start) * 1000)
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        min_time = np.min(times)
        max_time = np.max(times)
        throughput = bs / (avg_time / 1000)
        
        results.append({
            'Batch Size': bs,
            'Avg Time (ms)': round(avg_time, 2),
            'Std Time (ms)': round(std_time, 2),
            'Min Time (ms)': round(min_time, 2),
            'Max Time (ms)': round(max_time, 2),
            'Per Image (ms)': round(avg_time / bs, 2),
            'Throughput (img/s)': round(throughput, 1)
        })
    
    return pd.DataFrame(results)


def calculate_class_distribution(y_true, class_names):
    """
    计算类别分布
    """
    counts = np.bincount(y_true, minlength=len(class_names))
    total = len(y_true)
    
    dist_data = []
    for i, name in enumerate(class_names):
        dist_data.append({
            'Class': name,
            'Count': int(counts[i]),
            'Percentage': round(counts[i] / total * 100, 2),
            'Imbalance Ratio': round(counts[i] / counts.min(), 2)
        })
    
    return pd.DataFrame(dist_data)


# ==========================================
# 4. 保存函数
# ==========================================
def save_all_metrics(save_dir, per_class_df, overall_df, roc_df, pr_df, 
                     cm_df, cm_percent_df, cm_flat_df, inference_df, dist_df):
    """
    保存所有指标到文件
    """
    print("\n💾 保存指标数据...")
    
    # 1. 保存为Excel (多个Sheet)
    excel_path = os.path.join(save_dir, 'paper_metrics.xlsx')
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        per_class_df.to_excel(writer, sheet_name='Per-Class Metrics', index=False)
        overall_df.to_excel(writer, sheet_name='Overall Metrics', index=False)
        cm_df.to_excel(writer, sheet_name='Confusion Matrix')
        cm_percent_df.to_excel(writer, sheet_name='Confusion Matrix (%)')
        cm_flat_df.to_excel(writer, sheet_name='Confusion Matrix Flat', index=False)
        roc_df.to_excel(writer, sheet_name='ROC Curve Data', index=False)
        pr_df.to_excel(writer, sheet_name='PR Curve Data', index=False)
        inference_df.to_excel(writer, sheet_name='Inference Time', index=False)
        dist_df.to_excel(writer, sheet_name='Class Distribution', index=False)
    print(f"   ✅ Excel: {excel_path}")
    
    # 2. 保存为CSV (分别保存)
    csv_dir = os.path.join(save_dir, 'csv_data')
    os.makedirs(csv_dir, exist_ok=True)
    
    per_class_df.to_csv(os.path.join(csv_dir, 'per_class_metrics.csv'), index=False)
    overall_df.to_csv(os.path.join(csv_dir, 'overall_metrics.csv'), index=False)
    cm_df.to_csv(os.path.join(csv_dir, 'confusion_matrix.csv'))
    cm_percent_df.to_csv(os.path.join(csv_dir, 'confusion_matrix_percent.csv'))
    cm_flat_df.to_csv(os.path.join(csv_dir, 'confusion_matrix_flat.csv'), index=False)
    roc_df.to_csv(os.path.join(csv_dir, 'roc_curve_data.csv'), index=False)
    pr_df.to_csv(os.path.join(csv_dir, 'pr_curve_data.csv'), index=False)
    inference_df.to_csv(os.path.join(csv_dir, 'inference_time.csv'), index=False)
    dist_df.to_csv(os.path.join(csv_dir, 'class_distribution.csv'), index=False)
    print(f"   ✅ CSV files: {csv_dir}")
    
    # 3. 保存为LaTeX表格 (方便直接插入论文)
    latex_dir = os.path.join(save_dir, 'latex_tables')
    os.makedirs(latex_dir, exist_ok=True)
    
    # Per-class metrics LaTeX
    latex_per_class = per_class_df[['Class', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC', 'AP']].to_latex(
        index=False, 
        float_format="%.4f",
        caption="Per-class Performance Metrics on RAF-DB Test Set",
        label="tab:per_class_metrics"
    )
    with open(os.path.join(latex_dir, 'per_class_metrics.tex'), 'w') as f:
        f.write(latex_per_class)
    
    # Overall metrics LaTeX
    latex_overall = overall_df.to_latex(
        index=False,
        caption="Overall Performance Metrics",
        label="tab:overall_metrics"
    )
    with open(os.path.join(latex_dir, 'overall_metrics.tex'), 'w') as f:
        f.write(latex_overall)
    
    # Confusion matrix LaTeX
    latex_cm = cm_df.to_latex(
        float_format="%d",
        caption="Confusion Matrix (Absolute Values)",
        label="tab:confusion_matrix"
    )
    with open(os.path.join(latex_dir, 'confusion_matrix.tex'), 'w') as f:
        f.write(latex_cm)
    
    print(f"   ✅ LaTeX tables: {latex_dir}")
    
    # 4. 保存为JSON (程序化访问)
    json_path = os.path.join(save_dir, 'metrics_summary.json')
    summary = {
        'per_class': per_class_df.to_dict('records'),
        'overall': overall_df.to_dict('records'),
        'inference': inference_df.to_dict('records'),
        'class_distribution': dist_df.to_dict('records')
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"   ✅ JSON: {json_path}")


def print_summary(per_class_df, overall_df):
    """
    打印摘要信息
    """
    print("\n" + "="*70)
    print("📋 论文关键数据摘要")
    print("="*70)
    
    print("\n【表1: 每类别性能指标】")
    print("-"*70)
    summary_cols = ['Class', 'Samples', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
    print(per_class_df[summary_cols].to_string(index=False))
    
    print("\n【表2: 整体性能指标】")
    print("-"*70)
    key_metrics = overall_df[overall_df['Metric'].isin([
        'Accuracy', 'Balanced Accuracy', 
        'F1-Score (Macro)', 'F1-Score (Weighted)',
        'Macro AUC-ROC', "Cohen's Kappa"
    ])]
    print(key_metrics.to_string(index=False))
    
    print("\n" + "="*70)
    print("📝 论文可直接引用的文本:")
    print("="*70)
    
    acc = overall_df[overall_df['Metric'] == 'Accuracy']['Value'].values[0]
    f1_macro = overall_df[overall_df['Metric'] == 'F1-Score (Macro)']['Value'].values[0]
    auc_macro = overall_df[overall_df['Metric'] == 'Macro AUC-ROC']['Value'].values[0]
    
    print(f"""
Our CLIP-LoRA model achieves an overall accuracy of {acc*100:.2f}% on the 
RAF-DB test set. The macro-averaged F1-score is {f1_macro*100:.2f}%, and 
the macro-averaged AUC-ROC is {auc_macro*100:.2f}%.

Per-class analysis shows that:
""")
    
    for _, row in per_class_df.iterrows():
        print(f"- {row['Class']}: Precision={row['Precision']:.4f}, "
              f"Recall={row['Recall']:.4f}, F1={row['F1-Score']:.4f}")


# ==========================================
# 5. 主程序
# ==========================================
def main():
    # ====== 配置路径 ======
    # Linux (AutoDL) 路径:
    DATA_ROOT = '/root/autodl-tmp/shuju/aligned'
    LABEL_FILE = '/root/autodl-tmp/shuju/list_partition_label.txt'
    MODEL_PATH = '/root/autodl-tmp/验证/best_model_clip_peft_step1_tuned.pth'
    SAVE_DIR = '/root/autodl-tmp/验证/paper_data'
    
    # Windows 路径示例 (取消注释并修改):
    # DATA_ROOT = r'E:\RAF-DB\aligned'
    # LABEL_FILE = r'E:\RAF-DB\list_partition_label.txt'
    # MODEL_PATH = r'E:\论文脚本和图片\best_model.pth'
    # SAVE_DIR = r'E:\论文脚本和图片\paper_data'
    
    CLASS_NAMES = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']
    
    # 创建输出目录
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("\n" + "="*70)
    print("📊 CLIP-LoRA 论文数据提取工具")
    print("="*70)
    print(f"Device: {device}")
    print(f"Output Directory: {SAVE_DIR}")
    
    # 1. 加载数据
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
        num_workers=0,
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
    
    # 3. 提取预测结果
    y_true, y_pred, y_prob = extract_all_metrics(model, test_loader, device)
    
    # 4. 计算各类指标
    print("\n📈 计算评估指标...")
    
    per_class_df = calculate_per_class_metrics(y_true, y_pred, y_prob, CLASS_NAMES)
    overall_df = calculate_overall_metrics(y_true, y_pred, y_prob, CLASS_NAMES)
    roc_df = calculate_roc_data(y_true, y_prob, CLASS_NAMES)
    pr_df = calculate_pr_data(y_true, y_prob, CLASS_NAMES)
    cm_df, cm_percent_df, cm_flat_df = calculate_confusion_matrix_data(y_true, y_pred, CLASS_NAMES)
    dist_df = calculate_class_distribution(y_true, CLASS_NAMES)
    
    # 5. 测量推理时间
    inference_df = measure_inference_time_detailed(model, device)
    
    # 6. 保存所有数据
    save_all_metrics(
        SAVE_DIR, per_class_df, overall_df, roc_df, pr_df,
        cm_df, cm_percent_df, cm_flat_df, inference_df, dist_df
    )
    
    # 7. 打印摘要
    print_summary(per_class_df, overall_df)
    
    print("\n" + "="*70)
    print("🎉 数据提取完成!")
    print("="*70)
    print(f"\n📁 输出文件:")
    print(f"   - paper_metrics.xlsx     (Excel多Sheet格式)")
    print(f"   - csv_data/              (CSV格式，分文件)")
    print(f"   - latex_tables/          (LaTeX表格，可直接插入论文)")
    print(f"   - metrics_summary.json   (JSON格式，程序化访问)")


if __name__ == "__main__":
    main()
