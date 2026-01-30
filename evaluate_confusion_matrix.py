
import torch
import torch.nn as nn
import timm
from peft import LoraConfig, get_peft_model
from torchvision import transforms
import torchvision.transforms.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
import os
import sys

# 设置工作目录，确保能导入 vvdataset
sys.path.append('/root/autodl-tmp/验证')
try:
    from vvdataset import RAFDBDataset
except ImportError:
    print("无法导入 vvdataset.py，请确保该文件在 /root/autodl-tmp/验证 目录下")
    exit(1)

# ==========================================
# 1. 模型定义 (来自 vvmodel_peft(1).py)
# ==========================================
class CLIP_FER_Model(nn.Module):
    """
    使用冻结的CLIP (ViT-L/14) 作为骨干网络，
    并训练一个 "LoRA 适配器" 和 "分类头适配器" 来进行情绪分类。
    """
    def __init__(self, num_classes=7, hidden_dim=512, dropout=0.3):
        super(CLIP_FER_Model, self).__init__()
        
        print("--- 正在加载 冻结的 CLIP ViT-L/14 骨干网络 (timm) ---")
        
        # 1. 加载 CLIP ViT-L/14
        self.backbone = timm.create_model(
            'vit_large_patch14_clip_224.openai', 
            pretrained=True, 
            num_classes=0  # 返回 (B, 768)
        )
        
        # 获取 CLIP 的输出维度
        clip_feature_dim = self.backbone.num_features # 768
        
        # 2. 冻结骨干网络的所有参数
        print(f"--- 冻结 {clip_feature_dim} 维的 CLIP 骨干网络参数 ---")
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # --- 核心改动 2: 配置 LoRA (PEFT) ---
        print("--- 正在配置 LoRA (PEFT) 适配器 ---")
        
        # 我们将在 ViT 的 Attention 块的 "qkv" 和 "proj" 层注入 LoRA
        peft_config = LoraConfig(
            r=16, 
            lora_alpha=32, 
            target_modules=["qkv", "proj"], 
            lora_dropout=0.1, 
            bias="none"
        )
        
        # 3. 将 LoRA 注入到 Backbone
        self.backbone = get_peft_model(self.backbone, peft_config)
        
        # 4. 构建可训练的 "分类头" 适配器
        print(f"--- 正在构建 可训练的 分类头 (Adapter) ---")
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

# ==========================================
# 2. 辅助函数 (来自 vv4train(2).py)
# ==========================================
def get_transforms():
    CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
    normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)

    # 只需要测试集的 transform
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize
    ])
    
    return None, test_transform

def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    print("开始 Standard 评估...")
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Evaluating (Standard)"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    return acc, cm

# ==========================================
# 3. 主程序
# ==========================================
def main():
    # 配置绝对路径
    DATA_ROOT = '/root/autodl-tmp/shuju/aligned'
    LABEL_FILE = '/root/autodl-tmp/shuju/list_partition_label.txt'
    MODEL_PATH = '/root/autodl-tmp/验证/best_model_clip_peft_step1_tuned.pth'
    OUTPUT_IMAGE = '/root/autodl-tmp/验证/confusion_matrix_evaluation.png'

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. 准备数据
    print("Loading data...")
    _, test_transform = get_transforms()
    
    if not os.path.exists(DATA_ROOT) or not os.path.exists(LABEL_FILE):
        print(f"Error: Data paths not found.\nCheck: {DATA_ROOT}\nCheck: {LABEL_FILE}")
        return

    test_dataset = RAFDBDataset(
        data_root=DATA_ROOT, 
        label_file=LABEL_FILE, 
        train=False, 
        transform=test_transform
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=32, # 这里的 batch_size 可以根据显存调整
        shuffle=False, 
        num_workers=4, 
        pin_memory=True
    )

    # 2. 加载模型结构
    print("\nLoading model structure...")
    model = CLIP_FER_Model(num_classes=7).to(device)
    
    # 3. 加载权重
    print(f"Loading weights from: {MODEL_PATH}")
    if os.path.exists(MODEL_PATH):
        try:
            # 使用 weights_only=True 更安全，如果报错可以去掉
            state_dict = torch.load(MODEL_PATH, map_location=device)
            model.load_state_dict(state_dict)
            print("Weights loaded successfully.")
        except Exception as e:
            print(f"Error loading weights: {e}")
            # 尝试不使用 weights_only 参数
            state_dict = torch.load(MODEL_PATH, map_location=device)
            model.load_state_dict(state_dict)
            print("Weights loaded successfully (retry).")
            
    else:
        print(f"Error: Model file not found at {MODEL_PATH}")
        return

    # 4. 评估 (Standard)
    acc, cm = evaluate(model, test_loader, device)
    print(f"\nFinal Test Accuracy (Standard): {acc:.4f}")

    # 5. 绘制并保存混淆矩阵
    class_names = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix (Test Standard - Acc: {acc:.2%})')
    
    plt.savefig(OUTPUT_IMAGE)
    print(f"Confusion matrix saved to: {OUTPUT_IMAGE}")

if __name__ == "__main__":
    main()
