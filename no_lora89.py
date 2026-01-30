# 文件名: train_exp3.py
# 描述: 实验 3 - "消融 LoRA"
# - [移除] LoRA (仅线性探测)
# - [保留] 高级增强 (TAW+RE)
# - [保留] Mixup/CutMix/LabelSmoothing
# - [保留] 加权损失
# - [修改] 优化器仅训练分类头

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
import os
import torchvision.transforms.functional as F  

# 1. 导入 "实验 3" 模型
try:
    from model_exp3 import CLIP_FER_Model 
except ImportError:
    print("\n" + "="*50)
    print("错误: 无法导入 'model_exp3.py'。")
    print("请确保 'model_exp3.py' (消融LoRA) 在同一目录下！")
    print("="*50 + "\n")
    exit(1)

from dataset import RAFDBDataset 
from torchvision import transforms

# 2. 保留 timm 的 Mixup/CutMix
from timm.data import Mixup

# --- 核心改动 1: 保留高级数据增强 ---
def get_transforms():
    CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
    normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)

    print("--- [实验 3] 使用高级数据增强 (TAW+RE) ---")
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.TrivialAugmentWide(), # <-- 保留
        transforms.ToTensor(),
        normalize,
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0, inplace=False) # <-- 保留
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize
    ])
    
    return train_transform, test_transform

# ... [WarmupCosineAnnealingLR 函数保持不变] ...
class WarmupCosineAnnealingLR(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_epochs, max_epochs, eta_min=0, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.eta_min = eta_min
        self.cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs - warmup_epochs, eta_min=eta_min
        )
        super(WarmupCosineAnnealingLR, self).__init__(optimizer, last_epoch)
    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            lr_scale = (self.last_epoch + 1) / self.warmup_epochs
            return [base_lr * lr_scale for base_lr in self.base_lrs]
        else:
            return self.cosine_scheduler.get_lr()
    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch
        if epoch < self.warmup_epochs:
            super().step(epoch)
        else:
            self.cosine_scheduler.step(epoch - self.warmup_epochs)

# --- 核心改动 2: 保留 Mixup (train_one_epoch) ---
def train_one_epoch(model, dataloader, criterion, optimizer, device, mixup_fn):
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    pbar = tqdm(dataloader, desc="Training (Exp3: No LoRA)")
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        
        original_labels = labels
        # <-- 保留 Mixup 调用 -->
        inputs, labels = mixup_fn(inputs, labels) 
        
        optimizer.zero_grad()
        outputs = model(inputs)
        # (criterion 现在使用 Mixup 后的 soft labels 和 加权损失)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        
        _, preds = torch.max(outputs, 1)
        # (准确率仍与原始标签比较)
        correct_predictions += torch.sum(preds == original_labels.data)
        total_samples += original_labels.size(0)
        
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        
    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions.double() / total_samples
    return epoch_loss, epoch_acc.item()

# ... [evaluate 和 evaluate_tta 函数保持不变] ...
def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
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

def evaluate_tta(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Evaluating (TTA)"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs_orig = model(inputs)
            inputs_flipped = F.hflip(inputs)
            outputs_flipped = model(inputs_flipped)
            outputs = (torch.softmax(outputs_orig, dim=1) + torch.softmax(outputs_flipped, dim=1)) / 2.0
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    return acc, cm

# --- Main 函数 (已更新为 "实验 3" 方案) ---
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading data with ADVANCED transforms...")
    train_transform, test_transform = get_transforms()
    
    train_dataset = RAFDBDataset(data_root=args.data_root, label_file=args.label_file, train=True, transform=train_transform)
    test_dataset = RAFDBDataset(data_root=args.data_root, label_file=args.label_file, train=False, transform=test_transform)
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, 
        num_workers=4, pin_memory=True, drop_last=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, 
        num_workers=4, pin_memory=True
    )

    print("\n--- [实验 3] 加载 '消融 LoRA' 模型 (Linear Probing) ---")
    model = CLIP_FER_Model(num_classes=7).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal Parameters: {total_params}")
    print(f"Trainable Parameters (Head ONLY): {trainable_params}")
    print(f"Trainable %: {100 * trainable_params / total_params:.4f}%\n")

    # --- 核心改动 3: 保留 Mixup ---
    print("--- [实验 3] Setting up Mixup (Reduced Strength: alpha=0.5, prob=0.8, LS=0.1) ---")
    mixup_fn = Mixup(
        mixup_alpha=0.5,    # <-- 保留
        cutmix_alpha=0.5,   # <-- 保留
        prob=0.8,           # <-- 保留
        switch_prob=0.5,
        mode='batch',
        label_smoothing=0.1, # <-- 保留
        num_classes=7
    )
    
    # --- 核心改动 4: 保留加权损失 ---
    print("--- [实验 3] 使用加权 CrossEntropyLoss ---")
    class_weights = train_dataset.class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights) # <-- 保留
    
    # --- 核心改动 5: 优化器仅训练 Adapter ---
    print(f"Setting up optimizer for Head (Linear Probing):")
    print(f"  - Head (Adapter): LR={args.lr_head}, WD={args.wd_head}")

    # (移除 param_groups)
    optimizer = optim.AdamW(
        model.adapter.parameters(), # <-- 关键: 只优化 adapter
        lr=args.lr_head, 
        weight_decay=args.wd_head
    ) 
    
    scheduler = WarmupCosineAnnealingLR(optimizer, warmup_epochs=args.warmup_epochs, max_epochs=args.epochs)

    best_acc = 0.0
    epochs_no_improve = 0
    # (新保存路径)
    best_model_path = 'best_model_clip_exp3_no_lora.pth' 
    
    print(f"--- 训练开始 (Backbone: 100% Frozen, Head: MLP, Aug: Advanced+Mixup) ---")
    
    for epoch in range(args.epochs):
        # --- 核心改动 6: 更新 LR 日志 ---
        lr_head = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{args.epochs} | LR (Head): {lr_head:.1e}")
        print("-" * 20)
        
        # (保留 train_one_epoch 调用中的 mixup_fn)
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, mixup_fn)
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

        test_acc, _ = evaluate(model, test_loader, device)
        print(f"Test Acc (Standard): {test_acc:.4f}")
        
        scheduler.step()

        if test_acc > best_acc:
            print(f"测试准确率提升 ({best_acc:.4f} --> {test_acc:.4f}). 保存模型至 {best_model_path}...")
            best_acc = test_acc
            torch.save(model.state_dict(), best_model_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"测试准确率没有提升. 已连续 {epochs_no_improve} epochs.")

        if epochs_no_improve >= args.patience:
            print(f"已连续 {args.patience} epochs测试准确率没有提升, 触发早停.")
            break
    
    print(f"\n--- 训练结束. 最佳标准测试准确率: {best_acc:.4f} ---")
    
    if not os.path.exists(best_model_path):
        print(f"错误：未找到 '{best_model_path}'。")
        return

    print(f"加载最佳模型 '{best_model_path}' 进行 TTA 最终评估...")
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    
    final_acc, final_cm = evaluate_tta(model, test_loader, device) 
    print(f"最佳模型的最终 TTA 准确率: {final_acc:.4f}")

    class_names = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']
    plt.figure(figsize=(10, 8))
    sns.heatmap(final_cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix (CLIP Exp3 TTA - Best Acc: {final_acc:.2%})')
    # (新保存路径)
    plt.savefig('confusion_matrix_clip_exp3_no_lora.png')
    print("TTA 混淆矩阵图已保存为 confusion_matrix_clip_exp3_no_lora.png")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train FER with CLIP (Exp3: Ablate LoRA) on RAF-DB')
    
    parser.add_argument('--data_root', type=str, default='shuju/aligned', help='Path to the aligned images folder')
    parser.add_argument('--label_file', type=str, default='shuju/list_partition_label.txt', help='Path to the list_partition_label.txt file')
    
    # --- 核心改动 7: 简化 LR/WD 参数 (仅保留 head) ---
    parser.add_argument('--lr_head', type=float, default=3e-4, help='LR for the classifier head')
    parser.add_argument('--wd_head', type=float, default=3e-2, help='WD for the classifier head')
    # (移除了 lr_lora, wd_lora)
    
    parser.add_argument('--batch_size', type=int, default=64, help='批量大小') 
    parser.add_argument('--epochs', type=int, default=150, help='最大训练轮次')
    parser.add_argument('--patience', type=int, default=40, help='早停的耐心值')
    parser.add_argument('--warmup_epochs', type=int, default=5, help='学习率预热的轮次')
    
    args = parser.parse_args()
    main(args)