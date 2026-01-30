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

try:
    from model_peft import CLIP_FER_Model 
except ImportError:
    print("\n" + "="*50)
    print("错误: 无法导入 'model_peft.py'。")
    print("请确保 'model_peft.py' (r=16 版本) 在同一目录下！")
    print("="*50 + "\n")
    exit(1)

from dataset import RAFDBDataset 
from torchvision import transforms
from timm.data import Mixup

def get_transforms():
    CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
    normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.TrivialAugmentWide(), 
        transforms.ToTensor(),
        normalize,
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0, inplace=False)
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize
    ])
    
    return train_transform, test_transform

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

def train_one_epoch(model, dataloader, criterion, optimizer, device, mixup_fn):
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        
        original_labels = labels
        inputs, labels = mixup_fn(inputs, labels) 
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        
        _, preds = torch.max(outputs, 1)
        correct_predictions += torch.sum(preds == original_labels.data)
        total_samples += original_labels.size(0)
        
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        
    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions.double() / total_samples
    return epoch_loss, epoch_acc.item()

def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Evaluating"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    return acc, cm

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading data with CLIP-specific transforms...")
    train_transform, test_transform = get_transforms()
    
    train_dataset = RAFDBDataset(data_root=args.data_root, label_file=args.label_file, train=True, transform=train_transform)
    test_dataset = RAFDBDataset(data_root=args.data_root, label_file=args.label_file, train=False, transform=test_transform)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=4, 
        pin_memory=True, 
        drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=4, 
        pin_memory=True
    )

    print("\n--- 加载模型 (r=16) ---")
    model = CLIP_FER_Model(num_classes=7).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal Parameters: {total_params}")
    print(f"Trainable Parameters (LoRA + Head): {trainable_params}")
    print(f"Trainable %: {100 * trainable_params / total_params:.4f}%\n")

    mixup_fn = Mixup(
        mixup_alpha=0.5,
        cutmix_alpha=0.5,
        prob=0.8,
        switch_prob=0.5,
        mode='batch',
        label_smoothing=0.1,
        num_classes=7
    )
    
    class_weights = train_dataset.class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights) 
    
    print(f"Setting up optimizer with Differential LR & Weight Decay:")
    print(f"  - LoRA (Backbone): LR={args.lr_lora}, WD={args.wd_lora}")
    print(f"  - Head (Adapter): LR={args.lr_head}, WD={args.wd_head}")

    param_groups = [
        {
            "params": model.backbone.parameters(), 
            "lr": args.lr_lora, 
            "weight_decay": args.wd_lora
        },
        {
            "params": model.adapter.parameters(), 
            "lr": args.lr_head,
            "weight_decay": args.wd_head
        }
    ]
    
    optimizer = optim.AdamW(param_groups) 
    
    scheduler = WarmupCosineAnnealingLR(optimizer, warmup_epochs=args.warmup_epochs, max_epochs=args.epochs)

    best_acc = 0.0
    epochs_no_improve = 0
    best_model_path = 'best_model_clip_peft_step1_tuned.pth' 
    
    print(f"--- 训练开始 ---")
    
    for epoch in range(args.epochs):
        lr_lora = optimizer.param_groups[0]['lr']
        lr_head = optimizer.param_groups[1]['lr']
        print(f"Epoch {epoch+1}/{args.epochs} | LR (LoRA): {lr_lora:.1e}, LR (Head): {lr_head:.1e}")
        print("-" * 20)
        
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, mixup_fn)
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

        test_acc, _ = evaluate(model, test_loader, device)
        print(f"Test Acc: {test_acc:.4f}")
        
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

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train FER with CLIP (LoRA + Mixup) on RAF-DB')
    
    parser.add_argument('--data_root', type=str, default='shuju/aligned', help='Path to the aligned images folder')
    parser.add_argument('--label_file', type=str, default='shuju/list_partition_label.txt', help='Path to the list_partition_label.txt file')
    
    parser.add_argument('--lr_head', type=float, default=3e-4, help='High LR for the classifier head')
    parser.add_argument('--lr_lora', type=float, default=1e-4, help='Low LR for the LoRA parameters')

    parser.add_argument('--wd_head', type=float, default=3e-2, help='High WD for the classifier head')
    parser.add_argument('--wd_lora', type=float, default=1e-4, help='Low WD for the LoRA parameters')
    
    parser.add_argument('--batch_size', type=int, default=64, help='批量大小') 
    
    parser.add_argument('--epochs', type=int, default=150, help='最大训练轮次')
    
    parser.add_argument('--patience', type=int, default=40, help='早停的耐心值')
    
    parser.add_argument('--warmup_epochs', type=int, default=5, help='学习率预热的轮次')
    
    args = parser.parse_args()
    main(args)