# 文件名: model_peft.py

import torch
import torch.nn as nn
import timm

# --- 核心改动 1: 导入 PEFT/LoRA ---
from peft import LoraConfig, get_peft_model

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
        # (PEFT 会自动处理这个, 但我们显式执行以确保)
        print(f"--- 冻结 {clip_feature_dim} 维的 CLIP 骨干网络参数 ---")
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # --- 核心改动 2: 配置 LoRA (PEFT) ---
        print("--- 正在配置 LoRA (PEFT) 适配器 ---")
        
        # 我们将在 ViT 的 Attention 块的 "qkv" 和 "proj" 层注入 LoRA
        # r: LoRA 的秩 (rank), 16 是一个很好的默认值
        # lora_alpha: LoRA 的缩放因子, 通常是 r 的 2 倍
        peft_config = LoraConfig(
            r=16, 
            lora_alpha=32, 
            target_modules=["qkv", "proj"], # 关键: 告诉 LoRA 要"附加"到哪些层
            lora_dropout=0.1, 
            bias="none"
        )
        
        # 3. 将 LoRA 注入到 Backbone
        # PEFT 会自动找到所有名字中带 "qkv" 和 "proj" 的 nn.Linear 层
        # 并为它们添加可训练的 LoRA (A, B) 矩阵
        self.backbone = get_peft_model(self.backbone, peft_config)
        
        # 打印 PEFT 引入的可训练参数 (这只会打印 LoRA 的参数)
        print("--- LoRA 注入完成. 骨干网络的可训练参数: ---")
        self.backbone.print_trainable_parameters()
            
        # 4. 构建可训练的 "分类头" 适配器 (保持不变)
        # 现在, 我们的总可训练参数 = LoRA参数 + 分类头参数
        print(f"--- 正在构建 可训练的 分类头 (Adapter) ---")
        self.adapter = nn.Sequential(
            nn.Linear(clip_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        # x: (B, 3, 224, 224)
        
        # 1. 使用 (注入了LoRA的) 冻结 backbone 提取特征
        # 这一步会自动计算 LoRA 的输出并与 backbone 的输出相加
        # features: (B, 768)
        features = self.backbone(x)
        
        # 2. 通过可训练的 adapter 进行分类
        # logits: (B, 7)
        logits = self.adapter(features)
        
        return logits