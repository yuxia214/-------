# 文件名: model_peft.py
# 版本: V3_Tuned_Step1 (对应 "步骤一" 实验)
# 配置: LoRA Rank (r) = 16, Alpha = 32
# 描述: 这是你跑出 93.06% 精度时的模型结构，修复了 forward 函数的 bug。

import torch
import torch.nn as nn
import timm

# --- 导入 PEFT/LoRA ---
from peft import LoraConfig, get_peft_model

class CLIP_FER_Model(nn.Module):
    """
    使用冻结的CLIP (ViT-L/14) 作为骨干网络，
    并训练一个 "LoRA 适配器 (r=16)" 和 "分类头适配器" 来进行情绪分类。
    """
    def __init__(self, num_classes=7, hidden_dim=512, dropout=0.3):
        super(CLIP_FER_Model, self).__init__()
        
        print("--- 正在加载 冻结的 CLIP ViT-L/14 骨干网络 (timm) ---")
        
        # 1. 加载 CLIP ViT-L/14
        # num_classes=0 表示移除原始的分类头，只返回特征
        self.backbone = timm.create_model(
            'vit_large_patch14_clip_224.openai', 
            pretrained=True, 
            num_classes=0  # 输出维度: (B, 1024)
        )
        
        # 获取 CLIP 的输出维度 (ViT-L/14 通常是 1024)
        clip_feature_dim = self.backbone.num_features 
        
        # 2. 冻结骨干网络的所有参数
        print(f"--- 冻结 {clip_feature_dim} 维的 CLIP 骨干网络参数 ---")
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # --- 配置 LoRA (PEFT) ---
        print("--- 正在配置 LoRA (PEFT) 适配器 (r=16) ---")
        
        # ！！！注意：这是 Step 1 的配置 ！！！
        peft_config = LoraConfig(
            r=16,                # 秩 (rank)
            lora_alpha=32,       # 缩放因子 (通常为 r 的 2 倍)
            target_modules=["qkv", "proj"], # 注入的目标层
            lora_dropout=0.1, 
            bias="none"
        )
        
        # 3. 将 LoRA 注入到 Backbone
        # 这会自动将 "qkv" 和 "proj" 层替换为带 LoRA 的层
        self.backbone = get_peft_model(self.backbone, peft_config)
        
        print("--- LoRA 注入完成. 骨干网络的可训练参数: ---")
        self.backbone.print_trainable_parameters()
            
        # 4. 构建可训练的 "分类头" 适配器
        print(f"--- 正在构建 可训练的 分类头 (Adapter) ---")
        self.adapter = nn.Sequential(
            nn.Linear(clip_feature_dim, hidden_dim), # (1024 -> 512)
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)       # (512 -> 7)
        )

    def forward(self, x):
        # x: (B, 3, 224, 224)
        
        # 1. 使用 (注入了LoRA的) 冻结 backbone 提取特征
        # features: (B, 1024)
        features = self.backbone(x)
        
        # 2. 通过可训练的 adapter 进行分类
        # ！！！已修正：这里必须传入 features，而不是 logits ！！！
        logits = self.adapter(features)
        
        return logits