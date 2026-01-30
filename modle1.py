import torch
import torch.nn as nn
import timm
from peft import LoraConfig, get_peft_model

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