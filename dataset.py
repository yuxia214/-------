import os
from PIL import Image
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from collections import Counter
import numpy as np # <-- 补充导入 numpy

class RAFDBDataset(Dataset):
    """
    用于RAF-DB数据集的自定义PyTorch Dataset类。
    处理文件名不匹配问题 (e.g., train_00001.jpg -> train_00001_aligned.jpg)
    """
    def __init__(self, data_root, label_file, train=True, transform=None):
        self.data_root = data_root
        self.transform = transform
        self.train = train
        
        # 1. 加载标签文件
        # 'shuju/list_partition_label.txt'
        df = pd.read_csv(label_file, sep=' ', header=None, names=['name', 'label'])
        
        # 2. 根据是训练集还是测试集筛选数据
        if self.train:
            self.data = df[df['name'].str.startswith('train')]
        else:
            self.data = df[df['name'].str.startswith('test')]
            
        # 3. 存储文件名和标签 (标签从1-based转为0-based)
        self.image_names = self.data['name'].tolist()
        # RAF-DB 标签是 1-7, PyTorch 需要 0-6
        self.labels = (self.data['label'] - 1).tolist() 
        
        # 4. (仅训练集) 计算类别权重以应对不平衡问题
        if self.train:
            self.class_weights = self._calculate_class_weights()
        else:
            self.class_weights = None

    def _calculate_class_weights(self):
        label_counts = Counter(self.labels)
        total_samples = len(self.labels)
        num_classes = len(label_counts)
        
        # weights = total_samples / (num_classes * count)
        weights = [total_samples / (num_classes * label_counts[i]) for i in range(num_classes)]
        
        # 确保顺序正确 (如果某个类没有样本，虽然不太可能，但也处理下)
        sorted_weights = np.zeros(num_classes)
        for label_idx, count in label_counts.items():
             if count > 0:
                 sorted_weights[label_idx] = total_samples / (num_classes * count)

        return torch.tensor(sorted_weights, dtype=torch.float)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 5. 核心逻辑：转换文件名
        # 标签文件中的 "train_00001.jpg" 对应 
        # 磁盘上的 "train_00001_aligned.jpg"
        base_name = self.image_names[idx].split('.')[0]
        aligned_image_name = f"{base_name}_aligned.jpg"
        
        img_path = os.path.join(self.data_root, aligned_image_name)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            # 如果文件找不到, 打印错误并返回一个占位符
            print(f"Error: Image not found at {img_path}")
            # 返回一个黑色的图像和无效标签
            return torch.zeros(3, 224, 224), -1 
        
        label = self.labels[idx]
        
        # 6. 应用数据增强 (来自 train.py 中定义的 get_transforms)
        if self.transform:
            image = self.transform(image)
            
        return image, label

# 注意：get_transforms() 函数现在定义在 train.py 中，
# 因为 CLIP 和 ResNet50 需要的归一化参数不同。
# 这个文件只负责 Dataset 类本身。