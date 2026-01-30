import os
from PIL import Image
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from collections import Counter
import numpy as np

class RAFDBDataset(Dataset):
    def __init__(self, data_root, label_file, train=True, transform=None):
        self.data_root = data_root
        self.transform = transform
        self.train = train
        
        df = pd.read_csv(label_file, sep=' ', header=None, names=['name', 'label'])
        
        if self.train:
            self.data = df[df['name'].str.startswith('train')]
        else:
            self.data = df[df['name'].str.startswith('test')]
            
        self.image_names = self.data['name'].tolist()
        self.labels = (self.data['label'] - 1).tolist() 
        
        if self.train:
            self.class_weights = self._calculate_class_weights()
        else:
            self.class_weights = None

    def _calculate_class_weights(self):
        label_counts = Counter(self.labels)
        total_samples = len(self.labels)
        num_classes = len(label_counts)
        
        weights = [total_samples / (num_classes * label_counts[i]) for i in range(num_classes)]
        
        sorted_weights = np.zeros(num_classes)
        for label_idx, count in label_counts.items():
             if count > 0:
                 sorted_weights[label_idx] = total_samples / (num_classes * count)

        return torch.tensor(sorted_weights, dtype=torch.float)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        base_name = self.image_names[idx].split('.')[0]
        aligned_image_name = f"{base_name}_aligned.jpg"
        
        img_path = os.path.join(self.data_root, aligned_image_name)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            print(f"Error: Image not found at {img_path}")
            return torch.zeros(3, 224, 224), -1 
        
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label