import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import CFG, CLASS_NAMES, LABEL2IDX

def build_dataframe(data_dir):
    """
    Scans the dataset directory, collects image paths, classes, and numerical labels,
    and returns a pandas DataFrame.
    """
    records = []
    data_path = Path(data_dir)
    
    for cls in CLASS_NAMES:
        folder = data_path / cls
        if not folder.exists():
            print(f"  [WARN] Folder not found: {folder}")
            continue
        for img_path in folder.glob("*.*"):
            if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                records.append({
                    "image_path": str(img_path),
                    "label": LABEL2IDX[cls],
                    "class_name": cls
                })
                
    df = pd.DataFrame(records)
    print(f"Total images loaded: {len(df)}")
    if not df.empty:
        print(df["class_name"].value_counts().to_string())
    return df

def get_transforms(phase="train", img_size=CFG.IMG_SIZE):
    """
    Returns image transformation pipeline for training or validation/testing.
    Uses Albumentations for strong augmentation.
    """
    if phase == "train":
        return A.Compose([
            A.RandomResizedCrop(size=(img_size, img_size), scale=(0.8, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=30, p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.4),
            A.OneOf([
                A.GaussianBlur(blur_limit=3, p=1.0),
                A.MotionBlur(blur_limit=3, p=1.0),
            ], p=0.2),
            A.CoarseDropout(
                num_holes_range=(1, 8),
                hole_height_range=(8, 16),
                hole_width_range=(8, 16),
                p=0.3
            ),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    else:  # val / test
        return A.Compose([
            A.Resize(height=img_size, width=img_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

class SkinDataset(Dataset):
    """
    Custom PyTorch Dataset for loading HAM10000 skin lesion images.
    """
    def __init__(self, df, transform=None):
        self.paths = df["image_path"].values
        self.labels = df["label"].values
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        img = np.array(Image.open(img_path).convert("RGB"))
        
        if self.transform:
            img = self.transform(image=img)["image"]
            
        return img, self.labels[idx]
