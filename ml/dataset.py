"""
Dataset and data augmentation pipeline for desert terrain segmentation.
Uses Albumentations for strong augmentation to improve generalization.
"""

import os
from pathlib import Path
from typing import Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader

# Class definitions
CLASS_NAMES = ["Sky", "Sand/Dune", "Rock", "Vegetation", "Shadow", "Debris"]
CLASS_COLORS = [
    (14, 165, 233),   # Sky - blue
    (245, 158, 11),   # Sand - amber
    (168, 162, 158),  # Rock - gray
    (16, 185, 129),   # Vegetation - green
    (17, 24, 39),     # Shadow - dark
    (75, 85, 99),     # Debris - gray-dark
]
NUM_CLASSES = 6


def get_train_transforms(img_size: int = 512) -> A.Compose:
    """Strong augmentation pipeline for training."""
    return A.Compose([
        A.RandomResizedCrop(height=img_size, width=img_size, scale=(0.5, 1.0), ratio=(0.75, 1.33)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.RandomRotate90(p=0.2),
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0)),
            A.GaussianBlur(blur_limit=(3, 7)),
            A.MotionBlur(blur_limit=(3, 7)),
        ], p=0.3),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        ], p=0.5),
        A.OneOf([
            A.CLAHE(clip_limit=4.0),
            A.Sharpen(alpha=(0.2, 0.5)),
            A.Emboss(alpha=(0.2, 0.5), strength=(0.2, 0.7)),
        ], p=0.2),
        A.RandomShadow(shadow_roi=(0, 0.5, 1, 1), p=0.2),
        A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def get_val_transforms(img_size: int = 512) -> A.Compose:
    """Minimal transforms for validation/inference."""
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


class DesertSegDataset(Dataset):
    """
    Dataset for desert terrain segmentation.
    
    Expected directory structure:
        data_dir/
        ├── images/
        │   ├── train/  (or val/)
        │   │   ├── img001.png
        │   │   └── ...
        └── masks/
            ├── train/  (or val/)
            │   ├── img001.png  (single-channel, values 0-5)
            │   └── ...
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        transform: Optional[A.Compose] = None,
        img_size: int = 512,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.img_size = img_size

        # Set transforms
        if transform is not None:
            self.transform = transform
        elif split == "train":
            self.transform = get_train_transforms(img_size)
        else:
            self.transform = get_val_transforms(img_size)

        # Find image files
        self.images_dir = self.data_dir / "images" / split
        self.masks_dir = self.data_dir / "masks" / split

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if not self.masks_dir.exists():
            raise FileNotFoundError(f"Masks directory not found: {self.masks_dir}")

        # Collect valid image-mask pairs
        valid_extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        self.image_files = sorted([
            f for f in self.images_dir.iterdir()
            if f.suffix.lower() in valid_extensions
        ])

        # Verify mask existence for each image
        self.pairs = []
        for img_path in self.image_files:
            mask_path = self.masks_dir / img_path.with_suffix(".png").name
            if not mask_path.exists():
                # Try same extension
                mask_path = self.masks_dir / img_path.name
            if mask_path.exists():
                self.pairs.append((img_path, mask_path))

        if len(self.pairs) == 0:
            raise RuntimeError(
                f"No valid image-mask pairs found in {self.data_dir}/{split}. "
                f"Checked {len(self.image_files)} images."
            )

        print(f"[{split.upper()}] Loaded {len(self.pairs)} image-mask pairs from {self.data_dir}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.pairs[idx]

        # Read image (BGR -> RGB)
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Read mask (single channel, values 0 to NUM_CLASSES-1)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        # Clamp mask values to valid range
        mask = np.clip(mask, 0, NUM_CLASSES - 1)

        # Apply augmentations
        augmented = self.transform(image=image, mask=mask)
        image = augmented["image"]  # (C, H, W) float tensor
        mask = augmented["mask"].long()  # (H, W) long tensor

        return image, mask


def get_dataloaders(
    data_dir: str,
    batch_size: int = 8,
    img_size: int = 512,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders."""
    train_dataset = DesertSegDataset(data_dir, split="train", img_size=img_size)
    val_dataset = DesertSegDataset(data_dir, split="val", img_size=img_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader


def compute_class_weights(data_dir: str, split: str = "train") -> torch.Tensor:
    """
    Compute inverse frequency class weights from the training set.
    Useful for handling class imbalance (e.g., Debris is rare).
    """
    masks_dir = Path(data_dir) / "masks" / split
    class_counts = np.zeros(NUM_CLASSES, dtype=np.float64)

    mask_files = sorted(masks_dir.glob("*.png"))
    for mask_path in mask_files:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        for c in range(NUM_CLASSES):
            class_counts[c] += (mask == c).sum()

    # Inverse frequency weighting
    total = class_counts.sum()
    weights = total / (NUM_CLASSES * class_counts + 1e-6)
    # Normalize so mean weight = 1
    weights = weights / weights.mean()

    print(f"Class weights: {weights}")
    return torch.tensor(weights, dtype=torch.float32)
