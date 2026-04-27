"""
Utility functions: losses, metrics, early stopping, visualization.
"""

import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import CLASS_NAMES, CLASS_COLORS, NUM_CLASSES


# ============================================================
# LOSSES
# ============================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    Reduces loss for well-classified examples, focusing on hard cases.
    """

    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0, ignore_index: int = 255):
        super().__init__()
        self.alpha = alpha  # Per-class weights
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits, targets, weight=self.alpha, ignore_index=self.ignore_index, reduction="none"
        )
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


class DiceLoss(nn.Module):
    """Dice loss for better boundary segmentation."""

    def __init__(self, smooth: float = 1.0, ignore_index: int = 255):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)

        # Create one-hot encoding
        valid_mask = targets != self.ignore_index
        targets_clean = targets.clone()
        targets_clean[~valid_mask] = 0
        one_hot = F.one_hot(targets_clean, num_classes).permute(0, 3, 1, 2).float()

        # Apply valid mask
        valid_mask = valid_mask.unsqueeze(1).expand_as(one_hot).float()
        probs = probs * valid_mask
        one_hot = one_hot * valid_mask

        # Compute dice per class
        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dims)
        cardinality = (probs + one_hot).sum(dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """Combined Focal + Dice loss for robust training."""

    def __init__(self, class_weights: Optional[torch.Tensor] = None, focal_gamma: float = 2.0):
        super().__init__()
        self.focal = FocalLoss(alpha=class_weights, gamma=focal_gamma)
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.focal(logits, targets) + self.dice(logits, targets)


# ============================================================
# METRICS
# ============================================================

class SegmentationMetrics:
    """Computes IoU (per-class and mean) and pixel accuracy."""

    def __init__(self, num_classes: int = NUM_CLASSES, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """Update confusion matrix with batch predictions."""
        preds = preds.argmax(dim=1).cpu().numpy().flatten()
        targets = targets.cpu().numpy().flatten()

        # Filter out ignore index
        valid = targets != self.ignore_index
        preds = preds[valid]
        targets = targets[valid]

        # Update confusion matrix
        for t, p in zip(targets, preds):
            if 0 <= t < self.num_classes and 0 <= p < self.num_classes:
                self.confusion_matrix[t, p] += 1

    def compute(self) -> Dict[str, float]:
        """Compute all metrics from confusion matrix."""
        cm = self.confusion_matrix

        # Per-class IoU
        intersection = np.diag(cm)
        union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
        iou_per_class = intersection / (union + 1e-10)

        # Mean IoU (only over classes present in ground truth)
        valid_classes = cm.sum(axis=1) > 0
        mean_iou = iou_per_class[valid_classes].mean() if valid_classes.any() else 0.0

        # Pixel accuracy
        pixel_acc = intersection.sum() / (cm.sum() + 1e-10)

        results = {
            "mean_iou": float(mean_iou),
            "pixel_accuracy": float(pixel_acc),
        }
        for i, name in enumerate(CLASS_NAMES):
            results[f"iou_{name}"] = float(iou_per_class[i])

        return results


# ============================================================
# EARLY STOPPING
# ============================================================

class EarlyStopping:
    """Early stopping based on validation metric (higher is better)."""

    def __init__(self, patience: int = 15, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.should_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_score = score
            self.counter = 0
        return self.should_stop


# ============================================================
# LEARNING RATE SCHEDULER WITH WARMUP
# ============================================================

class WarmupCosineScheduler:
    """Cosine annealing with linear warmup."""

    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            # Linear warmup
            factor = (epoch + 1) / self.warmup_epochs
        else:
            # Cosine annealing
            progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            factor = 0.5 * (1.0 + np.cos(np.pi * progress))

        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = max(self.min_lr, base_lr * factor)


# ============================================================
# VISUALIZATION
# ============================================================

def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Convert class index mask to RGB color image."""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, color in enumerate(CLASS_COLORS):
        color_mask[mask == cls_id] = color
    return color_mask


def save_prediction_visualization(
    image: np.ndarray,
    mask_gt: np.ndarray,
    mask_pred: np.ndarray,
    save_path: str,
):
    """Save side-by-side visualization of input, ground truth, and prediction."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    axes[1].imshow(colorize_mask(mask_gt))
    axes[1].set_title("Ground Truth")
    axes[1].axis("off")

    axes[2].imshow(colorize_mask(mask_pred))
    axes[2].set_title("Prediction")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close()


def save_training_curves(history: Dict[str, List[float]], save_path: str):
    """Save training loss and IoU curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], label="Train Loss", color="red")
    ax1.plot(epochs, history["val_loss"], label="Val Loss", color="blue")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["val_miou"], label="Val mIoU", color="green")
    ax2.axhline(y=0.6, color="orange", linestyle="--", label="Target (0.6)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Mean IoU")
    ax2.set_title("Validation Mean IoU")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close()
