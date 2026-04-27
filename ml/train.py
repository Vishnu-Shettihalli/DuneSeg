"""
Training script for DuneSeg - Desert Terrain Semantic Segmentation.

Usage:
    python train.py --data_dir /path/to/dataset --epochs 100 --batch_size 8

Single command to train the full pipeline with:
- DeepLabV3+ with pretrained ResNet-50
- Focal + Dice combined loss
- Cosine annealing LR with warmup
- Early stopping on validation mIoU
- Best model checkpoint saving
"""

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from model import get_model
from dataset import get_dataloaders, compute_class_weights, NUM_CLASSES
from utils import (
    CombinedLoss,
    SegmentationMetrics,
    EarlyStopping,
    WarmupCosineScheduler,
    save_training_curves,
    save_prediction_visualization,
    colorize_mask,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train DuneSeg segmentation model")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to dataset root")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--img_size", type=int, default=512, help="Input image size")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--warmup_epochs", type=int, default=5, help="LR warmup epochs")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Output directory")
    parser.add_argument("--focal_gamma", type=float, default=2.0, help="Focal loss gamma")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    return parser.parse_args()


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    metrics: SegmentationMetrics,
) -> float:
    """Train for one epoch, return average loss."""
    model.train()
    metrics.reset()
    total_loss = 0.0

    pbar = tqdm(loader, desc="  Train", leave=False)
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        metrics.update(logits.detach(), masks)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    metrics: SegmentationMetrics,
) -> tuple:
    """Validate model, return (loss, metrics_dict)."""
    model.eval()
    metrics.reset()
    total_loss = 0.0

    for images, masks in tqdm(loader, desc="  Val  ", leave=False):
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += loss.item()
        metrics.update(logits, masks)

    val_loss = total_loss / len(loader)
    results = metrics.compute()
    return val_loss, results


def main():
    args = parse_args()

    # Setup
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  DuneSeg Training Pipeline")
    print(f"  Device: {device}")
    print(f"  Data: {args.data_dir}")
    print(f"  Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print(f"{'='*60}\n")

    # Data
    train_loader, val_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
    )

    # Compute class weights for handling imbalance
    try:
        class_weights = compute_class_weights(args.data_dir, split="train").to(device)
    except Exception:
        print("  [WARN] Could not compute class weights, using uniform weights")
        class_weights = None

    # Model
    model = get_model(num_classes=NUM_CLASSES, pretrained=True).to(device)
    print(f"  Model: DeepLabV3+ (ResNet-50) | Params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    # Loss, optimizer, scheduler
    criterion = CombinedLoss(class_weights=class_weights, focal_gamma=args.focal_gamma)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer0.parameters(), "lr": args.lr * 0.1},
            {"params": model.layer1.parameters(), "lr": args.lr * 0.1},
            {"params": model.layer2.parameters(), "lr": args.lr * 0.1},
            {"params": model.layer3.parameters(), "lr": args.lr * 0.5},
            {"params": model.layer4.parameters(), "lr": args.lr * 0.5},
            {"params": model.aspp.parameters(), "lr": args.lr},
            {"params": model.low_level_conv.parameters(), "lr": args.lr},
            {"params": model.decoder.parameters(), "lr": args.lr},
            {"params": model.classifier.parameters(), "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = WarmupCosineScheduler(optimizer, args.warmup_epochs, args.epochs)
    early_stopping = EarlyStopping(patience=args.patience)

    # Resume from checkpoint
    start_epoch = 0
    best_miou = 0.0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_miou = ckpt.get("best_miou", 0.0)
        print(f"  Resumed from epoch {start_epoch}, best mIoU: {best_miou:.4f}")

    # Training loop
    train_metrics = SegmentationMetrics()
    val_metrics = SegmentationMetrics()
    history = {"train_loss": [], "val_loss": [], "val_miou": [], "val_pixel_acc": []}

    print(f"\n  Starting training...\n")
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        scheduler.step(epoch)
        current_lr = optimizer.param_groups[-1]["lr"]

        # Train
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, train_metrics)
        train_results = train_metrics.compute()

        # Validate
        val_loss, val_results = validate(model, val_loader, criterion, device, val_metrics)

        # Log
        elapsed = time.time() - epoch_start
        print(
            f"  Epoch {epoch+1:3d}/{args.epochs} | "
            f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
            f"mIoU: {train_results['mean_iou']:.4f}/{val_results['mean_iou']:.4f} | "
            f"PixAcc: {val_results['pixel_accuracy']:.4f} | "
            f"LR: {current_lr:.6f} | "
            f"Time: {elapsed:.1f}s"
        )

        # Save history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_miou"].append(val_results["mean_iou"])
        history["val_pixel_acc"].append(val_results["pixel_accuracy"])

        # Save best model
        if val_results["mean_iou"] > best_miou:
            best_miou = val_results["mean_iou"]
            save_path = os.path.join(args.output_dir, "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_miou": best_miou,
                "val_results": val_results,
            }, save_path)
            print(f"  >>> New best model saved! mIoU: {best_miou:.4f}")

        # Early stopping
        if early_stopping(val_results["mean_iou"]):
            print(f"\n  Early stopping triggered at epoch {epoch+1}")
            break

    # Save final model and training curves
    final_path = os.path.join(args.output_dir, "final_model.pth")
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "best_miou": best_miou,
    }, final_path)

    save_training_curves(history, os.path.join(args.output_dir, "training_curves.png"))

    # Print final results
    print(f"\n{'='*60}")
    print(f"  Training Complete!")
    print(f"  Best Validation mIoU: {best_miou:.4f}")
    print(f"  Model saved to: {args.output_dir}/best_model.pth")
    print(f"{'='*60}")

    # Print per-class IoU
    print(f"\n  Per-Class IoU (best checkpoint):")
    ckpt = torch.load(os.path.join(args.output_dir, "best_model.pth"), map_location=device)
    for key, val in ckpt["val_results"].items():
        if key.startswith("iou_"):
            print(f"    {key.replace('iou_', ''):>12s}: {val:.4f}")


if __name__ == "__main__":
    main()
