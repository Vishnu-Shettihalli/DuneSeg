"""
Inference script for DuneSeg model.
Runs segmentation on a single image and outputs the colored mask.

Usage:
    python inference.py --image path/to/image.jpg --model checkpoints/best_model.pth
    python inference.py --image path/to/image.jpg --model checkpoints/best_model.pth --output result.png
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from model import get_model
from dataset import NUM_CLASSES, CLASS_NAMES, CLASS_COLORS, get_val_transforms
from utils import colorize_mask


def load_model(model_path: str, device: torch.device) -> torch.nn.Module:
    """Load trained model from checkpoint."""
    model = get_model(num_classes=NUM_CLASSES, pretrained=False)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def preprocess_image(image_path: str, img_size: int = 512) -> tuple:
    """Load and preprocess image for inference."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_size = image_rgb.shape[:2]  # (H, W)

    transform = get_val_transforms(img_size)
    augmented = transform(image=image_rgb)
    tensor = augmented["image"].unsqueeze(0)  # (1, C, H, W)

    return tensor, image_rgb, original_size


def run_inference(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    original_size: tuple,
    device: torch.device,
) -> np.ndarray:
    """Run model inference and return predicted mask at original resolution."""
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        logits = model(image_tensor)
        # Upsample to original size
        logits = F.interpolate(
            logits, size=original_size, mode="bilinear", align_corners=False
        )
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()
    return pred


def create_overlay(image: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Create blended overlay of image and colored mask."""
    color_mask = colorize_mask(mask)
    overlay = cv2.addWeighted(image, 1 - alpha, color_mask, alpha, 0)
    return overlay


def main():
    parser = argparse.ArgumentParser(description="DuneSeg Inference")
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument("--model", type=str, default="checkpoints/best_model.pth", help="Model checkpoint path")
    parser.add_argument("--output", type=str, default=None, help="Output path (default: input_segmented.png)")
    parser.add_argument("--img_size", type=int, default=512, help="Model input size")
    parser.add_argument("--overlay", action="store_true", help="Save overlay instead of mask")
    parser.add_argument("--alpha", type=float, default=0.5, help="Overlay alpha")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model
    print(f"Loading model from: {args.model}")
    model = load_model(args.model, device)

    # Preprocess
    print(f"Processing image: {args.image}")
    image_tensor, image_rgb, original_size = preprocess_image(args.image, args.img_size)

    # Inference
    start = time.time()
    pred_mask = run_inference(model, image_tensor, original_size, device)
    elapsed = time.time() - start
    print(f"Inference time: {elapsed*1000:.1f}ms")

    # Compute class distribution
    print("\nClass Distribution:")
    total_pixels = pred_mask.size
    for cls_id, name in enumerate(CLASS_NAMES):
        count = (pred_mask == cls_id).sum()
        pct = count / total_pixels * 100
        if pct > 0.1:
            print(f"  {name:>12s}: {pct:5.1f}%")

    # Save output
    if args.output is None:
        stem = Path(args.image).stem
        args.output = f"{stem}_segmented.png"

    if args.overlay:
        result = create_overlay(image_rgb, pred_mask, args.alpha)
    else:
        result = colorize_mask(pred_mask)

    cv2.imwrite(args.output, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
    print(f"\nSaved to: {args.output}")


if __name__ == "__main__":
    main()
