"""
Generate a small synthetic demo dataset for testing the training pipeline.
Creates random images and masks with 6 classes for quick validation.

Usage:
    python create_demo_dataset.py --output_dir ./demo_data --num_train 50 --num_val 10
"""

import argparse
import os

import cv2
import numpy as np


def create_synthetic_desert_image(h: int = 512, w: int = 512) -> tuple:
    """
    Generate a synthetic desert-like image and corresponding mask.
    Creates horizontal bands roughly mimicking sky/sand/rock distribution.
    """
    image = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)

    # Sky region (class 0) - top portion
    sky_end = np.random.randint(h // 4, h // 2)
    sky_color = np.array([135 + np.random.randint(-20, 20), 
                          180 + np.random.randint(-20, 20), 
                          220 + np.random.randint(-20, 20)])
    image[:sky_end, :] = sky_color
    mask[:sky_end, :] = 0

    # Sand region (class 1) - middle-bottom
    sand_start = sky_end
    sand_end = np.random.randint(int(h * 0.6), int(h * 0.85))
    sand_color = np.array([194 + np.random.randint(-30, 30), 
                           154 + np.random.randint(-30, 30), 
                           90 + np.random.randint(-20, 20)])
    image[sand_start:sand_end, :] = sand_color
    mask[sand_start:sand_end, :] = 1

    # Rock region (class 2) - bottom
    rock_color = np.array([120 + np.random.randint(-20, 20), 
                           110 + np.random.randint(-20, 20), 
                           100 + np.random.randint(-20, 20)])
    image[sand_end:, :] = rock_color
    mask[sand_end:, :] = 2

    # Add some vegetation patches (class 3)
    num_veg = np.random.randint(2, 6)
    for _ in range(num_veg):
        cx = np.random.randint(50, w - 50)
        cy = np.random.randint(sand_start + 20, h - 50)
        radius = np.random.randint(15, 40)
        cv2.circle(image, (cx, cy), radius, (34, 139, 34), -1)
        cv2.circle(mask, (cx, cy), radius, 3, -1)

    # Add shadow regions (class 4)
    num_shadows = np.random.randint(1, 4)
    for _ in range(num_shadows):
        x1 = np.random.randint(0, w - 100)
        y1 = np.random.randint(sky_end, h - 50)
        x2 = x1 + np.random.randint(50, 150)
        y2 = y1 + np.random.randint(30, 80)
        image[y1:y2, x1:x2] = (image[y1:y2, x1:x2] * 0.3).astype(np.uint8)
        mask[y1:y2, x1:x2] = 4

    # Add debris spots (class 5) - rare
    if np.random.random() > 0.5:
        num_debris = np.random.randint(1, 3)
        for _ in range(num_debris):
            cx = np.random.randint(30, w - 30)
            cy = np.random.randint(sand_end - 30, h - 20)
            radius = np.random.randint(5, 15)
            cv2.circle(image, (cx, cy), radius, (75, 75, 75), -1)
            cv2.circle(mask, (cx, cy), radius, 5, -1)

    # Add noise for realism
    noise = np.random.normal(0, 8, image.shape).astype(np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return image, mask


def main():
    parser = argparse.ArgumentParser(description="Create synthetic demo dataset")
    parser.add_argument("--output_dir", type=str, default="./demo_data")
    parser.add_argument("--num_train", type=int, default=50)
    parser.add_argument("--num_val", type=int, default=10)
    parser.add_argument("--img_size", type=int, default=512)
    args = parser.parse_args()

    # Create directories
    for split in ["train", "val"]:
        os.makedirs(os.path.join(args.output_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, "masks", split), exist_ok=True)

    # Generate images
    for split, count in [("train", args.num_train), ("val", args.num_val)]:
        print(f"Generating {count} {split} samples...")
        for i in range(count):
            image, mask = create_synthetic_desert_image(args.img_size, args.img_size)
            img_path = os.path.join(args.output_dir, "images", split, f"{i:04d}.png")
            mask_path = os.path.join(args.output_dir, "masks", split, f"{i:04d}.png")
            cv2.imwrite(img_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            cv2.imwrite(mask_path, mask)

    print(f"\nDataset created at: {args.output_dir}")
    print(f"  Train: {args.num_train} samples")
    print(f"  Val:   {args.num_val} samples")
    print(f"\nTo train: python train.py --data_dir {args.output_dir} --epochs 20 --batch_size 4")


if __name__ == "__main__":
    main()
