"""
augment_dataset.py
------------------
Comprehensive data augmentation for Apple Rootstock Classification.
Expands ~500 images to ~3000+ using albumentations transforms.

Classes: M9, M7, MM111, MM106

Usage:
    python augment_dataset.py --config config.yaml
    python augment_dataset.py --input data/raw --output data/augmented --target 800
"""

import os
import cv2
import yaml
import argparse
import random
import shutil
import numpy as np
from pathlib import Path
from tqdm import tqdm
import albumentations as A
from PIL import Image


# ──────────────────────────────────────────────
#  Augmentation Pipelines
# ──────────────────────────────────────────────

def _rrc(size, scale, ratio=(0.75, 1.33)):
    """
    Compatibility wrapper for RandomResizedCrop.
    albumentations >= 1.4 uses size=(h, w) instead of height/width kwargs.
    """
    try:
        # New API (albumentations >= 1.4)
        return A.RandomResizedCrop(size=(size, size), scale=scale,
                                   ratio=ratio, p=1.0)
    except TypeError:
        # Old API (albumentations < 1.4)
        return A.RandomResizedCrop(height=size, width=size, scale=scale,
                                   ratio=ratio, p=1.0)


def _coarse_dropout(max_holes=8, max_height=20, max_width=20):
    """
    Compatibility wrapper for CoarseDropout / XYMasking.
    albumentations >= 1.4 renamed CoarseDropout → CoarseDropout with new params,
    and some builds require num_holes_x / num_holes_y instead.
    """
    try:
        return A.CoarseDropout(num_holes_x=(1, max_holes),
                               num_holes_y=(1, max_holes),
                               hole_height=(4, max_height),
                               hole_width=(4, max_width),
                               fill=0, p=0.2)
    except TypeError:
        try:
            return A.CoarseDropout(max_holes=max_holes,
                                   max_height=max_height,
                                   max_width=max_width,
                                   fill_value=0, p=0.2)
        except TypeError:
            # Very old versions used min_holes etc.
            return A.CoarseDropout(p=0.2)


def _gauss_noise():
    """Compatibility wrapper: var_limit removed in albumentations >= 2.0."""
    try:
        return A.GaussNoise(std_range=(0.02, 0.1), p=0.3)
    except TypeError:
        return A.GaussNoise(var_limit=(15, 80), p=0.3)


def _random_fog():
    """Compatibility wrapper: fog_coef_lower/upper renamed in >= 1.4."""
    try:
        return A.RandomFog(fog_coef_range=(0.05, 0.2), p=0.1)
    except TypeError:
        return A.RandomFog(fog_coef_lower=0.05, fog_coef_upper=0.2, p=0.1)


def _random_shadow():
    """Compatibility wrapper for RandomShadow API changes."""
    try:
        return A.RandomShadow(shadow_roi=(0, 0, 1, 1),
                              num_shadows_limit=(1, 2),
                              shadow_dimension=5, p=0.25)
    except TypeError:
        return A.RandomShadow(shadow_roi=(0, 0, 1, 1),
                              num_shadows_lower=1,
                              num_shadows_upper=2,
                              shadow_dimension=5, p=0.25)


def get_light_augmentation(image_size=224):
    """Subtle augmentations for near-duplicate generation."""
    return A.Compose([
        _rrc(image_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15,
                                   contrast_limit=0.15, p=0.6),
        A.HueSaturationValue(hue_shift_limit=8,
                             sat_shift_limit=15,
                             val_shift_limit=10, p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
    ])


def get_medium_augmentation(image_size=224):
    """Moderate augmentations for varied viewpoints."""
    return A.Compose([
        _rrc(image_size, scale=(0.7, 1.0), ratio=(0.8, 1.2)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Rotate(limit=25, border_mode=cv2.BORDER_REFLECT_101, p=0.6),
        A.RandomBrightnessContrast(brightness_limit=0.25,
                                   contrast_limit=0.25, p=0.7),
        A.HueSaturationValue(hue_shift_limit=15,
                             sat_shift_limit=25,
                             val_shift_limit=20, p=0.6),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        A.Sharpen(alpha=(0.1, 0.3), p=0.3),
        A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=0.3),
        _gauss_noise(),
    ])


def get_heavy_augmentation(image_size=224):
    """Aggressive augmentations for robustness across field conditions."""
    return A.Compose([
        _rrc(image_size, scale=(0.55, 1.0), ratio=(0.75, 1.33)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Rotate(limit=35, border_mode=cv2.BORDER_REFLECT_101, p=0.7),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15,
                           rotate_limit=20,
                           border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.35,
                                   contrast_limit=0.35, p=0.8),
        A.HueSaturationValue(hue_shift_limit=20,
                             sat_shift_limit=35,
                             val_shift_limit=30, p=0.7),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 9), p=1.0),
            A.MotionBlur(blur_limit=9, p=1.0),
            A.MedianBlur(blur_limit=5, p=1.0),
        ], p=0.4),
        A.OneOf([
            A.ElasticTransform(alpha=80, sigma=10,
                               border_mode=cv2.BORDER_REFLECT_101, p=1.0),
            A.GridDistortion(num_steps=5, distort_limit=0.2,
                             border_mode=cv2.BORDER_REFLECT_101, p=1.0),
            A.OpticalDistortion(distort_limit=0.15,
                                border_mode=cv2.BORDER_REFLECT_101, p=1.0),
        ], p=0.35),
        A.Sharpen(alpha=(0.1, 0.5), p=0.3),
        A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.4),
        _gauss_noise(),
        _coarse_dropout(max_holes=8, max_height=20, max_width=20),
        _random_shadow(),
        _random_fog(),
    ])


# ──────────────────────────────────────────────
#  Per-image Augmentation
# ──────────────────────────────────────────────

def augment_image(image_path: Path,
                  output_dir: Path,
                  num_augments: int,
                  image_size: int = 224) -> int:
    """
    Generate `num_augments` augmented versions of a single image.
    Returns count of successfully written images.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        # Try PIL as fallback (handles TIFF, WebP, etc.)
        try:
            pil_img = Image.open(image_path).convert("RGB")
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            print(f"  [WARN] Cannot read: {image_path.name}")
            return 0

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Assign augmentation pipeline based on index
    light  = get_light_augmentation(image_size)
    medium = get_medium_augmentation(image_size)
    heavy  = get_heavy_augmentation(image_size)

    written = 0
    for i in range(num_augments):
        # 20% light, 45% medium, 35% heavy
        r = random.random()
        if r < 0.20:
            pipeline = light
        elif r < 0.65:
            pipeline = medium
        else:
            pipeline = heavy

        try:
            result = pipeline(image=img)["image"]
            stem = image_path.stem
            out_name = f"{stem}_aug{i:04d}.jpg"
            out_path = output_dir / out_name
            save_img = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_path), save_img,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            written += 1
        except Exception as e:
            print(f"  [WARN] Augmentation error on {image_path.name}: {e}")

    return written


# ──────────────────────────────────────────────
#  Dataset Augmentation
# ──────────────────────────────────────────────

def augment_dataset(input_dir: str,
                    output_dir: str,
                    classes: list,
                    target_per_class: int = 800,
                    image_size: int = 224,
                    seed: int = 42) -> dict:
    """
    Augment all class folders in `input_dir` to reach `target_per_class`
    images each. Copies originals into output dir as well.

    Expected input structure:
        input_dir/
            M9/
                img001.jpg
                ...
            M7/
                ...
            MM111/
                ...
            MM106/
                ...

    Returns a summary dict with counts per class.
    """
    random.seed(seed)
    np.random.seed(seed)

    input_path  = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    summary = {}

    for cls in classes:
        cls_in  = input_path / cls
        cls_out = output_path / cls
        cls_out.mkdir(parents=True, exist_ok=True)

        if not cls_in.exists():
            print(f"[WARN] Class folder not found: {cls_in}")
            summary[cls] = {"original": 0, "augmented": 0, "total": 0}
            continue

        # Collect original images
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
        originals = [p for p in cls_in.iterdir()
                     if p.suffix.lower() in exts]

        if not originals:
            print(f"[WARN] No images found in {cls_in}")
            summary[cls] = {"original": 0, "augmented": 0, "total": 0}
            continue

        print(f"\n── Class: {cls}  ({len(originals)} original images)")

        # Copy originals to output
        for img_path in originals:
            shutil.copy2(img_path, cls_out / img_path.name)

        orig_count = len(originals)
        needed     = max(0, target_per_class - orig_count)

        if needed == 0:
            print(f"   Already at target ({orig_count} >= {target_per_class})")
            summary[cls] = {
                "original": orig_count,
                "augmented": 0,
                "total": orig_count
            }
            continue

        # Distribute augmentations across source images
        base_per_img, remainder = divmod(needed, orig_count)
        aug_counts = [base_per_img + (1 if i < remainder else 0)
                      for i in range(orig_count)]
        random.shuffle(aug_counts)  # Spread extra randomly

        total_aug = 0
        for img_path, n_aug in tqdm(zip(originals, aug_counts),
                                    total=len(originals),
                                    desc=f"  {cls}",
                                    unit="img"):
            if n_aug > 0:
                total_aug += augment_image(img_path, cls_out,
                                           n_aug, image_size)

        total = orig_count + total_aug
        print(f"   Original: {orig_count}  |  Augmented: {total_aug}"
              f"  |  Total: {total}")
        summary[cls] = {
            "original": orig_count,
            "augmented": total_aug,
            "total": total
        }

    return summary


# ──────────────────────────────────────────────
#  Entry Point
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Augment Apple Rootstock Dataset")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to config.yaml")
    parser.add_argument("--input",  type=str, default=None,
                        help="Override: raw data directory")
    parser.add_argument("--output", type=str, default=None,
                        help="Override: augmented output directory")
    parser.add_argument("--target", type=int, default=None,
                        help="Override: target images per class")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    input_dir   = args.input  or cfg["data"]["raw_dir"]
    output_dir  = args.output or cfg["data"]["augmented_dir"]
    target      = args.target or cfg["data"]["target_images_per_class"]
    classes     = cfg["data"]["classes"]
    image_size  = cfg["data"]["image_size"]
    seed        = cfg["training"]["seed"]

    print("=" * 55)
    print("  Apple Rootstock Dataset Augmentation")
    print("=" * 55)
    print(f"  Input  : {input_dir}")
    print(f"  Output : {output_dir}")
    print(f"  Classes: {classes}")
    print(f"  Target : {target} images/class")
    print(f"  Size   : {image_size}x{image_size}")
    print("=" * 55)

    summary = augment_dataset(
        input_dir=input_dir,
        output_dir=output_dir,
        classes=classes,
        target_per_class=target,
        image_size=image_size,
        seed=seed,
    )

    print("\n" + "=" * 55)
    print("  Augmentation Summary")
    print("=" * 55)
    total_all = 0
    for cls, info in summary.items():
        print(f"  {cls:<8} | orig: {info['original']:>4}  "
              f"aug: {info['augmented']:>4}  "
              f"total: {info['total']:>4}")
        total_all += info["total"]
    print(f"  {'TOTAL':<8} | {'':>15}  total: {total_all:>4}")
    print("=" * 55)
    print("\nDone! Augmented dataset saved to:", output_dir)


if __name__ == "__main__":
    main()
