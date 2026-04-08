"""
dataset.py
----------
PyTorch Dataset and DataLoader utilities for Apple Rootstock Classification.
Compatible with albumentations 1.3.x – 2.x (auto-detects API version).
"""

import os
import json
import random
import shutil
from pathlib import Path
from typing import Tuple, Dict, Optional

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


# ──────────────────────────────────────────────
#  Detect albumentations API version once at import time
# ──────────────────────────────────────────────

def _probe_api():
    """
    Returns a dict describing which parameter style each transform uses.
    We probe by actually constructing a tiny transform and catching errors.
    """
    api = {}

    # --- Resize ---
    # Old: Resize(height=H, width=W)   New/mixed: Resize(height=H, width=W) or Resize(size=(H,W))
    try:
        A.Resize(height=32, width=32)
        api["resize"] = "hw"          # old style works → use it
    except TypeError:
        api["resize"] = "size"        # must use size=(H,W)

    # --- CenterCrop ---
    try:
        A.CenterCrop(height=32, width=32)
        api["centercrop"] = "hw"
    except TypeError:
        api["centercrop"] = "size"

    # --- RandomResizedCrop ---
    try:
        A.RandomResizedCrop(size=(32, 32), scale=(0.8, 1.0))
        api["rrc"] = "size"
    except TypeError:
        api["rrc"] = "hw"

    # --- CoarseDropout ---
    try:
        A.CoarseDropout(num_holes_x=(1, 4), num_holes_y=(1, 4),
                        hole_height=(4, 8), hole_width=(4, 8), fill=0)
        api["coarsedropout"] = "new"
    except TypeError:
        api["coarsedropout"] = "old"

    # --- GaussNoise ---
    try:
        A.GaussNoise(std_range=(0.01, 0.05))
        api["gaussnoise"] = "std_range"
    except TypeError:
        api["gaussnoise"] = "var_limit"

    return api

_API = _probe_api()


# ──────────────────────────────────────────────
#  Transform factory helpers (use detected API)
# ──────────────────────────────────────────────

def _resize(h: int, w: int = None) -> A.BasicTransform:
    w = w or h
    if _API["resize"] == "hw":
        return A.Resize(height=h, width=w)
    return A.Resize(size=(h, w))


def _center_crop(size: int) -> A.BasicTransform:
    if _API["centercrop"] == "hw":
        return A.CenterCrop(height=size, width=size)
    return A.CenterCrop(size=(size, size))


def _rrc(size: int, scale=(0.7, 1.0), ratio=(0.75, 1.33)) -> A.BasicTransform:
    if _API["rrc"] == "size":
        return A.RandomResizedCrop(size=(size, size), scale=scale,
                                   ratio=ratio, p=1.0)
    return A.RandomResizedCrop(height=size, width=size, scale=scale,
                               ratio=ratio, p=1.0)


def _coarse_dropout(max_holes=6, max_h=16, max_w=16) -> A.BasicTransform:
    if _API["coarsedropout"] == "new":
        return A.CoarseDropout(num_holes_x=(1, max_holes),
                               num_holes_y=(1, max_holes),
                               hole_height=(4, max_h),
                               hole_width=(4, max_w),
                               fill=0, p=0.2)
    return A.CoarseDropout(max_holes=max_holes, max_height=max_h,
                           max_width=max_w, fill_value=0, p=0.2)


def _gauss_noise() -> A.BasicTransform:
    if _API["gaussnoise"] == "std_range":
        return A.GaussNoise(std_range=(0.01, 0.05), p=0.2)
    return A.GaussNoise(var_limit=(10, 50), p=0.2)


# ──────────────────────────────────────────────
#  Transforms
# ──────────────────────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_train_transforms(image_size: int = 224) -> A.Compose:
    """Albumentations pipeline for training (online augmentation)."""
    return A.Compose([
        _rrc(image_size, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.15),
        A.Rotate(limit=20, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2,
                                   contrast_limit=0.2, p=0.6),
        A.HueSaturationValue(hue_shift_limit=12,
                             sat_shift_limit=20,
                             val_shift_limit=15, p=0.5),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.Sharpen(alpha=(0.1, 0.3), p=1.0),
        ], p=0.3),
        _coarse_dropout(max_holes=6, max_h=16, max_w=16),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: int = 224) -> A.Compose:
    """Deterministic pipeline for validation and testing."""
    big = int(image_size * 1.14)
    return A.Compose([
        _resize(big, big),
        _center_crop(image_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_tta_transforms(image_size: int = 224, n: int = 5) -> list:
    """Test-Time Augmentation – returns list of n transform pipelines."""
    big = int(image_size * 1.1)
    base = [
        A.Compose([
            _resize(image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]),
        A.Compose([
            _resize(image_size),
            A.HorizontalFlip(p=1.0),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]),
        A.Compose([
            _rrc(image_size, scale=(0.85, 1.0)),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]),
        A.Compose([
            _resize(big, big),
            _center_crop(image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]),
        A.Compose([
            _resize(image_size),
            A.Rotate(limit=10, p=1.0,
                     border_mode=cv2.BORDER_REFLECT_101),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]),
    ]
    return base[:n]


# ──────────────────────────────────────────────
#  Dataset
# ──────────────────────────────────────────────

class RootstockDataset(Dataset):
    """
    ImageFolder-compatible dataset for Apple Rootstock Classification.

    Directory structure:
        root/
            M9/img001.jpg ...
            M7/...
            MM111/...
            MM106/...
    """

    CLASSES = ["M9", "M7", "MM111", "MM106"]

    def __init__(self, root: str, transform=None,
                 classes: Optional[list] = None):
        self.root         = Path(root)
        self.transform    = transform
        self.classes      = classes or self.CLASSES
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.idx_to_class = {i: c for c, i in self.class_to_idx.items()}
        self.samples: list[Tuple[Path, int]] = []
        self._load_samples()

    def _load_samples(self):
        exts = {".jpg", ".jpeg", ".png", ".bmp",
                ".tiff", ".tif", ".webp"}
        for cls in self.classes:
            cls_dir = self.root / cls
            if not cls_dir.exists():
                print(f"[WARN] Missing class directory: {cls_dir}")
                continue
            for p in sorted(cls_dir.iterdir()):
                if p.suffix.lower() in exts:
                    self.samples.append((p, self.class_to_idx[cls]))
        if not self.samples:
            raise RuntimeError(f"No images found under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            try:
                pil = Image.open(img_path).convert("RGB")
                img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            except Exception:
                img = np.zeros((224, 224, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(image=img)["image"]
        return img, label

    def get_class_weights(self) -> torch.Tensor:
        counts = torch.zeros(len(self.classes))
        for _, label in self.samples:
            counts[label] += 1
        weights = 1.0 / counts
        return weights / weights.sum()

    def get_sample_weights(self) -> list:
        class_w = self.get_class_weights()
        return [class_w[label].item() for _, label in self.samples]

    def class_distribution(self) -> Dict[str, int]:
        dist = {c: 0 for c in self.classes}
        for _, label in self.samples:
            dist[self.idx_to_class[label]] += 1
        return dist


# ──────────────────────────────────────────────
#  Train / Val / Test Split
# ──────────────────────────────────────────────

def split_dataset(augmented_dir: str, processed_dir: str,
                  classes: list, train_split: float = 0.70,
                  val_split: float = 0.15, seed: int = 42):
    random.seed(seed)
    aug_path  = Path(augmented_dir)
    proc_path = Path(processed_dir)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

    for split in ["train", "val", "test"]:
        for cls in classes:
            (proc_path / split / cls).mkdir(parents=True, exist_ok=True)

    split_info = {}
    for cls in classes:
        cls_dir = aug_path / cls
        if not cls_dir.exists():
            print(f"[WARN] {cls_dir} not found, skipping.")
            continue

        files = sorted([p for p in cls_dir.iterdir()
                        if p.suffix.lower() in exts])
        random.shuffle(files)

        n       = len(files)
        n_train = int(n * train_split)
        n_val   = int(n * val_split)

        splits = {
            "train": files[:n_train],
            "val":   files[n_train:n_train + n_val],
            "test":  files[n_train + n_val:],
        }
        split_info[cls] = {k: len(v) for k, v in splits.items()}

        for split_name, split_files in splits.items():
            dst_dir = proc_path / split_name / cls
            for src in split_files:
                shutil.copy2(src, dst_dir / src.name)

        print(f"  {cls:<8}: train={len(splits['train'])}"
              f"  val={len(splits['val'])}"
              f"  test={len(splits['test'])}")

    info_path = proc_path / "split_info.json"
    with open(info_path, "w") as f:
        json.dump(split_info, f, indent=2)
    print(f"\nSplit info saved to {info_path}")
    return split_info


# ──────────────────────────────────────────────
#  DataLoaders
# ──────────────────────────────────────────────

def build_dataloaders(processed_dir: str, classes: list,
                      image_size: int = 224, batch_size: int = 32,
                      num_workers: int = 4, use_sampler: bool = True):
    proc = Path(processed_dir)

    train_ds = RootstockDataset(str(proc / "train"),
                                get_train_transforms(image_size), classes)
    val_ds   = RootstockDataset(str(proc / "val"),
                                get_val_transforms(image_size),   classes)
    test_ds  = RootstockDataset(str(proc / "test"),
                                get_val_transforms(image_size),   classes)

    print("\nDataset sizes:")
    print(f"  Train : {len(train_ds):>5}  {train_ds.class_distribution()}")
    print(f"  Val   : {len(val_ds):>5}  {val_ds.class_distribution()}")
    print(f"  Test  : {len(test_ds):>5}  {test_ds.class_distribution()}")

    if use_sampler:
        sample_weights = train_ds.get_sample_weights()
        sampler = WeightedRandomSampler(sample_weights,
                                        len(sample_weights), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  sampler=sampler, num_workers=num_workers,
                                  pin_memory=True, drop_last=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  shuffle=True, num_workers=num_workers,
                                  pin_memory=True, drop_last=True)

    val_loader  = DataLoader(val_ds,  batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, train_ds.class_to_idx

