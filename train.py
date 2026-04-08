"""
train.py
--------
Main training script for Apple Rootstock Classification.
Features:
  - Two-phase training (head warm-up → full fine-tune)
  - Cosine annealing LR scheduler with warm restarts
  - Label smoothing cross-entropy loss
  - Early stopping
  - Mixed precision (AMP) training
  - Detailed logging and checkpoint saving

Usage:
    python train.py --config config.yaml
    python train.py --config config.yaml --resume checkpoints/checkpoint.pth
"""

import os
import yaml
import time
import random
import argparse
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from dataset import build_dataloaders, split_dataset
from model import build_model, save_checkpoint, load_checkpoint

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────
#  Utilities
# ──────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0.0

    def update(self, val: float, n: int = 1):
        self.val   = val
        self.sum  += val * n
        self.count += n
        self.avg   = self.sum / self.count


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best_loss = float("inf")
        self.stop      = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        return self.stop


class MetricLogger:
    def __init__(self, log_dir: str, run_name: str):
        self.log_dir  = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"{run_name}.csv"
        self.history: Dict[str, list] = {}
        # Write CSV header
        with open(self.log_path, "w") as f:
            f.write("epoch,train_loss,train_acc,val_loss,val_acc,lr\n")

    def log(self, epoch: int, train_loss: float, train_acc: float,
            val_loss: float, val_acc: float, lr: float):
        for k, v in [("epoch", epoch), ("train_loss", train_loss),
                     ("train_acc", train_acc), ("val_loss", val_loss),
                     ("val_acc", val_acc), ("lr", lr)]:
            self.history.setdefault(k, []).append(v)

        with open(self.log_path, "a") as f:
            f.write(f"{epoch},{train_loss:.5f},{train_acc:.4f},"
                    f"{val_loss:.5f},{val_acc:.4f},{lr:.7f}\n")


# ──────────────────────────────────────────────
#  Loss
# ──────────────────────────────────────────────

class LabelSmoothingCrossEntropy(nn.Module):
    """Cross-entropy with label smoothing to reduce overconfidence."""
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred: torch.Tensor,
                target: torch.Tensor) -> torch.Tensor:
        n_classes = pred.size(-1)
        log_prob  = torch.log_softmax(pred, dim=-1)
        nll_loss  = -log_prob.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss  = nll_loss.squeeze(1)
        smooth_loss = -log_prob.mean(dim=-1)
        loss = ((1.0 - self.smoothing) * nll_loss
                + self.smoothing / n_classes * smooth_loss)
        return loss.mean()


# ──────────────────────────────────────────────
#  Train / Validate One Epoch
# ──────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer,
                scaler, device, epoch: int) -> Tuple[float, float]:
    model.train()
    loss_m = AverageMeter()
    acc_m  = AverageMeter()

    pbar = tqdm(loader, desc=f"  Epoch {epoch:>3} [Train]",
                leave=False, ncols=90)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=scaler.is_enabled()):
            logits = model(images)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        bs   = images.size(0)
        preds = logits.argmax(dim=1)
        acc  = (preds == labels).float().mean().item()
        loss_m.update(loss.item(), bs)
        acc_m.update(acc, bs)

        pbar.set_postfix(loss=f"{loss_m.avg:.4f}",
                         acc=f"{acc_m.avg:.3f}")

    return loss_m.avg, acc_m.avg


@torch.no_grad()
def validate_epoch(model, loader, criterion,
                   device) -> Tuple[float, float]:
    model.eval()
    loss_m = AverageMeter()
    acc_m  = AverageMeter()

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss   = criterion(logits, labels)

        bs    = images.size(0)
        preds = logits.argmax(dim=1)
        acc   = (preds == labels).float().mean().item()
        loss_m.update(loss.item(), bs)
        acc_m.update(acc, bs)

    return loss_m.avg, acc_m.avg


# ──────────────────────────────────────────────
#  Main Training Function
# ──────────────────────────────────────────────

def train(cfg: dict, resume: Optional[str] = None):
    set_seed(cfg["training"]["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Device: {device}")

    # ── Data
    classes = cfg["data"]["classes"]
    print("\nSplitting dataset …")
    split_dataset(
        augmented_dir=cfg["data"]["augmented_dir"],
        processed_dir=cfg["data"]["processed_dir"],
        classes=classes,
        train_split=cfg["data"]["train_split"],
        val_split=cfg["data"]["val_split"],
        seed=cfg["training"]["seed"],
    )

    train_loader, val_loader, test_loader, class_to_idx = build_dataloaders(
        processed_dir=cfg["data"]["processed_dir"],
        classes=classes,
        image_size=cfg["data"]["image_size"],
        batch_size=cfg["training"]["batch_size"],
        num_workers=min(4, os.cpu_count() or 1),
    )

    # ── Model
    model = build_model(
        num_classes=cfg["model"]["num_classes"],
        pretrained=cfg["model"]["pretrained"],
        dropout=cfg["model"]["dropout"],
        device=device,
    )

    # ── Loss
    criterion = LabelSmoothingCrossEntropy(smoothing=0.1)

    # ── Phase 1: Freeze backbone, train head only
    freeze_epochs = cfg["model"]["freeze_epochs"]
    model.freeze_backbone()
    print(f"\nPhase 1: Training head only for {freeze_epochs} epochs …")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    scaler       = GradScaler(enabled=(device.type == "cuda"))
    early_stop   = EarlyStopping(patience=cfg["training"]["patience"])
    run_name     = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    logger       = MetricLogger(cfg["training"]["log_dir"], run_name)
    save_dir     = cfg["training"]["save_dir"]
    epochs       = cfg["training"]["epochs"]

    best_val_acc  = 0.0
    start_epoch   = 1

    # Resume from checkpoint
    if resume and Path(resume).exists():
        print(f"\nResuming from {resume} …")
        model, ckpt = load_checkpoint(resume, model, device)
        start_epoch  = ckpt["epoch"] + 1
        best_val_acc = ckpt["val_acc"]
        print(f"  Resumed at epoch {start_epoch-1}"
              f" | best val_acc = {best_val_acc:.4f}")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )

    print(f"\n{'='*60}")
    print(f"  Training: {epochs} epochs | "
          f"batch={cfg['training']['batch_size']} | "
          f"lr={cfg['training']['learning_rate']}")
    print(f"{'='*60}")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()

        # ── Phase 2: Unfreeze backbone after freeze_epochs
        if epoch == freeze_epochs + 1:
            print(f"\n  → Phase 2: Unfreezing backbone with lr_ratio="
                  f"{cfg['model']['unfreeze_lr_ratio']}")
            param_groups = model.get_param_groups(
                base_lr=cfg["training"]["learning_rate"],
                backbone_lr_ratio=cfg["model"]["unfreeze_lr_ratio"],
            )
            optimizer = torch.optim.AdamW(
                param_groups,
                weight_decay=cfg["training"]["weight_decay"],
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=15, T_mult=2, eta_min=1e-7
            )

        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer,
            scaler, device, epoch)

        val_loss, val_acc = validate_epoch(
            model, val_loader, criterion, device)

        scheduler.step()
        lr = optimizer.param_groups[-1]["lr"]
        elapsed = time.time() - t0

        logger.log(epoch, train_loss, train_acc, val_loss, val_acc, lr)

        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            marker = "  ★ best"
            save_checkpoint(
                model, optimizer, epoch, val_acc, val_loss,
                class_to_idx, save_dir, "best_model.pth")

        if epoch % 5 == 0:
            save_checkpoint(
                model, optimizer, epoch, val_acc, val_loss,
                class_to_idx, save_dir, f"epoch_{epoch:03d}.pth")

        print(
            f"  E{epoch:03d} | "
            f"TL={train_loss:.4f} TA={train_acc:.4f} | "
            f"VL={val_loss:.4f} VA={val_acc:.4f} | "
            f"LR={lr:.2e} | {elapsed:.1f}s{marker}"
        )

        if early_stop(val_loss):
            print(f"\n  Early stopping triggered at epoch {epoch}")
            break

    print(f"\n{'='*60}")
    print(f"  Training complete. Best val accuracy: {best_val_acc:.4f}")
    print(f"  Best model saved to: {save_dir}/best_model.pth")
    print(f"{'='*60}")

    return model, class_to_idx


# ──────────────────────────────────────────────
#  Entry Point
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train Apple Rootstock Classifier")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    train(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
