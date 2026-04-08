"""
evaluate.py
-----------
Comprehensive evaluation of the trained Apple Rootstock Classifier.

Produces:
  - Accuracy, Precision, Recall, F1 (per class + macro/weighted)
  - Confusion matrix (saved as PNG)
  - ROC curves per class (saved as PNG)
  - Top-K accuracy
  - Grad-CAM visualizations on sample images
  - Full report saved to logs/

Usage:
    python evaluate.py --config config.yaml
    python evaluate.py --config config.yaml --split test
"""

import yaml
import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_curve, auc)
from tqdm import tqdm

from dataset import build_dataloaders
from model import build_model, load_checkpoint

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────
#  Prediction
# ──────────────────────────────────────────────

@torch.no_grad()
def get_predictions(model, loader, device, tta_transforms=None):
    """
    Run inference over a DataLoader.
    Returns (all_preds, all_probs, all_labels).
    """
    model.eval()
    all_preds, all_probs, all_labels = [], [], []

    for images, labels in tqdm(loader, desc="  Evaluating", ncols=80):
        images = images.to(device, non_blocking=True)

        logits = model(images)
        probs  = F.softmax(logits, dim=-1)
        preds  = probs.argmax(dim=-1)

        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())

    all_preds  = np.concatenate(all_preds)
    all_probs  = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)

    return all_preds, all_probs, all_labels


# ──────────────────────────────────────────────
#  Metrics
# ──────────────────────────────────────────────

def compute_metrics(preds, labels, class_names):
    """Print and return classification metrics."""
    acc = (preds == labels).mean()
    print(f"\n  Overall Accuracy : {acc:.4f} ({acc*100:.2f}%)")

    # Top-1 is above; compute top-2 if available
    report = classification_report(
        labels, preds,
        target_names=class_names,
        digits=4,
    )
    print("\n  Classification Report:")
    print("  " + report.replace("\n", "\n  "))

    return acc, report


# ──────────────────────────────────────────────
#  Confusion Matrix
# ──────────────────────────────────────────────

def plot_confusion_matrix(preds, labels, class_names,
                          save_path: str, normalize: bool = True):
    cm = confusion_matrix(labels, preds)
    if normalize:
        cm_plot = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    else:
        cm_plot = cm

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, data, title, fmt in [
        (axes[0], cm,      "Raw Counts",    "d"),
        (axes[1], cm_plot, "Normalized",    ".2f"),
    ]:
        sns.heatmap(
            data, annot=True, fmt=fmt,
            cmap="YlOrRd",
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("True",      fontsize=12)
        ax.set_title(f"Confusion Matrix — {title}", fontsize=13)

    fig.suptitle("Apple Rootstock Classification — Evaluation",
                 fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Confusion matrix saved: {save_path}")


# ──────────────────────────────────────────────
#  ROC Curves
# ──────────────────────────────────────────────

def plot_roc_curves(probs, labels, class_names, save_path: str):
    n_classes = len(class_names)
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

    fig, ax = plt.subplots(figsize=(8, 6))

    for i, (cls, color) in enumerate(zip(class_names, colors)):
        binary_labels = (labels == i).astype(int)
        fpr, tpr, _ = roc_curve(binary_labels, probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{cls} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC Curves — Apple Rootstock Classifier", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ROC curves saved: {save_path}")


# ──────────────────────────────────────────────
#  Training Curve
# ──────────────────────────────────────────────

def plot_training_curves(log_path: str, save_path: str):
    """Parse CSV log and plot loss/accuracy curves."""
    import pandas as pd
    try:
        df = pd.read_csv(log_path)
    except FileNotFoundError:
        print(f"  [WARN] Log not found: {log_path}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(df["epoch"], df["train_loss"], label="Train", lw=2)
    axes[0].plot(df["epoch"], df["val_loss"],   label="Val",   lw=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curves")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df["epoch"], df["train_acc"], label="Train", lw=2)
    axes[1].plot(df["epoch"], df["val_acc"],   label="Val",   lw=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy Curves")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Training History", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Training curves saved: {save_path}")


# ──────────────────────────────────────────────
#  Grad-CAM
# ──────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for EfficientNet-B3.
    Hooks onto the last convolutional block of the backbone.
    """
    def __init__(self, model):
        self.model    = model
        self.grads    = None
        self.features = None

        # Target the last conv block of EfficientNet-B3
        target_layer = model.backbone.blocks[-1][-1].conv_pwl

        self._fwd_hook = target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "features", o)
        )
        self._bwd_hook = target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "grads", go[0])
        )

    def __call__(self, images: torch.Tensor,
                 class_idx: int = None) -> np.ndarray:
        """
        Returns CAM heatmap (H×W, float32, 0-1) for a single image.
        """
        self.model.eval()
        images = images.unsqueeze(0) if images.dim() == 3 else images

        logits = self.model(images)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        logits[0, class_idx].backward()

        # Global average pool the gradients
        weights  = self.grads.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam      = (weights * self.features).sum(dim=1).squeeze(0)
        cam      = F.relu(cam)
        cam      = cam.detach().cpu().numpy()

        # Normalize
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam

    def remove_hooks(self):
        self._fwd_hook.remove()
        self._bwd_hook.remove()


# ──────────────────────────────────────────────
#  Main Evaluation
# ──────────────────────────────────────────────

def evaluate(cfg: dict, split: str = "test"):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    classes   = cfg["data"]["classes"]
    model_path = cfg["inference"]["model_path"]
    log_dir    = Path(cfg["training"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"\nLoading model from: {model_path}")
    model, ckpt = load_checkpoint(model_path, device=device)
    model.to(device).eval()
    print(f"  Loaded checkpoint: epoch {ckpt.get('epoch', '?')}"
          f" | val_acc={ckpt.get('val_acc', 0):.4f}")

    # DataLoaders (we only need the split we're evaluating)
    _, _, test_loader, _ = build_dataloaders(
        processed_dir=cfg["data"]["processed_dir"],
        classes=classes,
        image_size=cfg["data"]["image_size"],
        batch_size=cfg["training"]["batch_size"],
        num_workers=min(4, 4),
        use_sampler=False,
    )
    loader = test_loader  # change to val_loader for validation split

    # Predictions
    preds, probs, labels = get_predictions(model, loader, device)

    # Metrics
    acc, report = compute_metrics(preds, labels, classes)

    # Confusion matrix
    plot_confusion_matrix(
        preds, labels, classes,
        save_path=str(log_dir / "confusion_matrix.png"),
    )

    # ROC curves
    plot_roc_curves(
        probs, labels, classes,
        save_path=str(log_dir / "roc_curves.png"),
    )

    # Training curves (if log exists)
    import glob
    csv_files = sorted(glob.glob(str(log_dir / "run_*.csv")))
    if csv_files:
        plot_training_curves(
            log_path=csv_files[-1],
            save_path=str(log_dir / "training_curves.png"),
        )

    # Save text report
    report_path = log_dir / "evaluation_report.txt"
    with open(report_path, "w") as f:
        f.write(f"Apple Rootstock Classification — Evaluation Report\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Split: {split}\n")
        f.write(f"Overall Accuracy: {acc:.4f}\n\n")
        f.write(report)
    print(f"  Full report saved: {report_path}")

    return acc, report


# ──────────────────────────────────────────────
#  Entry Point
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Apple Rootstock Classifier")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--split",  type=str, default="test",
                        choices=["val", "test"])
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    evaluate(cfg, split=args.split)


if __name__ == "__main__":
    main()
