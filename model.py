"""
model.py
--------
EfficientNet-B3 model for Apple Rootstock Classification.
Supports: training from scratch, fine-tuning, feature extraction.
"""

import torch
import torch.nn as nn
import timm
from pathlib import Path
from typing import Optional, Dict


# ──────────────────────────────────────────────
#  Model Definition
# ──────────────────────────────────────────────

class RootstockClassifier(nn.Module):
    """
    EfficientNet-B3 backbone with a custom classification head.

    Architecture:
        EfficientNet-B3 (pretrained on ImageNet-1k)
        → Global Average Pooling (built-in)
        → Dropout(p)
        → Linear(1536, 512)
        → BatchNorm1d(512)
        → ReLU
        → Dropout(p * 0.5)
        → Linear(512, num_classes)
    """

    def __init__(self,
                 num_classes: int = 4,
                 pretrained: bool = True,
                 dropout: float = 0.4):
        super().__init__()

        # Load backbone (features only — no classifier)
        self.backbone = timm.create_model(
            "efficientnet_b3",
            pretrained=pretrained,
            num_classes=0,          # Remove built-in head
            global_pool="avg",
        )
        feature_dim = self.backbone.num_features  # 1536 for EfficientNet-B3

        # Custom classification head
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(512, num_classes),
        )

        self.num_classes = num_classes
        self._initialize_head()

    def _initialize_head(self):
        """Kaiming init for linear layers in the head."""
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def freeze_backbone(self):
        """Freeze all backbone parameters (for head-only warm-up phase)."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self, lr_ratio: float = 0.1):
        """
        Unfreeze backbone. Returns backbone params with reduced LR.
        Usage: pass returned list as a param group to optimizer.
        """
        for param in self.backbone.parameters():
            param.requires_grad = True
        return {"params": self.backbone.parameters(),
                "lr_ratio": lr_ratio}

    def get_param_groups(self,
                         base_lr: float,
                         backbone_lr_ratio: float = 0.1):
        """
        Parameter groups with differential learning rates:
            - Backbone: base_lr * backbone_lr_ratio
            - Head    : base_lr
        """
        return [
            {"params": self.backbone.parameters(),
             "lr": base_lr * backbone_lr_ratio},
            {"params": self.head.parameters(),
             "lr": base_lr},
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)   # (B, 1536)
        logits   = self.head(features)  # (B, num_classes)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities."""
        with torch.no_grad():
            logits = self.forward(x)
        return torch.softmax(logits, dim=-1)


# ──────────────────────────────────────────────
#  Factory & Checkpoint Utilities
# ──────────────────────────────────────────────

def build_model(num_classes: int = 4,
                pretrained: bool = True,
                dropout: float = 0.4,
                device: Optional[torch.device] = None) -> RootstockClassifier:
    """Instantiate and move model to device."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = RootstockClassifier(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
    ).to(device)

    total  = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters()
                    if p.requires_grad)
    print(f"Model : EfficientNet-B3 | "
          f"Total params: {total/1e6:.1f}M | "
          f"Trainable: {trainable/1e6:.1f}M")
    return model


def save_checkpoint(model: RootstockClassifier,
                    optimizer,
                    epoch: int,
                    val_acc: float,
                    val_loss: float,
                    class_to_idx: Dict,
                    save_dir: str,
                    filename: str = "checkpoint.pth"):
    """Save full training checkpoint."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    path = Path(save_dir) / filename
    torch.save({
        "epoch":        epoch,
        "model_state":  model.state_dict(),
        "optim_state":  optimizer.state_dict(),
        "val_acc":      val_acc,
        "val_loss":     val_loss,
        "class_to_idx": class_to_idx,
        "num_classes":  model.num_classes,
    }, path)
    return path


def load_checkpoint(path: str,
                    model: Optional[RootstockClassifier] = None,
                    device: Optional[torch.device] = None):
    """Load a checkpoint. Returns (model, checkpoint_dict)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(path, map_location=device)

    if model is None:
        model = RootstockClassifier(
            num_classes=ckpt.get("num_classes", 4)
        ).to(device)

    model.load_state_dict(ckpt["model_state"])
    return model, ckpt


def export_onnx(model: RootstockClassifier,
                save_path: str,
                image_size: int = 224,
                device: Optional[torch.device] = None):
    """Export model to ONNX format for deployment."""
    import torch.onnx
    if device is None:
        device = torch.device("cpu")

    model = model.to(device).eval()
    dummy = torch.randn(1, 3, image_size, image_size, device=device)

    torch.onnx.export(
        model, dummy, save_path,
        export_params=True,
        opset_version=13,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={
            "image":  {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        verbose=False,
    )
    print(f"ONNX model exported to: {save_path}")
