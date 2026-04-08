"""
predict.py
----------
Quick CLI inference for Apple Rootstock Classification.

Usage:
    python predict.py --image path/to/rootstock.jpg
    python predict.py --image path/to/rootstock.jpg --model checkpoints/best_model.pth
    python predict.py --image path/to/rootstock.jpg --tta   # Test-time augmentation
"""

import argparse
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dataset import get_val_transforms, get_tta_transforms
from model import load_checkpoint

warnings.filterwarnings("ignore")


CLASSES = ["M9", "M7", "MM111", "MM106"]

CLASS_INFO = {
    "M9": {
        "vigour":  "25–35% (very dwarfing)",
        "spacing": "1.0–1.5 m (high-density)",
        "notes":   "Requires permanent staking. Excellent precocity.",
    },
    "M7": {
        "vigour":  "50–60% (semi-dwarfing)",
        "spacing": "3–4 m",
        "notes":   "Good anchorage. Tendency to produce suckers.",
    },
    "MM111": {
        "vigour":  "80–90% (vigorous)",
        "spacing": "5–6 m",
        "notes":   "Drought tolerant. Wide soil adaptability.",
    },
    "MM106": {
        "vigour":  "65–80% (semi-vigorous)",
        "spacing": "4–5 m",
        "notes":   "Good general-purpose rootstock. Susceptible to woolly aphid.",
    },
}


def load_image(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path)
    if img is None:
        try:
            pil = Image.open(image_path).convert("RGB")
            return np.array(pil)
        except Exception:
            raise ValueError(f"Cannot read image: {image_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@torch.no_grad()
def predict_single(model, image_path: str,
                   image_size: int = 224,
                   device=None,
                   use_tta: bool = False) -> dict:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    img = load_image(image_path)

    if use_tta:
        transforms = get_tta_transforms(image_size, n=5)
        probs_list = []
        for tfm in transforms:
            t = tfm(image=img)["image"].unsqueeze(0).to(device)
            logits = model(t)
            probs_list.append(F.softmax(logits, dim=-1).squeeze(0))
        probs = torch.stack(probs_list).mean(0).cpu()
    else:
        transform = get_val_transforms(image_size)
        t = transform(image=img)["image"].unsqueeze(0).to(device)
        logits = model(t)
        probs  = F.softmax(logits, dim=-1).squeeze(0).cpu()

    pred_idx   = probs.argmax().item()
    pred_class = CLASSES[pred_idx]
    confidence = probs[pred_idx].item()

    return {
        "predicted_class": pred_class,
        "confidence":      confidence,
        "all_probs": {CLASSES[i]: probs[i].item()
                      for i in range(len(CLASSES))},
    }


def print_result(result: dict, image_path: str, use_tta: bool):
    cls  = result["predicted_class"]
    conf = result["confidence"]
    info = CLASS_INFO.get(cls, {})

    bar_len = 30
    bar = "█" * int(conf * bar_len) + "░" * (bar_len - int(conf * bar_len))

    print("\n" + "═" * 55)
    print(f"  Apple Rootstock Classifier")
    print("═" * 55)
    print(f"  Image  : {Path(image_path).name}")
    print(f"  Mode   : {'TTA (5 augments)' if use_tta else 'Single pass'}")
    print("─" * 55)
    print(f"\n  ▶  Predicted Rootstock: {cls}")
    print(f"     Confidence: [{bar}] {conf*100:.1f}%")
    print()
    if conf < 0.60:
        print("  ⚠  Low confidence — consider reviewing manually")
    elif conf >= 0.90:
        print("  ✓  High confidence prediction")
    else:
        print("  ✓  Confident prediction")

    print("\n  All probabilities:")
    sorted_probs = sorted(result["all_probs"].items(),
                          key=lambda x: x[1], reverse=True)
    for c, p in sorted_probs:
        marker = "◀" if c == cls else "  "
        b = "█" * int(p * 20) + "░" * (20 - int(p * 20))
        print(f"    {c:<8} [{b}] {p*100:5.1f}% {marker}")

    if info:
        print("\n  Rootstock Profile:")
        print(f"    Vigour  : {info.get('vigour', '—')}")
        print(f"    Spacing : {info.get('spacing', '—')}")
        print(f"    Notes   : {info.get('notes', '—')}")

    print("\n" + "═" * 55)


def main():
    parser = argparse.ArgumentParser(
        description="Apple Rootstock — CLI Inference")
    parser.add_argument("--image",  required=True,
                        help="Path to rootstock image")
    parser.add_argument("--model",  default="checkpoints/best_model.pth",
                        help="Path to model checkpoint")
    parser.add_argument("--size",   type=int, default=224,
                        help="Image size (default: 224)")
    parser.add_argument("--tta",    action="store_true",
                        help="Use test-time augmentation")
    args = parser.parse_args()

    if not Path(args.model).exists():
        print(f"ERROR: Model not found at {args.model}")
        print("Train the model first with: python train.py")
        return

    if not Path(args.image).exists():
        print(f"ERROR: Image not found: {args.image}")
        return

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading model from {args.model} …")
    model, ckpt = load_checkpoint(args.model, device=device)
    model.eval()

    result = predict_single(
        model, args.image,
        image_size=args.size,
        device=device,
        use_tta=args.tta,
    )
    print_result(result, args.image, args.tta)


if __name__ == "__main__":
    main()
