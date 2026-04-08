"""
app.py
------
Flask REST API for Apple Rootstock Classification inference.

Endpoints:
    POST /predict        — Upload image, get prediction + confidence
    POST /predict/batch  — Upload multiple images (up to 16)
    GET  /health         — Liveness check
    GET  /classes        — List class names and indices

Usage:
    python app.py
    python app.py --config config.yaml --port 5000
"""

import io
import os
import time
import yaml
import base64
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from flask import Flask, request, jsonify
from flask_cors import CORS

from model import load_checkpoint

# ──────────────────────────────────────────────
#  Logging
# ──────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
#  App Factory
# ──────────────────────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp",
                      ".tiff", ".tif", ".webp"}


def create_app(cfg: dict) -> Flask:
    app = Flask(__name__)
    CORS(app)

    max_mb = cfg["flask"].get("max_content_length_mb", 16)
    app.config["MAX_CONTENT_LENGTH"] = max_mb * 1024 * 1024

    # ── Load model at startup
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    model_path = cfg["inference"]["model_path"]

    if not Path(model_path).exists():
        logger.warning(f"Model not found at {model_path}. "
                       "Inference will fail until model is trained.")
        app.model  = None
        app.device = device
    else:
        logger.info(f"Loading model from {model_path} …")
        model, ckpt = load_checkpoint(model_path, device=device)
        model.eval()
        app.model  = model
        app.device = device
        logger.info(f"Model ready. "
                    f"(epoch={ckpt.get('epoch', '?')}, "
                    f"val_acc={ckpt.get('val_acc', 0):.4f})")

    app.classes = cfg["data"]["classes"]
    app.idx_to_class = {i: c for i, c in enumerate(app.classes)}
    app.image_size   = cfg["data"]["image_size"]
    app.confidence_threshold = cfg["inference"]["confidence_threshold"]
    app.top_k = cfg["inference"].get("top_k", 2)

    # ── Preprocessing
    app.transform = A.Compose([
        A.Resize(height=app.image_size, width=app.image_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

    # ──────────────────────────────────────────
    #  Helpers
    # ──────────────────────────────────────────

    def allowed_file(filename: str) -> bool:
        return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS

    def decode_image(file_bytes: bytes) -> Optional[np.ndarray]:
        """Decode raw bytes to a NumPy RGB image."""
        try:
            arr  = np.frombuffer(file_bytes, np.uint8)
            img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("cv2 returned None")
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        except Exception:
            try:
                img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
                return np.array(img)
            except Exception as e:
                logger.error(f"Image decode error: {e}")
                return None

    def preprocess(img: np.ndarray) -> torch.Tensor:
        result = app.transform(image=img)["image"]
        return result.unsqueeze(0)  # (1, 3, H, W)

    @torch.no_grad()
    def run_inference(tensor: torch.Tensor) -> Dict:
        """Run model, return prediction dict."""
        tensor  = tensor.to(app.device)
        logits  = app.model(tensor)
        probs   = F.softmax(logits, dim=-1).squeeze(0).cpu()

        top_k   = min(app.top_k, len(app.classes))
        top_probs, top_idxs = probs.topk(top_k)

        pred_idx   = top_idxs[0].item()
        pred_class = app.idx_to_class[pred_idx]
        confidence = top_probs[0].item()

        # All class probabilities
        all_probs = {
            app.idx_to_class[i]: round(probs[i].item(), 4)
            for i in range(len(app.classes))
        }

        # Top-K results
        top_results = [
            {
                "class":      app.idx_to_class[top_idxs[i].item()],
                "confidence": round(top_probs[i].item(), 4),
            }
            for i in range(top_k)
        ]

        return {
            "predicted_class": pred_class,
            "confidence":      round(confidence, 4),
            "confident":       confidence >= app.confidence_threshold,
            "top_predictions": top_results,
            "all_probabilities": all_probs,
        }

    # ──────────────────────────────────────────
    #  Routes
    # ──────────────────────────────────────────

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({
            "status":      "ok",
            "model_ready": app.model is not None,
            "device":      str(app.device),
            "classes":     app.classes,
        })

    @app.route("/classes", methods=["GET"])
    def classes():
        return jsonify({
            "classes":     app.classes,
            "num_classes": len(app.classes),
            "class_to_idx": {c: i for i, c in enumerate(app.classes)},
        })

    @app.route("/predict", methods=["POST"])
    def predict():
        """
        Accepts multipart/form-data with key 'image',
        OR application/json with key 'image_base64'.
        """
        t0 = time.time()

        if app.model is None:
            return jsonify({"error": "Model not loaded."}), 503

        # ── Parse input
        img_np = None

        if request.content_type and "multipart" in request.content_type:
            if "image" not in request.files:
                return jsonify({"error": "No 'image' file in request."}), 400
            f = request.files["image"]
            if not allowed_file(f.filename):
                return jsonify({
                    "error": f"Unsupported file type: {f.filename}"}), 400
            img_np = decode_image(f.read())

        elif request.is_json:
            data = request.get_json()
            if "image_base64" not in data:
                return jsonify({"error": "Missing 'image_base64' key."}), 400
            try:
                raw = base64.b64decode(data["image_base64"])
                img_np = decode_image(raw)
            except Exception as e:
                return jsonify({"error": f"Base64 decode error: {e}"}), 400
        else:
            return jsonify({
                "error": "Send multipart/form-data or JSON with image_base64"
            }), 400

        if img_np is None:
            return jsonify({"error": "Could not decode image."}), 400

        # ── Inference
        try:
            tensor = preprocess(img_np)
            result = run_inference(tensor)
        except Exception as e:
            logger.exception("Inference error")
            return jsonify({"error": f"Inference failed: {e}"}), 500

        result["inference_ms"] = round((time.time() - t0) * 1000, 1)
        return jsonify(result)

    @app.route("/predict/batch", methods=["POST"])
    def predict_batch():
        """Accept multiple images (max 16) in one request."""
        t0 = time.time()

        if app.model is None:
            return jsonify({"error": "Model not loaded."}), 503

        files = request.files.getlist("images")
        if not files:
            return jsonify({"error": "No 'images' files in request."}), 400
        if len(files) > 16:
            return jsonify({"error": "Max 16 images per batch."}), 400

        results = []
        tensors = []
        valid_files = []

        for f in files:
            if not allowed_file(f.filename):
                results.append({
                    "filename": f.filename,
                    "error": "Unsupported file type"
                })
                continue
            img_np = decode_image(f.read())
            if img_np is None:
                results.append({
                    "filename": f.filename,
                    "error": "Decode failed"
                })
                continue
            tensors.append(preprocess(img_np))
            valid_files.append(f.filename)

        if tensors:
            batch = torch.cat(tensors, dim=0).to(app.device)
            with torch.no_grad():
                logits = app.model(batch)
                probs  = F.softmax(logits, dim=-1).cpu()

            for i, fname in enumerate(valid_files):
                p = probs[i]
                pred_idx   = p.argmax().item()
                pred_class = app.idx_to_class[pred_idx]
                confidence = p[pred_idx].item()
                all_probs  = {
                    app.idx_to_class[j]: round(p[j].item(), 4)
                    for j in range(len(app.classes))
                }
                results.append({
                    "filename":        fname,
                    "predicted_class": pred_class,
                    "confidence":      round(confidence, 4),
                    "confident":       confidence >= app.confidence_threshold,
                    "all_probabilities": all_probs,
                })

        total_ms = round((time.time() - t0) * 1000, 1)
        return jsonify({
            "results":    results,
            "batch_size": len(valid_files),
            "total_inference_ms": total_ms,
        })

    return app


# ──────────────────────────────────────────────
#  Entry Point
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Apple Rootstock Classifier API")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--port",   type=int, default=None)
    parser.add_argument("--host",   type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    host  = args.host  or cfg["flask"]["host"]
    port  = args.port  or cfg["flask"]["port"]
    debug = cfg["flask"]["debug"]

    logger.info(f"Starting Apple Rootstock Classifier API on {host}:{port}")
    app = create_app(cfg)
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
