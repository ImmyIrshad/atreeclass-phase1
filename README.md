# 🍎 Apple Rootstock Classification

**Deep learning system for classifying High-Density Apple Tree rootstocks from images.**

Classifies four rootstock types: **M9 · M7 · MM111 · MM106**

---

## Project Structure

```
apple_rootstock/
├── config.yaml            # All hyperparameters & paths
├── requirements.txt       # Python dependencies
│
├── augment_dataset.py     # Dataset augmentation (500 → 3000+ images)
├── dataset.py             # PyTorch Dataset, DataLoaders, transforms
├── model.py               # EfficientNet-B3 model architecture
├── train.py               # Full training loop with scheduling
├── evaluate.py            # Metrics, confusion matrix, ROC curves
├── predict.py             # CLI inference for single images
├── app.py                 # Flask REST API
│
└── templates/
    └── index.html         # Web UI for drag-and-drop classification
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Your Dataset

Place your images in the following structure:

```
data/
└── raw/
    ├── M9/
    │   ├── img001.jpg
    │   └── ...
    ├── M7/
    │   └── ...
    ├── MM111/
    │   └── ...
    └── MM106/
        └── ...
```

### 3. Augment the Dataset

Expand ~500 images to ~3000+ images using diverse augmentations:

```bash
python augment_dataset.py --config config.yaml
```

This generates:
- Horizontal/vertical flips
- Random rotations (up to 35°)
- Brightness, contrast, saturation adjustments
- Elastic/grid distortions (simulates bark texture variation)
- Gaussian blur, sharpening, noise
- Random cropping and resizing
- Shadow and fog simulation (real-world field conditions)

Configurable via `config.yaml`:
```yaml
data:
  target_images_per_class: 800   # ~3200 total
```

### 4. Train the Model

```bash
python train.py --config config.yaml
```

**Two-phase training:**
- **Phase 1** (epochs 1–3): Freeze EfficientNet backbone, train classification head only
- **Phase 2** (epochs 4+): Unfreeze backbone with differential learning rates (10× lower for backbone)

Features:
- Label smoothing (reduces overconfidence)
- Cosine annealing LR with warm restarts
- Mixed precision (AMP) — 2× faster on GPU
- Weighted random sampling for class imbalance
- Early stopping (patience=10)
- Automatic best-model saving

Resume interrupted training:
```bash
python train.py --config config.yaml --resume checkpoints/epoch_020.pth
```

### 5. Evaluate

```bash
python evaluate.py --config config.yaml
```

Generates in `logs/`:
- `confusion_matrix.png` — raw counts + normalized heatmap
- `roc_curves.png` — per-class ROC with AUC scores
- `training_curves.png` — loss and accuracy history
- `evaluation_report.txt` — full classification report

### 6. Predict a Single Image

```bash
python predict.py --image my_rootstock.jpg
```

With test-time augmentation (more robust, slightly slower):
```bash
python predict.py --image my_rootstock.jpg --tta
```

### 7. Run the Web App

```bash
python app.py
```

Then open `templates/index.html` in your browser, or visit `http://localhost:5000`.

**API Endpoints:**

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | API liveness check |
| GET | `/classes` | List class names |
| POST | `/predict` | Single image prediction |
| POST | `/predict/batch` | Batch prediction (up to 16 images) |

**Example API call:**
```bash
curl -X POST http://localhost:5000/predict \
  -F "image=@rootstock_photo.jpg"
```

**Response:**
```json
{
  "predicted_class": "M9",
  "confidence": 0.9241,
  "confident": true,
  "top_predictions": [
    {"class": "M9",  "confidence": 0.9241},
    {"class": "M7",  "confidence": 0.0512}
  ],
  "all_probabilities": {
    "M9":   0.9241,
    "M7":   0.0512,
    "MM111": 0.0198,
    "MM106": 0.0049
  },
  "inference_ms": 23.4
}
```

---

## Model Architecture

```
Input (224×224×3)
    ↓
EfficientNet-B3 Backbone (pretrained on ImageNet)
    → 1536-dim feature vector
    ↓
Dropout(0.4)
Linear(1536 → 512)
BatchNorm1d
ReLU
Dropout(0.2)
    ↓
Linear(512 → 4)
    ↓
Softmax → [M9, M7, MM111, MM106]
```

**Why EfficientNet-B3?**
- Best accuracy/parameter trade-off for fine-grained visual classification
- 12M parameters — fast inference on CPU (< 50ms/image)
- Pretrained on ImageNet — excellent low-data transfer learning

---

## Rootstock Classes

| Class | Vigour | Tree Spacing | Precocity | Best Use |
|-------|--------|-------------|-----------|----------|
| **M9** | 25–35% | 1.0–1.5 m | Excellent (yr 2–3) | Intensive orchards |
| **M7** | 50–60% | 3–4 m | Good (yr 3–4) | Home orchards |
| **MM111** | 80–90% | 5–6 m | Slow (yr 5–7) | Difficult sites |
| **MM106** | 65–80% | 4–5 m | Good (yr 3–5) | Commercial orchards |

---

## Configuration (`config.yaml`)

Key parameters to tune:

```yaml
data:
  target_images_per_class: 800   # Increase for more augmented data
  image_size: 224                 # 260 or 300 for higher resolution

model:
  dropout: 0.4                    # Increase if overfitting
  freeze_epochs: 3               # More for very small datasets
  unfreeze_lr_ratio: 0.1         # Backbone LR / head LR

training:
  epochs: 50
  batch_size: 32                  # Reduce to 16 if GPU OOM
  learning_rate: 0.001
  patience: 10                    # Early stopping patience
```

---

## Tips for Better Results

1. **Collect more diverse images**: capture rootstocks from multiple angles, lighting conditions, and seasons
2. **Balance classes**: aim for equal image counts per class before augmentation
3. **Use higher resolution** (`image_size: 260` or `300`) if rootstock features are fine-grained
4. **Enable TTA** for production predictions (`--tta` flag or multiple forward passes)
5. **Monitor confusion matrix**: if M9/M7 are confused, collect images showing their distinctive features

---

## Requirements

- Python 3.9+
- PyTorch 2.0+
- CUDA GPU recommended (CPU works, ~5–10× slower training)
- 4 GB RAM minimum; 8 GB recommended
