# PCB Soldering Defect Detection with YOLO and Active Learning

End-to-end, production-oriented pipeline for detecting PCB soldering defects under small-sample constraints. Built on PyTorch + YOLOv8, with heavy augmentations, active learning via Label Studio, REST API serving, Docker deployment, and pytest-based sanity checks.

## Features
- YOLOv8-based detection tuned for small datasets (transfer learning + early stopping + freeze options).
- Albumentations-heavy augmentation pipeline to boost generalization from tens to hundreds of images.
- Active learning loop with uncertainty sampling and Label Studio integration to prioritize the most informative unlabeled images.
- FastAPI REST API for online inference (image upload) with optional annotated image return.
- Dockerized deployment for reproducible serving.
- Basic pytest cases for dataset loading, model wrapper, and API health/inference.

## Problem Definition
PCB soldering defect detection is modeled as an object detection task. Typical classes (default, configurable in `configs/train_config.yaml`):
- `missing_component`, `solder_bridge`, `misalignment`, `tombstoning`, `polarity_error`, `cold_solder`

Constraints:
- Small number of labeled images (tens to a few hundreds).
- Need robust generalization via augmentation and transfer learning.
- Near real-time inference with lightweight YOLO variants.
- Industrial reliability: clear logging, deterministic configs, tests.

## Repository Structure
```
configs/
  train_config.yaml
data/
  raw/images/
  raw/labelstudio_exports/
  processed/images/
  processed/labels_yolo/
  unlabeled/
  splits/train.txt|val.txt|test.txt
src/
  data/augmentations.py|dataset.py
  models/pcb_detector.py
  active_learning/uncertainty_sampling.py|select_samples.py|labelstudio_client.py
  api/server.py
  utils/logging_utils.py|visualization.py
tools/
  export_from_label_studio.py
  labelstudio_to_yolo.py
  create_splits.py
train.py | evaluate.py | infer.py | active_learning.py
tests/
  test_dataset.py | test_pcb_detector.py | test_api.py
Dockerfile | requirements.txt | LICENSE | README.md
```

## Getting Started
### Prerequisites
- Python 3.9, pip, git
- Optional CUDA GPU for faster training/inference
- Label Studio (for active learning and annotation)

### Installation
```bash
git clone https://github.com/yourname/pcb-defect-detection.git
cd pcb-defect-detection
pip install -r requirements.txt
```

### Dataset Preparation
1. Place raw images in `data/raw/images/`.
2. Label via Label Studio; export JSON to `data/raw/labelstudio_exports/`.
3. Convert to YOLO format:
   ```bash
   python tools/labelstudio_to_yolo.py --export data/raw/labelstudio_exports/export.json \
     --images-root data/raw/images --out-images data/processed/images --out-labels data/processed/labels_yolo
   ```
4. Create splits:
   ```bash
   python tools/create_splits.py --images-dir data/processed/images --out-dir data/splits
   ```

### Training
```bash
python train.py --config configs/train_config.yaml
```

### Evaluation
```bash
python evaluate.py --config configs/train_config.yaml
```

### Inference (CLI)
```bash
python infer.py --source data/processed/images --config configs/train_config.yaml --weights yolov8n.pt
```

### FastAPI Server
```bash
uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
```
- `GET /health` → health check  
- `POST /infer/image` (multipart file) → JSON detections, optional base64 annotated image (`return_image=true`)

### Docker
```bash
docker build -t pcb-defect-detection .
docker run -p 8000:8000 pcb-defect-detection
```
Call API:
```bash
curl -X POST "http://localhost:8000/infer/image" -F "file=@data/processed/images/sample.jpg"
```

## Active Learning with Label Studio
1. Train initial model on small labeled set.
2. Place unlabeled images in `data/unlabeled/`.
3. Run active learning selection:
   ```bash
   python active_learning.py --config configs/train_config.yaml
   ```
   - Runs inference on unlabeled pool.
   - Computes uncertainty (margin/entropy/least confidence).
   - Selects top-K most uncertain and pushes them to Label Studio.
4. Label in Label Studio.
5. Export labeled tasks:
   ```bash
   python tools/export_from_label_studio.py --url http://localhost:8080 --token YOUR_TOKEN --project 1 --out data/raw/labelstudio_exports
   ```
6. Convert to YOLO, update splits, retrain.

## Model Choice & Small-Sample Strategy
- **YOLOv8n** (default) chosen for its speed and strong transfer learning from COCO.
- Small-sample tips embedded in config:
  - Freeze early layers (`freeze`), early stopping (`patience`).
  - Conservative learning rate (`lr0`), weight decay.
  - Heavy but safe augmentations (`albumentations` in `src/data/augmentations.py`).
  - Active learning loop to grow data efficiently.

## Configuration
Key fields in `configs/train_config.yaml`:
- `model`: `name` (weights), `device`, `imgsz`, `epochs`, `batch`, `lr0`, `patience`, `freeze`.
- `data`: paths to `train/val/test` split files, `nc`, `names`.
- `augmentation`: toggles for YOLO built-ins; Albumentations handled in `src/data/augmentations.py`.
- `active_learning`: unlabeled pool path, selection count/method, Label Studio URL/token/project.

## Testing
Run quick sanity tests:
```bash
pytest tests/
```

## Architecture Overview
- **Data pipeline**: Label Studio → `tools/labelstudio_to_yolo.py` → YOLO-format images/labels → `tools/create_splits.py`.
- **Training/Evaluation**: `src/models/pcb_detector.py` wraps YOLOv8 train/val; configured via YAML.
- **Active Learning**: `active_learning.py` uses uncertainty sampling (`src/active_learning/uncertainty_sampling.py`) and Label Studio client to request new labels.
- **Inference API**: `src/api/server.py` exposes REST endpoints using the same model wrapper; visualization helpers in `src/utils/visualization.py`.

## License
MIT License (see `LICENSE`).
