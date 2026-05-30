# RF-DETR for TORSO-21 RoboCup Tracking

This repository contains the end-to-end pipeline required to configure, parse, and train a Real-Time Detection Transformer (RF-DETR) specifically formatted for the [TORSO-21 Dataset](https://github.com/bit-bots/TORSO_21_dataset).

## Quickstart Guide

### 1. Install dependencies
```bash
pip install torch torchvision ultralytics roboflow PyYAML poetry
```

### 2. Download Real-World Dataset
```bash
git clone https://github.com/bit-bots/TORSO_21_dataset.git
cd TORSO_21_dataset
poetry install --without=dev --no-root
poetry run ./scripts/download_dataset.py --reality
cd ..
```

### 3. Setup Structure & Run Parsing
Map the custom YAML labels to native YOLO format and structure the dataset layout explicitly.
```bash
# Safely symlink images
mkdir -p dataset/train dataset/test
find TORSO_21_dataset/data/reality/train/images -type f -exec ln -s $(pwd)/{} dataset/train/ \;
find TORSO_21_dataset/data/reality/test/images -type f -exec ln -s $(pwd)/{} dataset/test/ \;

# Convert & structure
python convert_to_coco.py --yaml TORSO_21_dataset/data/reality/train/annotations.yaml --output dataset/train/_annotations.coco.json
python convert_to_coco.py --yaml TORSO_21_dataset/data/reality/test/annotations.yaml --output dataset/test/_annotations.coco.json
python convert_to_yolo.py
```

### 4. Train Model
Leverages standard Ultralytics RT-DETR backbones.
```bash
python train.py
```

### 5. Validate Output
Inference scripts available for sample generation:
* `python test_inference.py`: Output a single image prediction loop.
* `python test_inference_grid.py`: Output a diverse 3x3 prediction grid comparison.
