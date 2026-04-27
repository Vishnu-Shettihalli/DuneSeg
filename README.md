# DuneSeg - Desert Terrain Semantic Segmentation

Real-time semantic segmentation for off-road desert scene understanding using DeepLabV3+ with a pretrained ResNet-50 backbone.

## Features

- **DeepLabV3+ Architecture** with pretrained ResNet-50 encoder
- **6 Terrain Classes**: Sky, Sand/Dune, Rock, Vegetation, Shadow, Debris
- **Data Augmentation** via Albumentations (color jitter, flips, random crop, etc.)
- **Focal Loss** for handling class imbalance
- **Learning Rate Scheduling** with cosine annealing + warmup
- **Early Stopping** based on validation mIoU
- **Web App** with React frontend + Flask backend for inference
- **CPU-optimized** inference (no GPU required for deployment)
- **Firebase-ready** deployment configuration

## Project Structure

```
duneseg/
├── ml/                          # Machine Learning Pipeline
│   ├── train.py                 # Training script (single command)
│   ├── model.py                 # DeepLabV3+ model definition
│   ├── dataset.py               # Dataset & augmentation pipeline
│   ├── utils.py                 # Metrics, losses, utilities
│   ├── inference.py             # Single-image inference script
│   └── requirements.txt         # Python dependencies
├── backend/                     # Flask API Backend
│   ├── app.py                   # Flask inference server
│   └── requirements.txt         # Backend dependencies
├── src/                         # React Frontend
│   ├── App.tsx                  # Main app with upload + display
│   ├── components/
│   │   ├── DashboardView.tsx    # Project overview
│   │   ├── SegmenterView.tsx    # Image upload & segmentation
│   │   ├── TrainingView.tsx     # Training visualization
│   │   └── ReportView.tsx       # Technical report
│   ├── main.tsx
│   └── index.css
├── firebase.json                # Firebase hosting config
├── .firebaserc                  # Firebase project config
├── package.json                 # Frontend dependencies
└── README.md
```

## Quick Start

### 1. Train the Model

```bash
cd ml
pip install -r requirements.txt
python train.py --data_dir /path/to/dataset --epochs 100 --batch_size 8
```

Dataset structure expected:
```
dataset/
├── images/
│   ├── train/
│   └── val/
└── masks/
    ├── train/
    └── val/
```

Masks should be single-channel PNGs with pixel values 0-5 corresponding to class indices.

### 2. Run Inference (CLI)

```bash
python ml/inference.py --image path/to/image.jpg --model ml/checkpoints/best_model.pth
```

### 3. Run the Web App Locally

Backend:
```bash
cd backend
pip install -r requirements.txt
python app.py
```

Frontend:
```bash
npm install
npm run dev
```

### 4. Deploy to Firebase

```bash
npm run build
firebase deploy
```

## Model Details

| Component | Choice |
|-----------|--------|
| Backbone | ResNet-50 (ImageNet pretrained) |
| Decoder | DeepLabV3+ with ASPP |
| Loss | Focal Loss (γ=2.0) + Dice Loss |
| Optimizer | AdamW (lr=1e-3, weight_decay=1e-4) |
| Scheduler | Cosine Annealing with Warmup |
| Input Size | 512×512 |
| Classes | 6 (Sky, Sand, Rock, Vegetation, Shadow, Debris) |

## Target Metrics

- Mean IoU: 0.6+ (target)
- Pixel Accuracy: 80%+
- Inference Time: <1s on CPU

## License

Apache-2.0
