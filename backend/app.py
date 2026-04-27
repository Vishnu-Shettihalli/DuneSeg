"""
Flask backend for DuneSeg inference API.
Accepts an image, runs segmentation, returns the colored mask.

Usage:
    python app.py
    
Endpoints:
    POST /api/segment  - Upload image, get segmentation result
    GET  /api/health   - Health check
"""

import io
import os
import sys
import base64
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from PIL import Image

# Add ml directory to path for model imports
sys.path.insert(0, str(Path(__file__).parent.parent / "ml"))
from model import get_model
from dataset import NUM_CLASSES, CLASS_NAMES, CLASS_COLORS, get_val_transforms
from utils import colorize_mask

app = Flask(__name__)
CORS(app)

# Global model reference
_model = None
_device = None
_transform = None

MODEL_PATH = os.environ.get("MODEL_PATH", str(Path(__file__).parent.parent / "ml" / "checkpoints" / "best_model.pth"))
IMG_SIZE = int(os.environ.get("IMG_SIZE", "512"))


def get_model_instance():
    """Lazy-load the model on first request."""
    global _model, _device, _transform

    if _model is None:
        _device = torch.device("cpu")  # CPU-only for deployment
        print(f"Loading model from: {MODEL_PATH}")

        if not os.path.exists(MODEL_PATH):
            print(f"[WARN] Model file not found at {MODEL_PATH}. Using random weights for demo.")
            _model = get_model(num_classes=NUM_CLASSES, pretrained=True)
        else:
            _model = get_model(num_classes=NUM_CLASSES, pretrained=False)
            checkpoint = torch.load(MODEL_PATH, map_location=_device, weights_only=False)
            _model.load_state_dict(checkpoint["model_state_dict"])

        _model.to(_device)
        _model.eval()
        _transform = get_val_transforms(IMG_SIZE)
        print("Model loaded successfully!")

    return _model, _device, _transform


@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "model_loaded": _model is not None})


@app.route("/api/segment", methods=["POST"])
def segment():
    """
    Segment an uploaded image.
    
    Accepts:
        - multipart/form-data with 'image' file field
        - JSON with 'image' as base64-encoded data URL
    
    Returns:
        JSON with:
        - mask_image: base64-encoded colored segmentation mask (PNG)
        - overlay_image: base64-encoded overlay (PNG)
        - classes: list of detected classes with coverage percentages
        - inference_time_ms: processing time
    """
    model, device, transform = get_model_instance()

    # Parse input image
    image_rgb = None

    if request.content_type and "multipart/form-data" in request.content_type:
        # File upload
        if "image" not in request.files:
            return jsonify({"error": "No image file provided"}), 400
        file = request.files["image"]
        image_bytes = file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            return jsonify({"error": "Could not decode image"}), 400
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    elif request.is_json:
        # Base64 data URL
        data = request.get_json()
        image_data = data.get("image", "")
        if "base64," in image_data:
            image_data = image_data.split("base64,")[1]
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            return jsonify({"error": "Could not decode base64 image"}), 400
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    else:
        return jsonify({"error": "Unsupported content type"}), 400

    original_size = image_rgb.shape[:2]  # (H, W)

    # Preprocess
    augmented = transform(image=image_rgb)
    image_tensor = augmented["image"].unsqueeze(0).to(device)

    # Inference
    start = time.time()
    with torch.no_grad():
        logits = model(image_tensor)
        logits = F.interpolate(logits, size=original_size, mode="bilinear", align_corners=False)
        pred_mask = logits.argmax(dim=1).squeeze(0).cpu().numpy()
    inference_time = (time.time() - start) * 1000

    # Generate colored mask
    color_mask = colorize_mask(pred_mask)

    # Generate overlay
    overlay = cv2.addWeighted(image_rgb, 0.5, color_mask, 0.5, 0)

    # Encode results as base64 PNG
    def encode_image(img_array):
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode(".png", img_bgr)
        return base64.b64encode(buffer).decode("utf-8")

    mask_b64 = encode_image(color_mask)
    overlay_b64 = encode_image(overlay)

    # Compute class distribution
    total_pixels = pred_mask.size
    classes_info = []
    for cls_id, name in enumerate(CLASS_NAMES):
        count = int((pred_mask == cls_id).sum())
        coverage = count / total_pixels * 100
        if coverage > 0.1:
            classes_info.append({
                "id": cls_id,
                "name": name,
                "coverage": round(coverage, 1),
                "color": f"rgb({CLASS_COLORS[cls_id][0]},{CLASS_COLORS[cls_id][1]},{CLASS_COLORS[cls_id][2]})",
            })

    # Sort by coverage descending
    classes_info.sort(key=lambda x: x["coverage"], reverse=True)

    return jsonify({
        "mask_image": f"data:image/png;base64,{mask_b64}",
        "overlay_image": f"data:image/png;base64,{overlay_b64}",
        "classes": classes_info,
        "inference_time_ms": round(inference_time, 1),
        "image_size": {"width": original_size[1], "height": original_size[0]},
    })


if __name__ == "__main__":
    # Pre-load model on startup
    get_model_instance()
    port = int(os.environ.get("PORT", 5000))
    print(f"\nDuneSeg API running on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
