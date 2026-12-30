"""Application configuration, file paths, edge limits, and bundled demo samples."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = BASE_DIR / "datasets" / "Input"

MODEL_PATH = Path(
    os.getenv("MODEL_FILE", str(BASE_DIR / "saved_model" / "facecount.tflite"))
)
# Default [0, 1] RGB scaling for calibrated MobileNetV2 & legacy models; override via MODEL_INPUT_SCALE if needed
MODEL_INPUT_SCALE = float(os.getenv("MODEL_INPUT_SCALE", str(1.0 / 255.0)))
DETECTOR_PATH = Path(
    os.getenv(
        "DETECTOR_FILE",
        str(BASE_DIR / "saved_model" / "face_detection_yunet_2023mar.onnx"),
    )
)
DATA_CONTRACT_PATH = Path(
    os.getenv("DATA_CONTRACT_FILE", str(BASE_DIR / "data_contract.json"))
)
DEFAULT_CANONICAL_LANDMARKS_NORM: list[list[float]] = [
    [0.267545, 0.396102],
    [0.732455, 0.396102],
    [0.5, 0.619263],
    [0.298532, 0.788145],
    [0.701468, 0.788145],
]
DEFAULT_DET_SCORE_THRESHOLD = float(os.getenv("DETECTOR_SCORE_THRESHOLD", "0.62"))
DETECTOR_NMS_THRESHOLD = float(os.getenv("DETECTOR_NMS_THRESHOLD", "0.3"))

# Edge memory & upload guardrails (<= 2 GB RAM target)
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "15"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_BATCH_FILES = int(os.getenv("MAX_BATCH_FILES", "20"))
MAX_IMAGE_DIM = int(os.getenv("MAX_IMAGE_DIM", "1600"))
NUM_THREADS = int(os.getenv("TFLITE_NUM_THREADS", "2"))
PORT = int(os.getenv("PORT", "5000"))

# Curated sample images from datasets/Input for one-click recruiter testing
CURATED_SAMPLES = [
    {
        "id": "group1",
        "filename": "group1.jpg",
        "title": "Workshop Group",
        "description": "10 participants — mixed gender group photo",
    },
    {
        "id": "class-group",
        "filename": "Ti-3E.jpg",
        "title": "Large Event Class",
        "description": "20+ participants — high-density crowd test",
    },
    {
        "id": "team-photo",
        "filename": "Kelompok 3.jpg",
        "title": "Small Team",
        "description": "Indoor team photo — 5–7 participants",
    },
    {
        "id": "portrait",
        "filename": "Pas Foto.jpg",
        "title": "Single Portrait",
        "description": "Close-up single participant test",
    },
]
