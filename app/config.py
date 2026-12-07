"""Application configuration, file paths, edge limits, and bundled demo samples."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = BASE_DIR / "datasets" / "Input"

MODEL_PATH = Path(
    os.getenv("MODEL_FILE", str(BASE_DIR / "saved_model" / "model_gender_dynamic.tflite"))
)
CASCADE_PATH = Path(
    os.getenv(
        "CASCADE_FILE",
        str(BASE_DIR / "datasets" / "Input" / "haarcascade_frontalface_default.xml"),
    )
)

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
