"""Shared paths, resource limits, and unified augmentation constants."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_CONTRACT_PATH = REPO_ROOT / "data_contract.json"
SPLIT_MANIFEST_PATH = REPO_ROOT / "split_manifest.json"
YUNET_PATH = REPO_ROOT / "saved_model" / "face_detection_yunet_2023mar.onnx"
LEGACY_DYNAMIC_TFLITE_PATH = REPO_ROOT / "saved_model" / "model_gender_dynamic.tflite"
DEFAULT_BEST_KERAS_PATH = REPO_ROOT / "saved_model" / "model_gender_best.keras"
DEFAULT_TFLITE_PATH = REPO_ROOT / "saved_model" / "facecount.tflite"
DEFAULT_METADATA_PATH = REPO_ROOT / "saved_model" / "facecount_metadata.json"

# Training & host resource caps (spec.md Section 2.2)
SEED = 42
IMG_SIZE = 160
BATCH_SIZE = 64
NUM_PARALLEL_CALLS = 4
PREFETCH_BUFFER = 2
RSS_GUARDRAIL_GB = 6.0
RSS_GUARDRAIL_MB = RSS_GUARDRAIL_GB * 1024.0
MAX_TFLITE_SIZE_BYTES = 5 * 1024 * 1024

# Unified symmetric headwrap / outer-hairline oval mask bounds (160x160 canonical space)
HEADWRAP_MASK_PROB = 0.35
HEADWRAP_CX_RANGE: tuple[float, float] = (75.0, 85.0)
HEADWRAP_CY_RANGE: tuple[float, float] = (90.0, 98.0)
HEADWRAP_RX_RANGE: tuple[float, float] = (55.0, 64.5)
HEADWRAP_RY_RANGE: tuple[float, float] = (59.0, 69.0)
HEADWRAP_JAW_TAPER_RANGE: tuple[float, float] = (0.86, 0.98)
HEADWRAP_DRAPE_PROB = 0.65
HEADWRAP_DRAPE_RATIO_RANGE: tuple[float, float] = (0.86, 0.94)
HEADWRAP_PALETTE_NAMES: tuple[str, ...] = (
    "dark_black",
    "navy_slate",
    "maroon_olive_brown",
    "beige_taupe",
    "white_lightgrey",
)

# Representative fixed RGB anchors used for deterministic validation monitoring
DETERMINISTIC_CLOTH_PALETTE_RGB: tuple[tuple[float, float, float], ...] = (
    (0.11, 0.11, 0.12),
    (0.16, 0.21, 0.32),
    (0.37, 0.17, 0.19),
    (0.64, 0.56, 0.50),
    (0.86, 0.86, 0.87),
)

MAX_CALIBRATION_ABS_DELTA = 0.35

CAMPUS_AUDIT_TARGETS: tuple[str, ...] = (
    "rosa3.jpg",
    "rosa2.jpg",
    "rosa.jpg",
    "group2.jpg",
    "Ti-3E.jpg",
    "DSC00010.JPG",
    "DSC00022.JPG",
    "group1.jpg",
    "Pas Foto.jpg",
)
SINGLE_PORTRAIT_SANITY_TARGETS: tuple[str, ...] = (
    "rosa3.jpg",
    "rosa2.jpg",
    "Pas Foto.jpg",
)
