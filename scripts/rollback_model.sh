#!/usr/bin/env bash
# Instant rollback script for FaceCount Edge AI gender classifier.
# Reverts serving from saved_model/facecount.tflite to legacy saved_model/model_gender_dynamic.tflite
# via the MODEL_FILE environment variable (zero code edits required).
#
# Usage:
#   ./scripts/rollback_model.sh            # Verify legacy artifact + run CPU smoke test + print launch cmd
#   ./scripts/rollback_model.sh --serve    # Verify and start Uvicorn immediately with legacy model

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROLLBACK_MODEL="${REPO_DIR}/saved_model/model_gender_dynamic.tflite"
DETECTOR_MODEL="${REPO_DIR}/saved_model/face_detection_yunet_2023mar.onnx"
SAMPLE_IMAGE="${REPO_DIR}/datasets/Input/Pas Foto.jpg"

if [[ -x "${REPO_DIR}/faceCount/bin/python" ]]; then
  PYTHON_BIN="${REPO_DIR}/faceCount/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi

if [[ ! -f "${ROLLBACK_MODEL}" ]]; then
  echo "ERROR: Rollback model not found at ${ROLLBACK_MODEL}" >&2
  exit 1
fi

if [[ ! -f "${DETECTOR_MODEL}" ]]; then
  echo "ERROR: YuNet detector not found at ${DETECTOR_MODEL}" >&2
  exit 1
fi

SIZE_BYTES="$(stat -c%s "${ROLLBACK_MODEL}")"
SHA256="$(sha256sum "${ROLLBACK_MODEL}" | awk '{print $1}')"

echo "[rollback] Verified legacy model artifact:"
echo "  Path   : ${ROLLBACK_MODEL}"
echo "  Size   : ${SIZE_BYTES} bytes"
echo "  SHA256 : ${SHA256}"

echo "[rollback] Running CPU-only rollback smoke check (TFLITE_NUM_THREADS=2)..."
cd "${REPO_DIR}"
OMP_NUM_THREADS=2 \
OPENCV_OPENCL_DEVICE=disabled \
TFLITE_NUM_THREADS=2 \
MODEL_FILE="${ROLLBACK_MODEL}" \
DETECTOR_FILE="${DETECTOR_MODEL}" \
ROLLBACK_SAMPLE="${SAMPLE_IMAGE}" \
"${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path
from app.config import DATA_CONTRACT_PATH, DEFAULT_DET_SCORE_THRESHOLD, DETECTOR_PATH, MODEL_PATH
from app.inference import EdgeGenderCounter, get_process_memory_mb

engine = EdgeGenderCounter(
    model_path=MODEL_PATH,
    detector_path=DETECTOR_PATH,
    num_threads=2,
    score_threshold=DEFAULT_DET_SCORE_THRESHOLD,
    data_contract_path=DATA_CONTRACT_PATH,
)
assert engine.model_path.name == "model_gender_dynamic.tflite", f"Unexpected model: {engine.model_path}"
assert engine.input_shape == [1, 150, 150, 3], f"Unexpected rollback input shape: {engine.input_shape}"

sample = Path(os.environ.get("ROLLBACK_SAMPLE", "datasets/Input/Pas Foto.jpg"))
if sample.exists():
    res = engine.predict_bytes(sample.read_bytes(), sample.name)
    print(
        f"  Smoke  : {sample.name} -> total={res.total_faces} "
        f"(M={res.male}, F={res.female}), {res.processing_ms} ms, "
        f"input_shape={engine.input_shape}, RSS={get_process_memory_mb()} MB"
    )
else:
    print(
        f"  Smoke  : Engine loaded {engine.model_path.name} "
        f"input_shape={engine.input_shape}, RSS={get_process_memory_mb()} MB"
    )
PY

if [[ "${1:-}" == "--serve" ]]; then
  echo "[rollback] Starting Uvicorn with MODEL_FILE=${ROLLBACK_MODEL} on port ${PORT:-5000}..."
  cd "${REPO_DIR}"
  exec env \
    OMP_NUM_THREADS=2 \
    OPENCV_OPENCL_DEVICE=disabled \
    TFLITE_NUM_THREADS=2 \
    MODEL_FILE="${ROLLBACK_MODEL}" \
    "${PYTHON_BIN}" -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-5000}" --workers 1
fi

echo ""
echo "[rollback] Instant rollback validated. To run production server with legacy model:"
echo "  MODEL_FILE=saved_model/model_gender_dynamic.tflite ${PYTHON_BIN} -m uvicorn app.main:app --host 0.0.0.0 --port 5000 --workers 1"
echo "  # Or with Docker:"
echo "  docker run -p 5000:5000 -v \"${ROLLBACK_MODEL}:/app/saved_model/model_gender_dynamic.tflite:ro\" -e MODEL_FILE=/app/saved_model/model_gender_dynamic.tflite facecount:latest"
