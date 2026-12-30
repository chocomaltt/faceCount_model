# FaceCount — Edge Vision (v2.1)

Event participant counting and gender classification powered by a **1.58 MB dynamic-range quantized MobileNetV2 LiteRT classifier (`facecount.tflite`)**, **multi-angle OpenCV YuNet ONNX (`228 KB`) face detection with 5-point similarity alignment**, and a **FastAPI** backend serving a minimalist monochrome web interface. Architected to run reliably on **<= 2 GB RAM edge devices**.

---

## Highlights

- **Calibrated MobileNetV2 + Pure LiteRT Builtins**: Dynamic-range quantized `MobileNetV2 (alpha=0.75, 160×160×3 RGB)` exported to `facecount.tflite` (`1.58 MB`) running on `ai_edge_litert` + XNNPACK CPU acceleration with **zero TensorFlow/Keras runtime in production** (`97.54%` validation accuracy, `0.39%` M/F recall gap, `0.31%` quantization flip rate).
- **Multi-Angle YuNet + 5-Point Landmark Alignment**: Combines a primary `0°` pass (`<= 1600px`) with four downscaled auxiliary passes (`-40°, +40°, -90°, +90°` @ `<= 800px`), anatomical landmark filtering, cross-angle NMS, relative face-scale outlier suppression, `cv2.LMEDS` 5-point similarity warping, and `< 0.85` confidence-gated horizontal flip TTA (`97.42%` `±35°` rotated accuracy, `100%` synthetic rotation recovery).
- **Covered-Hairline (Hijab) Fairness**: Trained with symmetric `35%` outer-face cloth masking across both male and female samples plus `BORDER_REPLICATE` padding and validation logit calibration (`96.00%` headwrap-masked slice accuracy).
- **Measured 2 GB Edge Footprint**: Sequential single-worker execution under a thread lock keeps CPU latency at **`190.8 ms/photo` mean** and peak memory at **`312.7 MB` VmRSS** across 24 real photos (including 24 MP DSLRs) inside a `1536 MB` hardened container.
- **Zero-Code Instant Rollback**: Retains `saved_model/model_gender_dynamic.tflite` (`923 KB`, `150×150×3`) for one-variable (`MODEL_FILE`) rollback via `scripts/rollback_model.sh`.

---

## Repository Structure

```plaintext
.
├── app/
│   ├── main.py                # FastAPI v2.1 entrypoint, lifespan, static UI mount
│   ├── config.py              # Paths, env vars, edge limits, canonical 5-pt landmarks
│   ├── dependencies.py        # Shared LiteRT engine dependency & 15 MB chunked upload guard
│   ├── schemas.py             # Pydantic response models
│   ├── inference.py           # EdgeGenderCounter (multi-angle YuNet + 5-pt alignment + flip TTA)
│   └── routers/
│       ├── predict.py         # /api/predict, /api/predict/batch, legacy /predict
│       └── system.py          # /api/health, /api/samples
├── static/
│   ├── index.html             # Minimalist monochrome web UI
│   ├── styles.css             # Hairline black-and-white styling
│   └── app.js                 # Sequential stream / batch client & CSV/JSON report export
├── saved_model/
│   ├── facecount.tflite                  # Production MobileNetV2 LiteRT model (1.58 MB)
│   ├── facecount_metadata.json           # SHA-256 provenance, calibration & slice metrics
│   ├── face_detection_yunet_2023mar.onnx # OpenCV YuNet 5-point face detector (228 KB)
│   └── model_gender_dynamic.tflite       # Untouched legacy rollback model (923 KB)
├── scripts/
│   ├── prepare_data.py        # Deterministic 5-pt canonical landmark & split manifest builder
│   ├── train_and_export.py    # CLI orchestrator for MobileNetV2 training & LiteRT export
│   ├── rollback_model.sh      # One-command legacy model verification & rollback launcher
│   └── training/              # Modular training, headwrap augmentation, calibration & eval
├── tests/
│   ├── test_api_contract.py             # FastAPI endpoint, batch & upload limit tests
│   ├── test_multi_angle_and_rotation.py # Multi-angle crowd, hijab & rotation invariance tests
│   ├── test_train_serve_parity.py       # Contract, SHA-256 & zero-TF runtime parity tests
│   └── run_eval_report.py               # Independent evaluation & CPU benchmark runner
├── adr/
│   └── 0001-multi-angle-alignment-and-mobilenetv2-edge.md
├── data_contract.json         # Canonical [1, 160, 160, 3] tensor & 5-pt landmark contract
├── spec.md                    # System specification & acceptance gates
├── eval_report.json           # Independent 23/23 gate evaluation & 24-photo CPU benchmark
├── threat_model.md            # STRIDE + ML adversarial architecture & security review
├── requirements-edge.txt      # Minimal production runtime dependencies (6 packages)
├── DockerFile                 # Non-root python:3.12-slim edge image
├── docker-compose.yaml        # Local 1.5 GB memory-capped container setup
└── docker-compose.prod.yaml   # Hardened read-only production Compose file (GHCR)
```

---

## Quick Start

### 1. Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-edge.txt

uvicorn app.main:app --host 0.0.0.0 --port 5000 --workers 1
```

Open:
- Web Interface: `http://localhost:5000`
- Interactive Swagger API Docs: `http://localhost:5000/docs`

### 2. Run Automated Tests & Rollback Check

```bash
python -m unittest discover -s tests -p "test_*.py" -v
./scripts/rollback_model.sh
```

### 3. Run with Docker (Recommended for Edge Deployment)

```bash
docker compose up --build
```

Or pull and run the prebuilt hardened GHCR image:

```bash
docker compose -f docker-compose.prod.yaml pull
docker compose -f docker-compose.prod.yaml up -d
```

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the interactive portfolio web interface |
| `GET` | `/api/health` | Model metadata, edge configuration, and live process RSS RAM |
| `POST` | `/api/predict` | Single-image upload (`file`), optional `score_threshold` (`0.62` default) & `min_confidence` |
| `POST` | `/api/predict/batch` | Multi-image upload (`files`, up to 20), processed sequentially on server with aggregated event totals |
| `GET` | `/api/samples` | Lists available bundled demo photos for one-click testing |
| `POST` | `/api/samples/{id}/predict` | Runs inference on a bundled sample photo |
| `POST` | `/predict` | Backward-compatible single-image endpoint (`files` -> `{male, female, image}`) for legacy mobile clients |

---

## Configuration (Environment Variables)

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `5000` | HTTP server port |
| `MODEL_FILE` | `saved_model/facecount.tflite` | Path to LiteRT TFLite classifier (set to `saved_model/model_gender_dynamic.tflite` for instant rollback) |
| `MODEL_INPUT_SCALE` | `1/255` | External RGB pixel normalization scale |
| `DATA_CONTRACT_FILE` | `data_contract.json` | Canonical 5-point landmark & tensor contract |
| `DETECTOR_FILE` | `saved_model/face_detection_yunet_2023mar.onnx` | Path to YuNet ONNX face detector |
| `DETECTOR_SCORE_THRESHOLD` | `0.62` | Primary `0°` YuNet face detection confidence threshold |
| `DETECTOR_NMS_THRESHOLD` | `0.3` | YuNet non-maximum suppression (NMS) threshold |
| `MAX_IMAGE_DIM` | `1600` | Maximum primary raster width/height before detection downscaling |
| `MAX_UPLOAD_MB` | `15` | Per-file upload size limit (MB) |
| `MAX_BATCH_FILES` | `20` | Maximum files per `/api/predict/batch` request |
| `TFLITE_NUM_THREADS` | `2` | LiteRT CPU inference thread cap |
