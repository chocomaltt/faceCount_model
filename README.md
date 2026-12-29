# FaceCount — Edge Vision

Event participant counting and gender classification powered by a **923 KB dynamic-range quantized TFLite CNN**, **OpenCV YuNet ONNX (`228 KB`) face detector**, and a **FastAPI** backend serving a minimalist web interface. Architected to run reliably on **<= 2 GB RAM edge devices**.

---

## Highlights

- **75% Smaller Model + YuNet Detection**: Dynamic-range quantized from `3.7 MB` of Keras float32 weights down to a `923 KB` LiteRT (`ai_edge_litert`) model with XNNPACK CPU acceleration (the `11.2 MB` H5 file also stores optimizer state, so it is not a fair baseline), paired with OpenCV's lightweight **YuNet ONNX (`228 KB`)** detector (`cv2.FaceDetectorYN`) for accurate frontal & angled face detection with built-in NMS — no heavy TensorFlow runtime required in production.
- **Sequential Edge Pipeline**: Single and multi-image uploads are decoded and processed strictly one frame at a time with automatic `1600px` downscaling, fixed `(1, 150, 150, 3)` tensor allocation, and a thread-safe inference lock to prevent OOM spikes on 2 GB RAM hardware.
- **Measured Footprint**: ~`105 MB` idle RSS RAM, ~`450 MB` peak during a 20-photo batch (including 24 MP DSLR photos), and ~`540 MB` peak with four uploads at once, under a single Uvicorn worker.
- **Interactive Portfolio Interface**: Monochrome web UI served directly by FastAPI (zero separate Node.js server overhead), supporting drag-and-drop single/multi-image uploads, live streaming vs. batch API modes, detection tuning, one-click demo samples, lightbox inspection, and CSV/JSON report export.

---

## Repository Structure

```plaintext
.
├── app/
│   ├── main.py                # FastAPI entrypoint, lifespan, static UI mount
│   ├── config.py              # Paths, env vars, edge limits, demo sample metadata
│   ├── dependencies.py        # Shared LiteRT engine dependency & size-limited upload reader
│   ├── schemas.py             # Pydantic response models
│   ├── inference.py           # EdgeGenderCounter (LiteRT + YuNet ONNX + monochrome HUD)
│   └── routers/
│       ├── predict.py         # /api/predict, /api/predict/batch, legacy /predict
│       └── system.py          # /api/health, /api/samples
├── static/
│   ├── index.html             # Minimalist monochrome web UI
│   ├── styles.css             # Hairline black-and-white styling
│   └── app.js                 # Sequential stream / batch client & report export
├── saved_model/
│   ├── model_gender_dynamic.tflite      # Production dynamic-quantized model (923 KB)
│   ├── face_detection_yunet_2023mar.onnx # OpenCV YuNet face detector (228 KB)
│   ├── model_gender_final.keras         # Full Keras model
│   └── model_gender_final.h5            # Legacy H5 model
├── notebooks/
│   ├── model_gender.ipynb            # CNN training & evaluation
│   └── quantization.ipynb            # TFLite dynamic-range quantization
├── requirements-edge.txt      # Minimal production runtime dependencies (6 packages)
├── DockerFile                 # python:3.12-slim edge image
├── docker-compose.yaml        # Local 1.5 GB memory-capped container setup
├── docker-compose.prod.yaml   # Production Compose file (pulls from GHCR)
└── .github/workflows/
    └── docker-publish.yml     # CI/CD: build, /api/health smoke test & push to GHCR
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

### 2. Run with Docker (Recommended for Edge Deployment)

```bash
docker compose up --build
```

The container uses `python:3.12-slim`, installs only `requirements-edge.txt` (no TensorFlow/Keras), runs a single Uvicorn worker, and enforces `mem_limit: 1536m`.

### 3. Pull Prebuilt Image from GHCR (GitHub Actions)

No GitHub Secrets are required. Pushing to `main` (or a `v*` tag, or triggering **Actions -> Build & Publish Docker Image -> Run workflow**) automatically builds `DockerFile`, smoke-tests `GET /api/health` under production container hardening, and publishes the image to GitHub Container Registry (`ghcr.io/chocomaltt/facecount_model`).

Pull and run directly:

```bash
docker pull ghcr.io/chocomaltt/facecount_model:latest
docker run -d --name face_count -p 5000:5000 --memory 1536m ghcr.io/chocomaltt/facecount_model:latest
```

Or run with the hardened production Compose file:

```bash
docker compose -f docker-compose.prod.yaml pull
docker compose -f docker-compose.prod.yaml up -d
```

> **Note**: On the first publish, make the package **Public** in GitHub (**Packages -> facecount_model -> Package settings -> Change visibility**) so anyone can `docker pull` without authenticating.

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the interactive portfolio web interface |
| `GET` | `/api/health` | Model metadata, edge configuration, and live process RSS RAM |
| `POST` | `/api/predict` | Single-image upload (`file`), optional `score_threshold` & `min_confidence` |
| `POST` | `/api/predict/batch` | Multi-image upload (`files`, up to 20), processed sequentially on server with aggregated event totals |
| `GET` | `/api/samples` | Lists available bundled demo photos for one-click testing |
| `POST` | `/api/samples/{id}/predict` | Runs inference on a bundled sample photo |
| `POST` | `/predict` | Backward-compatible single-image endpoint (`files` -> `{male, female, image}`) for legacy mobile clients |

---

## Configuration (Environment Variables)

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `5000` | HTTP server port |
| `MODEL_FILE` | `saved_model/model_gender_dynamic.tflite` | Path to TFLite model |
| `MODEL_INPUT_SCALE` | `1/255` | Input pixel normalization scale |
| `DETECTOR_FILE` | `saved_model/face_detection_yunet_2023mar.onnx` | Path to YuNet ONNX face detector |
| `DETECTOR_SCORE_THRESHOLD` | `0.65` | Default YuNet face detection confidence threshold |
| `DETECTOR_NMS_THRESHOLD` | `0.3` | YuNet non-maximum suppression (NMS) threshold |
| `MAX_IMAGE_DIM` | `1600` | Maximum image width/height before detection downscaling |
| `MAX_UPLOAD_MB` | `15` | Per-file upload size limit (MB) |
| `MAX_BATCH_FILES` | `20` | Maximum files per `/api/predict/batch` request |
| `TFLITE_NUM_THREADS` | `2` | LiteRT CPU inference thread cap |

---

## Model & Training

The gender classifier is a Convolutional Neural Network trained with TensorFlow/Keras (`150×150×3` RGB face input, 2-class Softmax output: `0 = female`, `1 = male`) and converted to a dynamic-range quantized TFLite model for CPU edge inference.

- Training notebook: `notebooks/model_gender.ipynb`
- Quantization notebook: `notebooks/quantization.ipynb`
- Full training dependencies (TensorFlow, Keras, Matplotlib, Pandas, scikit-learn) are listed in `requirements.txt`.
