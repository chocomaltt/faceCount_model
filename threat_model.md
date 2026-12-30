# FaceCount Edge Vision v2.1 — Adversarial Architecture & Security Threat Model

- **Document**: `threat_model.md`
- **Task**: `T5_SECURITY_AND_ARCHITECTURE_REVIEW`
- **Reviewer**: Agent 06 (`Critical Architecture & Security Agent`, Cross-Family Adversarial Reviewer)
- **Date**: `2026-12-29`
- **Target Repository**: `/home/chocomaltt/Kuliah/faceCount_model`
- **Reviewed References**: [spec.md](file:///home/chocomaltt/Kuliah/faceCount_model/spec.md), [task_graph.json](file:///home/chocomaltt/Kuliah/faceCount_model/task_graph.json), [eval_report.json](file:///home/chocomaltt/Kuliah/faceCount_model/eval_report.json)
- **Sign-Off Verdict**: **`APPROVE`** (`0 BLOCK`, `3 WARN`, `4 INFO`)

---

## 1. System & Trust-Boundary Overview

FaceCount Edge Vision v2.1 is a stateless, CPU-only event attendance and binary gender counting service designed for memory-constrained (`<= 2 GB` RAM) edge containers (`<= 400 MB` process RSS budget, `<= 2` CPU threads, zero GPU/TensorFlow/Keras runtime in production).

The serving stack combines:
1. **FastAPI + Uvicorn Single-Worker HTTP Ingress** ([app/main.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/main.py#L31-L88), [app/routers/predict.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/routers/predict.py#L23-L162), [app/routers/system.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/routers/system.py#L29-L134)) enforcing chunked upload size caps (`15 MB`) and sequential batch limits (`20` files).
2. **Multi-Angle OpenCV YuNet ONNX Face Detector** (`face_detection_yunet_2023mar.onnx`, `227.14 KB`) running a primary `0 deg` pass (`<= 1600 px`, `det_thresh = 0.62` default) plus 4 downscaled auxiliary passes (`-40, +40, -90, +90 deg` on `<= 800 px` base at `aux_thresh = min(0.92, max(det_thresh + 0.13, 0.75))`), anatomical 5-point landmark filtering, cross-angle NMS deduplication, and relative face-scale outlier suppression ([app/inference.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/inference.py#L305-L466)).
3. **5-Point Similarity Alignment & Calibrated MobileNetV2 LiteRT Classifier** (`facecount.tflite`, `1,578.36 KB`, pure XNNPACK Builtin ops) warping detected faces via `cv2.estimateAffinePartial2D(..., cv2.LMEDS)` onto canonical `[1, 160, 160, 3]` RGB `[0, 1]` coordinates defined in [data_contract.json](file:///home/chocomaltt/Kuliah/faceCount_model/data_contract.json#L1-L120), with `< 0.85` confidence-gated horizontal flip TTA ([app/inference.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/inference.py#L468-L545)).

### Trust-Boundary & Dataflow Diagram

```mermaid
flowchart LR
  subgraph TB0["TB0: Untrusted External Client / Browser"]
    U["Browser UI (static/app.js) or API Caller"]
  end

  subgraph TB1["TB1: FastAPI Ingress & Validation (Non-Root appuser, 1 Worker)"]
    RL["Chunked Upload Guard (read_upload_limited <= 15 MB, Batch <= 20)"]
    SA["Static Sample Allowlist (_resolve_sample: 4 Curated IDs)"]
    UI["Static Assets (/static/index.html, app.js with escapeHtml)"]
  end

  subgraph TB2["TB2: Thread-Locked Native Inference Sandbox (threading.Lock)"]
    DEC["OpenCV Imdecode & Downscale (work_img <= 1600px, aux_base <= 800px)"]
    ROT["Rotated Aux Passes (+-40, +-90 deg, <= 1128x1128x3, try/finally del)"]
    ALN["5-Pt LMEDS Similarity Warp (160x160 RGB float32 in 0..1)"]
    LRT["LiteRT + XNNPACK Classifier (facecount.tflite, 2 Threads, Flip TTA)"]
    ENC["In-Memory Base64 JPEG Preview (<= 1280px, Zero Disk Persistence)"]
  end

  subgraph TB3["TB3: Immutable Container Assets (Read-Only FS in Prod)"]
    MDL["facecount.tflite + YuNet ONNX + data_contract.json"]
    SMP["Optional Read-Only Sample Mount (/app/datasets/Input:ro)"]
  end

  subgraph TB4["TB4: Excluded Build / Host Zone (.dockerignore & .gitignore)"]
    SEC["Host Secrets (.env, credentials.json - Excluded & Untouched)"]
    TRN["Training Pipeline, Raw Datasets, .keras Checkpoints (WANDB_MODE=disabled)"]
  end

  U -->|"Multipart POST /api/predict or /batch"| RL
  U -->|"GET/POST /api/samples/{id}"| SA
  U -->|"GET /"| UI
  RL -->|"Validated raw bytes"| DEC
  SA -->|"Read-only curated JPEG"| SMP
  SMP --> DEC
  DEC --> ROT --> ALN --> LRT --> ENC
  MDL -.->|"Loaded once in lifespan"| LRT
  ENC -->|"Pydantic JSON Response"| U
```

### Trust Boundaries Verified
- **TB0 -> TB1 (Network Ingress Boundary)**: Untrusted multipart file bytes, filenames, query thresholds (`score_threshold` clamped to `[0.30, 0.95]`, `min_confidence` clamped to `[0.00, 0.99]`), and path parameters (`sample_id`) enter FastAPI over HTTP port `5000`.
- **TB1 -> TB2 (Python-to-Native C++/SIMD Boundary)**: Untrusted compressed image bytes cross into native `libjpeg`/`libpng`/`libwebp` decoders (`cv2.imdecode`), OpenCV DNN (`FaceDetectorYN`), and LiteRT XNNPACK (`Interpreter.invoke()`). Shared mutable native state is serialized by `self._lock = threading.Lock()`.
- **TB2 -> TB3 (Container Runtime & Filesystem Boundary)**: Runs as unprivileged `appuser` (`UID/GID` system account, `/usr/sbin/nologin`); `docker-compose.prod.yaml` enforces `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`, `tmpfs: /tmp:noexec,nosuid`, and `mem_limit: 1536m`.
- **TB4 -> TB3 (Supply-Chain & Secret Isolation Boundary)**: `.env`, `credentials.json`, raw datasets, training scripts, and `.keras` checkpoints are excluded by both `.gitignore` and `.dockerignore` and omitted from explicit `COPY` directives in `DockerFile`.

---

## 2. STRIDE Threat Matrix & Verified Mitigations

### 2.1 STRIDE Architecture & Runtime Controls

| STRIDE Category | Attack Vector & Cheapest Adversarial Payload | Verified Mitigation & Code Evidence | Residual Status |
| :--- | :--- | :--- | :--- |
| **Spoofing** | Cross-origin browser request spoofing user sessions or cookies against `/api/predict`. | Stateless service with zero session cookies/tokens; `CORSMiddleware` explicitly sets `allow_credentials=False` ([app/main.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/main.py#L63-L69)). | `PASS` (see `INFO-02` for LAN/public rate limiting) |
| **Tampering** | Path traversal via `/api/samples/{sample_id}/predict` or `/thumb` (`..%2F..%2Fetc%2Fpasswd`, `..%5C..%5Csecret`) to probe or read arbitrary files. | `_resolve_sample` ([app/routers/system.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/routers/system.py#L29-L36)) compares `sample_id` by exact equality against the hardcoded 4-entry `CURATED_SAMPLES` list ([app/config.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/config.py#L48-L70)). Empirically verified: traversal payloads return `HTTP 404`. | `PASS` |
| **Tampering** | Malicious filename (`<img src=x onerror=alert(1)>.jpg` or `=CMD\|...`) targeting DOM XSS in web UI or CSV export. | `static/app.js` escapes all `.innerHTML` filename/title interpolations via `escapeHtml()` ([static/app.js](file:///home/chocomaltt/Kuliah/faceCount_model/static/app.js#L81-L87), lines `229`, `410`, `415`) and uses `.textContent` for error banners, progress labels, and modal headers (`lines 95, 119, 431`). | `PASS` (see `INFO-03` for CSV formula prefixing) |
| **Tampering** | Supply-chain poisoning of CI actions, Python wheels, or model/contract artifacts. | All 5 GitHub Actions in [.github/workflows/docker-publish.yml](file:///home/chocomaltt/Kuliah/faceCount_model/.github/workflows/docker-publish.yml#L34-L120) are pinned to 40-char commit SHAs with `permissions: {}` default; [requirements-edge.txt](file:///home/chocomaltt/Kuliah/faceCount_model/requirements-edge.txt#L1-L7) pins exact `==` versions; SHA-256 hashes verified across model, contract, and manifest. | `PASS` (see `WARN-03` for base image digest pin) |
| **Repudiation** | Silent model/threshold drift or untraceable rollback during incident response. | `saved_model/facecount_metadata.json` and `eval_report.json` bind exact SHA-256 hashes of contract, manifest, and TFLite binary; `scripts/rollback_model.sh` verifies legacy file size and SHA-256 before smoke-testing or serving. | `PASS` |
| **Information Disclosure** | Forcing `400`, `404`, `413`, or `500` errors to leak stack traces, host paths, or environment secrets. | Empirically verified: `400`, `404`, and `413` return sanitized JSON `detail` messages; unhandled exceptions on `/api/predict` return generic `500 Internal Server Error` with zero stack trace or env leak. Zero secrets exist in container build context or runtime env. | `PASS` (see `WARN-02` for batch `str(exc)` sanitization) |
| **Information Disclosure** | Accidental exfiltration or bundling of `.env`, `credentials.json`, or W&B API credentials. | `.gitignore` (`lines 9-10`) and `.dockerignore` (`lines 8-9`) exclude `.env` and `credentials.json`; `git ls-files` confirms neither is tracked; `DockerFile` copies only 5 explicit serving paths; `scripts/train_and_export.py:24` forces `WANDB_MODE=disabled`. | `PASS` |
| **Denial of Service (DoS)** | Oversized single upload (`> 15 MB`), batch flood (`> 20` files), rotated canvas memory leak, or concurrent thread race on YuNet/LiteRT. | `read_upload_limited` ([app/dependencies.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/dependencies.py#L19-L37)) enforces `MAX_UPLOAD_BYTES = 15 MB` in `512 KB` chunks (`HTTP 413`); batch capped at `MAX_BATCH_FILES = 20` processed sequentially; worst-case `+-40 deg` canvas is `1128x1128x3` (`3.82 MB`) freed via `try...finally: del rot_img`; single `threading.Lock()` + `--workers 1`; measured peak RSS `312.74 MB` VmRSS / `383.41 MB` `ru_maxrss` (`<= 400 MB`). | `PASS` (see `WARN-01` for `OPENCV_IO_MAX_IMAGE_PIXELS` bomb cap) |
| **Elevation of Privilege** | RCE via malformed image/model payload attempting container root compromise or host breakout. | `DockerFile` drops privileges to system user `appuser` (`/usr/sbin/nologin`); `docker-compose.prod.yaml` enforces `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`, `tmpfs: /tmp:noexec,nosuid`, and `mem_limit: 1536m`. | `PASS` |

### 2.2 Memory Bounds & Rotated Canvas Allocation Verification

| Allocation Stage | Configured Limit / Dimension | Worst-Case Uncompressed Footprint | Lifecycle & Cleanup Guarantee |
| :--- | :--- | :--- | :--- |
| **Chunked Upload Buffer (`raw`)** | `MAX_UPLOAD_BYTES = 15 MiB` (`512 KiB` chunks) | `15,728,640` bytes (`15.00 MiB`) | Closed & rejected at `> 15 MiB` (`HTTP 413`); `del raw` in `finally` block ([app/routers/predict.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/routers/predict.py#L51)). |
| **Primary Working Raster (`work_img`)** | `MAX_IMAGE_DIM = 1600` | `1600 x 1600 x 3` = `7,680,000` bytes (`7.32 MiB`) | Full decode `image` immediately deleted (`if work_img is not image: del image`, [app/inference.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/inference.py#L704-L706)); `del work_img` after preview encode (`line 767`). |
| **Auxiliary Base Raster (`aux_base`)** | `AUX_MAX_DIMENSION = 800` | `800 x 800 x 3` = `1,920,000` bytes (`1.83 MiB`) | Freed in `finally: if aux_base is not work_img: del aux_base` ([app/inference.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/inference.py#L446-L448)). |
| **Expanded Rotated Canvas (`rot_img`)** | `+-40 deg` on `800 x 800` (`ceil(800*(sin 40 + cos 40))`) | `1128 x 1128 x 3` = `3,817,152` bytes (`3.64 MiB` / `3.82 MB`) | Freed on every angle iteration via `try ... finally: del rot_img` ([app/inference.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/inference.py#L372-L377)); zero cross-angle accumulation. |
| **Aligned Face & Flip TTA Tensors** | `[1, 160, 160, 3]` `float32` | `307,200` bytes (`300.0 KiB`) per tensor | Sequential per-candidate loop; `del aligned_face` immediately after `_classify_face` ([app/inference.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/inference.py#L743-L744)). |
| **Measured End-to-End Process RSS** | Spec Gate: `<= 400.0 MB` (Container: `1536 MiB`) | **`312.74 MB` Peak VmRSS** / **`383.41 MB` `ru_maxrss`** | Verified in clean 2-thread CPU subprocess across all 24 real `datasets/Input/` photos (including `6000x4000` 24 MP DSLRs) at `190.84 ms` mean latency ([eval_report.json](file:///home/chocomaltt/Kuliah/faceCount_model/eval_report.json#L281-L291)). |

### 2.3 ML-Specific Threat Surface Assessment

| ML Threat Surface | Adversarial Vector | Verified Control & Measured Resilience |
| :--- | :--- | :--- |
| **Data Poisoning & Split Contamination** | Uncropped full-room camera photos (`0.jpg..109.jpg`) and corrupt/multi-face frames in `datasets/Training/female/` injecting background shortcuts. | [scripts/prepare_data.py](file:///home/chocomaltt/Kuliah/faceCount_model/scripts/prepare_data.py#L222-L413) enforces `ImageFile.LOAD_TRUNCATED_IMAGES = False`, isolates 86 valid single-subject aligned crops into `datasets/processed_aligned/female/`, quarantines 24 multi-face/zero-face frames without mutating raw files, and locks split hashes in `split_manifest.json`. |
| **Shortcut Learning & Demographic Bias** | Reflection-padding hair stripes (`BORDER_REFLECT_101`) and CelebA's ~0% hijab coverage causing hijabi women to be misclassified as Male. | Eliminated via `BORDER_REPLICATE` aspect-preserving padding, symmetric `35%` headwrap/hairline cloth masking across both classes, and LiteRT logit calibration (`delta = -0.35`). Verified `97.54%` full val accuracy (`0.39%` M/F recall gap) and `96.00%` headwrap-masked slice accuracy ([eval_report.json](file:///home/chocomaltt/Kuliah/faceCount_model/eval_report.json#L48-L65)). |
| **Geometric Evasion & False-Positive Injection** | Steep head roll (`+-35 deg`), sideways DSLR frames (`90 deg`), or rotated batik/ribbon patterns triggering phantom faces. | Multi-angle YuNet (`0, -40, +40, -90, +90 deg`) + pass-local `_is_valid_face_geometry`, `0.75` auxiliary score floor, cross-angle NMS, relative face-scale outlier suppression, and 5-pt `LMEDS` alignment achieved `100%` synthetic rotation recovery/consistency and `0` false positives across crowd benchmarks. |
| **Biometric / PII Retention Leak** | Persisting uploaded event photos, face crops, or biometric embeddings on disk or external telemetry sinks. | Zero disk writes during inference (`raw_bytes` decoded and re-encoded to base64 JPEG strictly in RAM); zero facial identity embeddings computed or stored; `WANDB_MODE=disabled` in training; `read_only: true` container rootfs in production (`INFO-04`). |
| **Runtime Bloat & Custom-Op Fragility** | Pulling `tensorflow` (`>1.2 GB`) or `SELECT_TF_OPS` into the edge serving container. | `requirements-edge.txt` installs only `ai-edge-litert==2.3.0` + `opencv-contrib-python-headless==5.0.0.93`; `facecount.tflite` (`1.54 MiB`) uses pure LiteRT Builtin ops; unit test verifies `0` `tensorflow`/`keras` modules in `sys.modules` ([tests/test_train_serve_parity.py](file:///home/chocomaltt/Kuliah/faceCount_model/tests/test_train_serve_parity.py#L174-L203)). |
| **Model Extraction (Query Oracle)** | Automated scraping of `/api/predict` confidence outputs (`4` decimal places) to distill the binary gender classifier. | Low intellectual-property sensitivity (2-class MobileNetV2 head over public CelebA taxonomy), naturally throttled to ~5 req/s by single-lock CPU serialization; edge reverse-proxy rate limiting noted in `INFO-02`. |

---

## 3. Adversarial Audit Findings

**Summary by Severity**: **`0 BLOCK`** | **`3 WARN`** | **`4 INFO`**

### 3.1 `BLOCK` Findings (`0`)
None. All mandatory architectural invariants, memory ceilings, allowlists, privilege drops, artifact hashes, and secret-isolation boundaries hold.

### 3.2 `WARN` Findings (`3` — Non-Blocking Defense-in-Depth Hardenings)

#### `WARN-01`: Pre-Downscale `cv2.imdecode` Decompression-Bomb Ceiling & Pre-Lock Decode Window
- **Severity**: `WARN` (Medium, Defense-in-Depth DoS Hardening)
- **Location**: [app/inference.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/inference.py#L697-L721), [DockerFile](file:///home/chocomaltt/Kuliah/faceCount_model/DockerFile#L3-L10)
- **Finding**: `read_upload_limited` ([app/dependencies.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/dependencies.py#L19-L37)) strictly caps compressed HTTP uploads at `15 MiB` (`HTTP 413`). However, `cv2.imdecode(buf, cv2.IMREAD_COLOR)` at `app/inference.py:698` allocates the full uncompressed 3-channel BGR raster prior to `_downscale_if_needed(image, 1600)` at line `704`, and executes before `with self._lock:` at line `721`. Because OpenCV's default `OPENCV_IO_MAX_IMAGE_PIXELS` limit is `2^30` pixels (`~1.07` gigapixels = `~3.0 GiB` BGR), a crafted low-entropy `< 500 KB` PNG decompression bomb (e.g., `25,000 x 25,000` solid pixels = `1.875 GB` BGR) or concurrent threadpool decodes of multiple `6000x4000` DSLR JPEGs (`72 MB` each) waiting on `self._lock` can spike transient RSS above `400 MB` and trigger the container's `1536m` OOM killer. Blast radius is contained by `mem_limit: 1536m` and `restart: unless-stopped` in [docker-compose.prod.yaml](file:///home/chocomaltt/Kuliah/faceCount_model/docker-compose.prod.yaml#L9).
- **Remediation**:
  1. Set `OPENCV_IO_MAX_IMAGE_PIXELS=50000000` (`50 MP`, capping worst-case transient raster decode to `~143 MB` while supporting 48 MP cameras), `OPENCV_IO_MAX_IMAGE_WIDTH=10000`, and `OPENCV_IO_MAX_IMAGE_HEIGHT=10000` in `DockerFile` `ENV` and before `import cv2` in `app/inference.py`.
  2. Acquire `self._lock` (or a dedicated `threading.Semaphore(1)`) around the entire `predict_bytes` body (`lines 697-768`) so concurrent requests never decode full-resolution buffers simultaneously.

#### `WARN-02`: Broad Exception String Reflection in Batch Partial-Failure Responses
- **Severity**: `WARN` (Low-Medium, Error Hygiene)
- **Location**: [app/routers/predict.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/routers/predict.py#L109-L114)
- **Finding**: Single-image routes (`/api/predict` and `/predict`) catch only `ValueError` and delegate unexpected exceptions to Starlette's `ServerErrorMiddleware`, which returns a generic `500 Internal Server Error` body with zero internal detail (empirically verified). By contrast, `predict_batch_sequential` catches `except Exception as exc:` at `app/routers/predict.py:113-114` and populates `BatchErrorItem(filename=fname, error=f"Processing failed: {exc}")`. While no Python stack trace or environment variable is exposed, an unexpected native OpenCV C++ assertion or runtime error serializes `str(exc)` (including internal library build paths or assertion text) into the JSON response.
- **Remediation**: Log unexpected exceptions server-side via `logging.getLogger(__name__).exception("Unexpected batch processing failure for %s", fname)` and return a static message (`error="Internal image processing error."`) in the `except Exception:` fallback while keeping explicit messages for `HTTPException` and `ValueError`.

#### `WARN-03`: Floating Base Image Tag in `DockerFile` and `:latest` Fallback in `docker-compose.prod.yaml`
- **Severity**: `WARN` (Low-Medium, Supply-Chain Reproducibility)
- **Location**: [DockerFile](file:///home/chocomaltt/Kuliah/faceCount_model/DockerFile#L1), [docker-compose.prod.yaml](file:///home/chocomaltt/Kuliah/faceCount_model/docker-compose.prod.yaml#L3)
- **Finding**: While [.github/workflows/docker-publish.yml](file:///home/chocomaltt/Kuliah/faceCount_model/.github/workflows/docker-publish.yml#L34-L120) pins every GitHub Action to an immutable 40-char commit SHA and [requirements-edge.txt](file:///home/chocomaltt/Kuliah/faceCount_model/requirements-edge.txt#L1-L7) pins all Python dependencies with `==`, `DockerFile:1` uses `FROM python:3.12-slim` without an `@sha256:...` digest pin, and `docker-compose.prod.yaml:3` falls back to `ghcr.io/chocomaltt/facecount_model:latest` when `IMAGE_NAME` is unset.
- **Remediation**: Pin `DockerFile:1` to an immutable manifest digest (`FROM python:3.12-slim@sha256:<digest>`) managed via automated digest updates, and pin production deployments in `docker-compose.prod.yaml` to explicit `sha-<commit>` or `@sha256:<digest>` image references.

### 3.3 `INFO` Findings (`4` — Low-Severity Hygiene & Operational Notes)

#### `INFO-01`: Direct Python Call `EdgeGenderCounter.predict_bytes(b"")` Raises `cv2.error` Instead of `ValueError`
- **Severity**: `INFO`
- **Location**: [app/inference.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/inference.py#L690-L702)
- **Finding**: Consistent with QA's observation in [eval_report.json](file:///home/chocomaltt/Kuliah/faceCount_model/eval_report.json#L1242-L1248), all HTTP routes (`/api/predict` line `37`, `/api/predict/batch` line `90`, `/predict` line `149`) check `if not raw:` beforehand and cleanly return `HTTP 400` / `BatchErrorItem`. However, direct Python callers invoking `predict_bytes(b"")` trigger `cv2.error: (-215:Assertion failed) !buf.empty() in function 'imdecode_'`.
- **Remediation**: Guard `if not raw_bytes: raise ValueError(f"'{filename}' is empty.")` at the top of `predict_bytes` (`app/inference.py:696`).

#### `INFO-02`: Wildcard CORS (`allow_origins=["*"]`) & Recommended Reverse-Proxy Rate Limiting
- **Severity**: `INFO`
- **Location**: [app/main.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/main.py#L63-L69)
- **Finding**: `allow_origins=["*"]` with `allow_credentials=False` exposes no credentialed cross-origin state, but allows third-party browser origins to submit unauthenticated inference requests if the edge port (`5000`) is reachable from untrusted networks.
- **Remediation**: Scope `allow_origins` via an optional `CORS_ALLOW_ORIGINS` environment variable (defaulting to same-origin `[]` in production) and enforce per-IP request rate limiting at the edge reverse proxy (Nginx/Caddy/Traefik).

#### `INFO-03`: Client-Side CSV Formula Neutralization & Single-Quote Escaping in `escapeHtml`
- **Severity**: `INFO`
- **Location**: [static/app.js](file:///home/chocomaltt/Kuliah/faceCount_model/static/app.js#L81-L87), [static/app.js](file:///home/chocomaltt/Kuliah/faceCount_model/static/app.js#L476-L491)
- **Finding**: `escapeHtml()` escapes `&`, `<`, `>`, and `"`, protecting all double-quoted HTML attributes and element text in `static/app.js`, though omitting `'` (`&#39;`). In `exportCsv()`, uploaded filenames starting with spreadsheet formula characters (`=`, `+`, `-`, `@`) are quoted (`"..."`) without a leading apostrophe `'`.
- **Remediation**: Add `.replace(/'/g, "&#39;")` to `escapeHtml()`, and prefix CSV `filename` values matching `/^[=+\-@\t\r]/` with `'` in `exportCsv()`.

#### `INFO-04`: Zero-Retention Biometric Privacy Posture & Confidence-Abstention Guidance
- **Severity**: `INFO`
- **Location**: [app/inference.py](file:///home/chocomaltt/Kuliah/faceCount_model/app/inference.py#L690-L779), [eval_report.json](file:///home/chocomaltt/Kuliah/faceCount_model/eval_report.json#L168-L225)
- **Finding**: Inference operates ephemerally in volatile memory with zero disk storage of uploaded faces or embeddings. Disaggregated evaluation confirms strong overall subgroup parity (`0.39%` recall gap), with minor residual sensitivity in high-glare lighting (`1.58%` recall gap on `bright_gt_145.7`) and low-confidence ambiguous crops (`58.36%` accuracy when `conf < 0.70`, representing `2.5%` of validation crops).
- **Remediation**: Retain the read-only container filesystem (`read_only: true`) to enforce zero biometric retention technically, and set `min_confidence=0.70` when operators prefer abstaining on occluded/ambiguous faces.

---

## 4. Artifact Integrity & Rollback Verification

All hashes below were independently computed via `sha256sum` on disk and cross-checked against [facecount_metadata.json](file:///home/chocomaltt/Kuliah/faceCount_model/saved_model/facecount_metadata.json#L7-L23) and [eval_report.json](file:///home/chocomaltt/Kuliah/faceCount_model/eval_report.json#L11-L32). Neither `.env` nor `credentials.json` was ever opened, read, or hashed.

| Artifact / Script | Size (Bytes / KB) | Verified SHA-256 Digest | Integrity & Contract Status |
| :--- | ---: | :--- | :--- |
| [data_contract.json](file:///home/chocomaltt/Kuliah/faceCount_model/data_contract.json) | `2,012 B` (`1.96 KB`) | `1fd8a34220bc9197bc135d5be50636c4f57a43ff3e54e228d7613629b2eddf19` | **VERIFIED** (`[1, 160, 160, 3]` RGB `[0, 1]`, 5-pt canonical landmarks match `app/config.py` & `app/inference.py` within `< 1e-6`) |
| [split_manifest.json](file:///home/chocomaltt/Kuliah/faceCount_model/split_manifest.json) | `9,017,531 B` (`8,806.18 KB`) | `408904955638a49c96a14f39bc221411d6392300347276d47863f5b695e63441` | **VERIFIED** (`47,095` train, `11,649` val, `24` quarantined, `0` raw mutations; canonical splits SHA-256 `c4212a82...f79b2b`) |
| [saved_model/facecount.tflite](file:///home/chocomaltt/Kuliah/faceCount_model/saved_model/facecount.tflite) | `1,616,240 B` (`1,578.36 KB`) | `e2e3045f70be029e81097508ff8c0339b16315c7eb573fc6cb427eda7943c59d` | **VERIFIED** (`<= 5.0 MB` gate, pure LiteRT Builtins, `97.54%` val acc, `0.309%` flip rate) |
| [saved_model/model_gender_dynamic.tflite](file:///home/chocomaltt/Kuliah/faceCount_model/saved_model/model_gender_dynamic.tflite) | `945,152 B` (`923.00 KB`) | `5a6334643d6adf554465973c74c9e54ec1036c4d8f3c7eda8efdded4f41feaf4` | **VERIFIED UNTOUCHED** (bit-identical legacy `[1, 150, 150, 3]` rollback binary) |
| [saved_model/face_detection_yunet_2023mar.onnx](file:///home/chocomaltt/Kuliah/faceCount_model/saved_model/face_detection_yunet_2023mar.onnx) | `232,589 B` (`227.14 KB`) | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | **VERIFIED** (`<= 500 KB` gate, OpenCV `FaceDetectorYN` 5-pt detector) |
| [saved_model/model_gender_best.keras](file:///home/chocomaltt/Kuliah/faceCount_model/saved_model/model_gender_best.keras) | `6,124,938 B` (`5,981.38 KB`) | `8d2986e7f5ca6e4c6a21d1bdd34a056267525aa45f998b5fe2ff4c2485f9ee25` | **VERIFIED** (excluded from production container via `.dockerignore` line `14`) |
| [saved_model/facecount_metadata.json](file:///home/chocomaltt/Kuliah/faceCount_model/saved_model/facecount_metadata.json) | `52,430 B` (`51.20 KB`) | `cd1d0049287dec3b05d1115db5421f42f484741c082f99a72c321b3dfa5ee8bf` | **VERIFIED** (`v2.2.0` training & calibration provenance matches TFLite digest) |
| [scripts/rollback_model.sh](file:///home/chocomaltt/Kuliah/faceCount_model/scripts/rollback_model.sh) | `3,752 B` (`3.66 KB`) | Shell Safety Audited (`0755`) | **VERIFIED** (`set -euo pipefail` at line `9`, double-quoted path expansions `"${REPO_DIR}"` / `"${ROLLBACK_MODEL}"` supporting spaces such as `Pas Foto.jpg`, single-quoted `<<'PY'` heredoc preventing shell injection, `exec env` process replacement without `eval`, dynamic `[1, 150, 150, 3]` tensor shape adaptation verified) |

---

## 5. Final Architecture & Security Verdict

- **Verdict**: **`APPROVE`**
- **Finding Counts**: **`0 BLOCK`** | **`3 WARN`** | **`4 INFO`**
- **Gate Sign-Off Rationale**:
  1. **Memory & DoS Invariants Hold**: Streaming upload limits (`15 MB`), batch caps (`20` sequential frames), downscale bounds (`1600 px` primary, `800 px` aux, `<= 3.82 MB` `+-40 deg` rotated buffer with deterministic `try...finally` deallocation), and `threading.Lock()` serialization keep measured 2-thread CPU peak memory at `312.74 MB` VmRSS (`383.41 MB` `ru_maxrss`), safely inside the `400 MB` process gate and `1536 MB` container limit.
  2. **Input, Path & UI Boundaries Hold**: Curated sample endpoints resolve strictly against the static 4-entry `CURATED_SAMPLES` allowlist (`404` on traversal attempts), HTTP `400/404/413/500` responses leak zero stack traces or secrets, and `static/app.js` prevents filename DOM XSS via `escapeHtml()` and `.textContent`.
  3. **Container, Secret & Supply-Chain Boundaries Hold**: `DockerFile` runs as unprivileged `appuser` on minimal `ai-edge-litert` + headless OpenCV (`0` TensorFlow/Keras modules), `.gitignore` and `.dockerignore` isolate `.env`, `credentials.json`, datasets, and training artifacts, `WANDB_MODE=disabled` prevents credential reads, all GitHub Actions are SHA-pinned, and artifact digests plus 1-env-var rollback (`MODEL_FILE`) are cryptographically verified.
  4. **Follow-Up Hardening Track (Non-Blocking)**: `WARN-01` (`OPENCV_IO_MAX_IMAGE_PIXELS` + pre-decode lock scope), `WARN-02` (static fallback message on unexpected batch exceptions), and `WARN-03` (`DockerFile` base image `@sha256` digest pin) are tracked for routine post-release hardening without blocking v2.1 production release.
