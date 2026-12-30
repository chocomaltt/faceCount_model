# FaceCount Edge Vision — System Specification (`spec.md`)

- **Version**: `2.1.0`
- **Status**: `LOCKED`
- **Author**: Agent 01 (`Staff Orchestrator & Spec Architect`)
- **Repository**: `/home/chocomaltt/Kuliah/faceCount_model`
- **Execution Policy**: **Strictly Sequential (`max_parallel_tasks = 1`)** to protect host CPU, RAM, and laptop GPU thermals/VRAM.

---

## 1. Empirical Root-Cause Diagnosis

Baseline audit of `/home/chocomaltt/Kuliah/faceCount_model` (commit `859b5ef2`) revealed five concrete causes behind missed angled faces and gender misclassifications:

1. **Single-Angle `0°` YuNet Pass + Aggressive `0.65` Threshold**:
   - `app/config.py` sets `DEFAULT_DET_SCORE_THRESHOLD = 0.65` and runs `cv2.FaceDetectorYN` only at `0°`.
   - Yawed/tilted faces scoring `0.48–0.64` are dropped (`kelompok.jpg`: 6 detected vs 8 present; `Kelompok 3_2.jpg`: 4 vs 5; `Kelompok3_3.jpg`: 4 vs 6–7; `group2.jpg`: 6 vs 7).
   - Steeply tilted (`>35°` roll) and sideways (`±90°` un-tagged orientation) photos fail heavily: on `DSC00022.JPG`, `0° @ 0.65` detects only 8 faces (`0.68–0.91`) and misclassifies sideways faces (`7M/1F`, `Copy_DSC00022.JPG`: `8M/0F`), whereas rotating `90° CCW` detects **11 faces at `0.91–0.95` confidence**.
2. **Unaligned Bounding-Box Cropping (Discarded 5-Point YuNet Landmarks)**:
   - YuNet outputs 5 facial landmarks (`det[4:14]`: right/left eyes, nose tip, right/left mouth corners) at zero extra compute cost, yet `app/inference.py` discards them and slices axis-aligned boxes (`crop_padding = 0.25`).
   - Because `datasets/Training/` and `datasets/Validation/` consist of canonically upright, eye-aligned CelebA crops, tilted crops suffer severe geometric train-serve skew.
3. **Uncropped Full-Frame Smartphone Photos Mixed into `datasets/Training/female/`**:
   - `datasets/Training/female/` contains `23,243` aligned CelebA crops (`*.jpg.jpg`) plus **`110` raw uncropped `3888x5184` / `2448x3264` camera photos (`0.jpg`..`109.jpg`)** where faces occupy only `13%–32%` of image area (`0.jpg` contains 2 faces, and progressive/corrupt SOS headers emit `Invalid SOS parameters for sequential JPEG` warnings every epoch). Resizing full bodies/rooms straight to `150x150` injects background bias into the female class.
4. **Weak Scratch 4-Conv CNN + Uncalibrated Sigmoid Output + Domain Gap**:
   - The scratch 4-layer CNN lacks pretrained pose/lighting/hair/hijab priors, uses `Flatten -> Dense(128) -> Dense(2, activation="sigmoid")` with `BinaryCrossentropy` (uncalibrated probabilities not summing to `1.0`), and lacks small-face blur and occlusion augmentations—causing misclassifications on real photos (e.g., `rosa3.jpg` predicted `male` at `0.92`, tilted faces in `rosa.jpg` and `uwireng_cik.jpg` dropping to `0.50–0.56`).
5. **Stale Production Model Wiring**:
   - `app/config.py` and `DockerFile` still point to legacy `saved_model/model_gender_dynamic.tflite` (Nov 25), while `saved_model/facecount.tflite` (Dec 11) had `[0, 255]` vs `[0, 1]` normalization skew (`86.0%` upright / `69.8%` at `30°` tilt under `[0, 1]` scaling).

---

## 2. Hard Non-Functional & Resource Budgets

### 2.1 Edge Runtime Budgets (Production Gate)
| Metric | Target | Hard Ceiling | Enforcement |
| :--- | :--- | :--- | :--- |
| Peak Process RSS RAM | `<= 280 MB` | `<= 400 MB` | Single Uvicorn worker, `threading.Lock`, sequential decode |
| Classifier Artifact (`saved_model/facecount.tflite`) | `0.8 – 2.5 MB` | `<= 5.0 MB` | LiteRT Builtins + XNNPACK only; zero `TF Select` / TF runtime |
| Detector Artifact (`face_detection_yunet_2023mar.onnx`) | `228 KB` | `<= 500 KB` | Existing OpenCV `FaceDetectorYN` |
| Mean CPU Latency (`datasets/Input/`, `1600px`, 2 threads) | `<= 220 ms/img` | `<= 300 ms/img` | Primary `1600px` pass + downscaled `800px` auxiliary passes |
| Quantization Flip Rate (Keras FP32 vs LiteRT) | `< 0.5%` | `< 1.0%` | Verified on `>= 1,000` validation samples |

### 2.2 Host Build & Training Resource Caps (Sequential Protection)
- **Concurrency**: Strictly **one agent task running at a time** (`max_parallel_tasks = 1`).
- **CPU Thread Cap**: ETL, training `tf.data`, and test runners MUST cap worker threads to `<= 4` (`OMP_NUM_THREADS=4`, `TF_NUM_INTRAOP_THREADS=4`, `cv2.setNumThreads(2)`).
- **GPU & RAM Cap (Training)**: Enable `tf.config.experimental.set_memory_growth(gpu, True)` on RTX 4050 (6 GB VRAM), `batch_size <= 64`, `prefetch <= 2`, **never `.cache()` dataset in RAM**, process RSS cap `<= 6.0 GB`, total training runtime `<= 8 minutes`.
- **Secrets & Privacy**: NEVER read, print, commit, or touch `.env` or `credentials.json`. Disable online W&B network requirement (`WANDB_MODE=disabled` or offline fallback) so training never blocks or reads credentials.

---

## 3. Architecture & Interface Contracts

### 3.1 Data & 5-Point Landmark Alignment Contract (`data_contract.json`)
Owned by **Agent 02**, consumed by **Agent 03** and **Agent 04**:
- **Canonical Input Tensor**: `shape = [1, 160, 160, 3]`, `dtype = float32`, color order = `RGB`, value range = `[0.0, 1.0]` (`pixel / 255.0`).
- **Label Map**: `{"0": "female", "1": "male"}`; output tensor `shape = [1, 2]`, `dtype = float32`, calibrated `Softmax` (`sum == 1.0`).
- **5-Point Similarity Alignment (`align_face_5pt`)**:
  - YuNet detection vector layout: `[x, y, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rcm, y_rcm, x_lcm, y_lcm, score]`.
  - Agent 02 MUST empirically measure the median normalized 5-landmark positions `(re, le, nt, rcm, lcm)` across a `>= 500`-image sample of `datasets/Training` CelebA crops (with YuNet) so the canonical target template `canonical_landmarks_norm` in `data_contract.json` preserves head/hair/hijab/chin context matching CelebA framing (approx. eyes at `y ~ 0.38–0.43`, mouth at `y ~ 0.72–0.76`, horizontal eye spacing `~0.30–0.34` of width).
  - Alignment transform: `M, _ = cv2.estimateAffinePartial2D(src_5pts, dst_5pts_px, method=cv2.LMEDS)` warped via `cv2.warpAffine(image_bgr, M, (target_w, target_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)`.
  - Fallback crop (only if `M is None` or scale/determinant is degenerate): square-padded bounding-box crop (`crop_padding = 0.25`) resized with `cv2.INTER_AREA`.
- **Training Split Hygiene (`split_manifest.json`)**:
  - Do NOT delete or overwrite raw user files in `datasets/Training/` or `datasets/Validation/`.
  - For the `110` raw full-frame images (`0.jpg`..`109.jpg` in `datasets/Training/female/`), detect & 5-point-align valid single-subject female faces into `datasets/processed_aligned/female/`, quarantine unreadable/corrupt or ambiguous multi-person raw frames into an audit log, scan all `Training` and `Validation` paths for corrupt JPEG headers / zero-byte files, and record clean deterministic paths + SHA-256 summary in `split_manifest.json`.

### 3.2 Gender Classifier & LiteRT Export Contract (`saved_model/facecount.tflite`)
Owned by **Agent 03**:
- **Backbone**: Pretrained `MobileNetV2(input_shape=(160, 160, 3), alpha=0.75, weights="imagenet", include_top=False)` (or `alpha=0.50` if needed; `alpha=0.75` yields `~1.6 MB` quantized TFLite, well under `5.0 MB`).
- **Internal Input Normalization**: Model takes external `float32 RGB [0.0, 1.0]` tensor and applies `keras.layers.Rescaling(scale=2.0, offset=-1.0)` as the first graph layer so pretrained MobileNetV2 `[-1, 1]` statistics align bit-for-bit while preserving `app/config.py`'s `MODEL_INPUT_SCALE = 1.0 / 255.0`.
- **Classification Head**: `GlobalAveragePooling2D() -> Dropout(0.30) -> Dense(2, activation="softmax", dtype="float32")`.
- **Loss & Schedule**: `CategoricalCrossentropy(label_smoothing=0.05)`; Stage 1 frozen-backbone head warmup (`2–3` epochs, `lr=1e-3`), Stage 2 fine-tuning top MobileNetV2 blocks (`<= 10` epochs, `lr=1e-4` with cosine decay / ReduceLROnPlateau, EarlyStopping on `val_loss` patience `3`). Keep `BatchNormalization` layers frozen during fine-tuning to preserve pretrained running stats and quantization stability.
- **In-the-Wild & Angle Augmentations** (training pipeline only, excluded from exported TFLite):
  - Horizontal flip, rotation/roll jitter (`±20°`), zoom/aspect/translation jitter (`±12%`) for yaw/crop robustness.
  - Multi-scale low-resolution blur simulation (`28x28`–`64x64` downscale + upscale on `30%` of training samples) for small crowd faces.
  - Brightness/contrast/color-cast jitter + random rectangular cutout occlusion (`10%–20%` patch on `25%` of samples) for glasses, hands, and group overlap.
  - **Symmetric Hairline / Headwrap Frame Masking (`35%` of BOTH female and male training samples)**: Mask outer border pixels outside a randomized inner-face ellipse `((x - cx)/rx)^2 + ((y - cy)/ry)^2 > 1.0` (`cx in [76, 84], cy in [92, 102], rx in [54, 66], ry in [58, 70]` in `160x160` canonical space) with smooth cloth-like solid/shaded colors so covered hairlines (hijabs, caps, hoods) carry zero class-prior bias toward `male` and force inner-facial feature discrimination.
- **LiteRT Export**: Clone weights into a clean `float32` graph, convert with `tf.lite.Optimize.DEFAULT` dynamic-range quantization (or float16/int8 fallback only if Builtin-pure) to `saved_model/facecount.tflite`, verify `ai_edge_litert` XNNPACK loading, input `[1, 160, 160, 3] float32`, output `[1, 2] float32`, size `<= 5.0 MB`, and flip rate `< 1.0%`. Save metadata JSON `saved_model/facecount_metadata.json`.

### 3.3 Multi-Angle Detection & Aligned Serving Contract (`app/`)
Owned by **Agent 04**:
- **Model & Threshold Defaults (`app/config.py`, `DockerFile`, `static/`)**:
  - Default `MODEL_PATH` -> `BASE_DIR / "saved_model" / "facecount.tflite"` (keep `saved_model/model_gender_dynamic.tflite` in repo for instant `MODEL_FILE` env rollback, and provide `scripts/rollback_model.sh`).
  - Default `DEFAULT_DET_SCORE_THRESHOLD = 0.62` (`DETECTOR_SCORE_THRESHOLD` env default `"0.62"`). Update `static/index.html` and `static/app.js` default slider value to `0.62` (min `0.35`, max `0.90`, step `0.01` or `0.05` at `0.60`/`0.65`) and footer model label to `facecount.tflite`.
  - Copy `saved_model/facecount.tflite` (and `data_contract.json` if read at startup, or embed canonical landmarks with contract parity test) in `DockerFile`.
- **Multi-Angle YuNet Detection (`app/inference.py`)**:
  - **Primary Pass (`0°`)**: Run on `work_img` (`max_dimension = 1600`) at `det_thresh`.
  - **Auxiliary Passes (`-40°, +40°, 90° CW, 90° CCW`)**:
    - Run on downscaled `aux_base` (`aux_max_dimension = 800`) at `aux_thresh = max(det_thresh + 0.13, 0.75)` to reject rotated batik-shirt, hand-gesture, and gift-bag ribbon false positives while preserving real tilted/sideways faces (`0.85–0.96`).
    - Apply relative face-scale outlier suppression: when `>= 2` high-confidence faces (`score >= 0.85`) exist with median size `M_side = median(max(w, h))`, reject low-confidence tiny outlier boxes where `max(w, h) < 0.38 * M_side` and `det_score < 0.80`.
    - For `±40°`, expand canvas bounds (`cos/sin` bounding box) with `BORDER_REPLICATE` so corner faces are never clipped during rotation!
    - Filter candidates in pass-local coordinates via `_is_valid_face_geometry`: `mouth_mid_y > eye_mid_y`, local eye tilt `<= 42°`, `0.16 <= d_eye / max(w, h) <= 0.75`, `0.16 <= d_eye_mouth / max(w, h) <= 0.75`, and landmarks within `[x - 0.15*w, x + 1.15*w] x [y - 0.15*h, y + 1.15*h]`. (Apply basic landmark sanity on `0°` pass too for sub-`0.65` detections so lowering default threshold to `0.50` adds zero false positives!)
    - Map bounding box corners and all 5 landmarks back to `work_img` coordinates via exact inverse affine matrix; clip box to `[0, proc_w] x [0, proc_h]` and discard boxes `< 16x16` px.
  - **Cross-Angle Winner-Takes-Best Deduplication**:
    - Sort all candidates across passes by `det_score` descending.
    - Suppress lower-scoring candidate `B` against kept candidate `A` if `IoU(A, B) >= 0.30` OR `intersection(A, B) / min(area(A), area(B)) >= 0.60` OR `center_distance(A, B) <= 0.42 * min(min(w_A, h_A), min(w_B, h_B))`.
    - Because candidates are sorted by `det_score`, sideways/tilted faces naturally select the pass where the face was upright (highest YuNet score and cleanest landmarks).
- **5-Point Aligned Classification + Confidence-Gated Flip TTA**:
  - Warp each kept face directly from `work_img` to `(self._input_width, self._input_height)` using `align_face_5pt` and the canonical landmarks from `data_contract.json`.
  - Run LiteRT inference; if `max(probs) < 0.85`, run a second LiteRT invocation on the horizontally mirrored aligned RGB tensor `face_rgb[:, ::-1, :]` and average the two probability vectors before `argmax`.
- **API & Schema Stability**:
  - Maintain 100% compatibility with existing `ImageResultResponse`, `BatchPredictResponse`, `LegacyPredictResponse`, and `/api/health`.

---

## 4. Falsifiable Acceptance Criteria (Agent 05 & Agent 06 Gates)

1. **Validation Accuracy & Fairness**:
   - Upright validation accuracy `>= 97.2%`, `female` F1 `>= 0.970`, `male` F1 `>= 0.970`, subgroup recall gap `<= 1.5%`.
   - Rotated validation slice (`±35°` roll): end-to-end aligned classification accuracy `>= 95.5%` (vs legacy `facecount.tflite` `69.8%`).
2. **Multi-Angle Detection & Real Crowd Lift (`datasets/Input/`, visually verified ground truth)**:
   - `DSC00022.JPG` & `Copy_DSC00022.JPG` (sideways `90°` DSLR group of 11 male students): detects `11/11` faces (up from `8`).
   - `DSC00010.JPG` (11 male students): detects `11/11` faces with `>= 9` male predictions (up from `6M/5F` legacy).
   - `group1.jpg` (6 women + 5 men, including tilted top-right face): detects `11/11` faces (`5M/6F`).
   - `Ti-3E.jpg` (22 men + 7 hijabi women = 29 students): detects `29` faces (`0` false positives) with improved hijabi female recall (`>= 5` female predictions).
   - `group2.jpg` (3 men + 3 hijabi women = 6 students): detects `6` faces (`0` false positives) with `>= 2` female predictions.
   - `Kelompok 3.jpg`, `Kelompok 3_2.jpg`, `Kelompok3_3.jpg` (4 foreground students: 3 men + 1 hijabi woman; `Kelompok3_3.jpg` optional 1 distant passerby): detects `4` (or `4–5` on `Kelompok3_3.jpg`) real faces with **zero** hand/batik/ribbon false-positive boxes.
   - `kelompok.jpg` (5 foreground male students): detects `5` real faces (`0` batik/glass false positives).
   - `rosa3.jpg` & `rosa2.jpg`: classified as `female` (fixing legacy `rosa3.jpg` `male 0.92` misclassification); `rosa.jpg` (3 tilted hijabi women): detects `3/3` faces with `>= 2` female predictions.
   - Synthetic rotation invariance test: rotating `Pas Foto.jpg`, `rosa2.jpg`, and `group1.jpg` by `+35°`, `-35°`, and `90° CW` recovers `>= 90%` of baseline faces and preserves gender labels (`>= 90%` consistency).
   - Non-regression on frontal crowd benchmarks: `group1.jpg` (`11` faces), `Ti-3E.jpg` (`>= 29` faces).
3. **Edge Budgets & Security**:
   - `saved_model/facecount.tflite` size `<= 5.0 MB`; Keras-to-LiteRT flip rate `< 1.0%`.
   - Mean `predict_bytes` latency across all `datasets/Input/` images `<= 300 ms`; peak process RSS `<= 400 MB`.
   - All unit, integration, regression, and security checks (`MAX_UPLOAD_BYTES`, corrupt image `400`, thread lock, non-root `DockerFile`, zero secret exposure) `PASS`.
