# ADR 0001: Multi-Angle YuNet, 5-Point Landmark Alignment, and Calibrated MobileNetV2 for 2 GB Edge Serving

- **Status**: Accepted
- **Date**: 2026-12-29
- **Deciders**: Staff Orchestrator & Spec Architect (`Agent 01`)
- **Related**: [spec.md](file:///home/chocomaltt/Kuliah/faceCount_model/spec.md), [data_contract.json](file:///home/chocomaltt/Kuliah/faceCount_model/data_contract.json), [eval_report.json](file:///home/chocomaltt/Kuliah/faceCount_model/eval_report.json), [threat_model.md](file:///home/chocomaltt/Kuliah/faceCount_model/threat_model.md)

---

## 1. Context & Problem Statement

Production testing of FaceCount v2.0 (`859b5ef2`: single-pass `0°` YuNet @ `0.65` + axis-aligned box crops + scratch 4-layer `150×150` CNN) exposed four accuracy failures under real event photography while operating within a strict **CPU-only `<= 2 GB RAM` edge container budget** (`<= 400 MB` process RSS, `<= 300 ms/photo` mean latency on 2 threads, zero TensorFlow/Keras runtime):

1. **Missed tilted & sideways faces**: Single-angle `0°` YuNet missed rotated DSLR group shots (`DSC00022.JPG`: `8/11` detected) and steep head roll (`> 35°`).
2. **Geometric train-serve skew**: Slicing axis-aligned bounding boxes discarded YuNet's free 5-point landmarks (`det[4:14]`), feeding tilted faces into a classifier trained on upright, eye-aligned CelebA crops (`69.8%` accuracy at `30°` tilt).
3. **Covered-hairline (hijab) shortcut bias**: CelebA contains ~0% hijab coverage, and `BORDER_REFLECT_101` created hair-stripe artifacts—causing hijabi women (`rosa3.jpg`, `Ti-3E.jpg`) to be misclassified as `male` (`> 0.90` confidence).
4. **Dataset contamination**: `datasets/Training/female/` mixed `110` uncropped full-room smartphone photos (`0.jpg..109.jpg`) into aligned CelebA face crops, injecting background shortcuts.

---

## 2. Options Considered

### A. Orientation & Cropping Pipeline
1. **360° Rotation Augmentation Only (Rejected)**: Forces a sub-2 MB classifier to spend capacity learning rotational invariance while still failing when `0°` YuNet drops sideways faces altogether.
2. **Full-Resolution `1600px` Multi-Angle YuNet Passes (Rejected)**: Running 5 passes at `1600px` pushes 2-thread CPU latency past `600 ms/photo` and balloons rotated canvas allocations.
3. **Hybrid `1600px` Primary + `800px` Auxiliary Passes + 5-Point `LMEDS` Similarity Alignment (Selected)**: Primary `0°` pass runs at `1600px` (`0.62` threshold); four auxiliary passes (`-40°, +40°, -90°, +90°`) run on an `800px` downscaled raster with a stricter `max(thresh + 0.13, 0.75)` score floor, anatomical landmark checks, cross-angle NMS, and `cv2.estimateAffinePartial2D(..., cv2.LMEDS)` warping to canonical CelebA coordinates.

### B. Classifier Backbone & Debiasing
1. **Retrain Scratch 4-Conv CNN (Rejected)**: Lacks pretrained low-level pose/illumination priors and produced uncalibrated `sigmoid` outputs.
2. **EfficientNet-B0 / ResNet-50 (Rejected)**: Larger binary footprint (`4.5–25 MB`), higher CPU latency, and fragile TFLite quantization behavior.
3. **MobileNetV2 (`alpha=0.75`, `160×160×3`, Softmax) + Symmetric `35%` Headwrap Masking (Selected)**: Depthwise-separable convolutions map natively to LiteRT XNNPACK Builtins (`1.58 MB` dynamic-quantized). Masking outer hairline/headwrap regions equally (`35%`) across *both* male and female training samples forces inner-face discrimination and removes hijab class-prior bias.

### C. Serving Memory Model
1. **Dynamic Tensor Batching (`[-1, 160, 160, 3]`) (Rejected)**: Repeated `resize_tensor_input()` reallocates XNNPACK arenas, while parallel multi-photo decoding risks OOM on 24 MP bursts.
2. **Fixed `[1, 160, 160, 3]` Sequential Execution + `< 0.85` Confidence-Gated Flip TTA (Selected)**: Keeps memory flat under `threading.Lock()` and spends a second `~1.5 ms` TTA pass only on ambiguous faces (`~15%` of crops).

---

## 3. Decision

Adopt the **Hybrid Multi-Angle YuNet + 5-Point Canonical Alignment + Calibrated MobileNetV2 (`alpha=0.75`) LiteRT** architecture defined in [spec.md](file:///home/chocomaltt/Kuliah/faceCount_model/spec.md) and locked by [data_contract.json](file:///home/chocomaltt/Kuliah/faceCount_model/data_contract.json):
- Clean and align raw full-frame training portraits into `datasets/processed_aligned/` without mutating raw datasets.
- Embed `Rescaling(scale=2.0, offset=-1.0)` inside the Keras graph so external serving keeps `[0, 1]` RGB scaling (`1.0 / 255.0`).
- Retain `saved_model/model_gender_dynamic.tflite` (`[1, 150, 150, 3]`) untouched and dynamically inspect `input_details["shape"]` at startup so `MODEL_FILE` env override ([scripts/rollback_model.sh](file:///home/chocomaltt/Kuliah/faceCount_model/scripts/rollback_model.sh)) provides zero-code rollback.

---

## 4. Consequences & Measured Trade-Offs

### Positive
- **Accuracy & Fairness**: Full validation accuracy reached **`97.54%`** (`0.39%` M/F recall gap, `0.309%` quantization flip rate); `±35°` rotated slice jumped from `69.8%` → **`97.42%`**; headwrap-masked slice reached **`96.00%`**.
- **Real Event Recovery**: Sideways 24 MP DSLR crowd (`DSC00022.JPG`) improved from `8/11` → **`11/11`** faces; synthetic `+35°/-35°/90° CW` rotation achieved **`100%`** recovery and label consistency with **`0`** false positives across all 24 `datasets/Input/` photos.
- **Zero Runtime Bloat**: Pure LiteRT Builtins + headless OpenCV (`0` TensorFlow/Keras packages in production).

### Costs & Mitigations
- **Model Size (`+655 KB`)**: Increased from `923 KB` → `1,578 KB` (`1.54 MiB`), well below the `5.0 MB` edge gate.
- **CPU Latency (`+60 ms` mean)**: Multi-angle passes + alignment average **`190.8 ms/photo`** (`p95 306.3 ms`) across 24 photos on 2 threads—safely within the `<= 300 ms` mean budget.
- **Peak Memory**: Measured at **`312.7 MB` VmRSS** (`383.4 MB` `ru_maxrss`), within the `400 MB` process gate and `1536 MB` container cap.
