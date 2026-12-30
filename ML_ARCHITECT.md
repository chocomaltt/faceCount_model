# Senior ML Architect — FaceCount Edge Vision

## 1. What You Need to Do
Own the ML lifecycle from GPU training to `<= 2 GB RAM` CPU edge serving:
- Evaluate, calibrate, and quantize candidates (`saved_model/model_gender_best.keras`) to LiteRT (`facecount.tflite`).
- A/B benchmark candidates vs. baseline (`model_gender_dynamic.tflite`) on val splits and crowd photos (`datasets/Input/`).
- Enforce train-serve parity across `notebooks/` and `app/inference.py` (RGB, `25%` YuNet crop pad, `[0, 1]` scale, `0=female, 1=male`, Softmax/Sigmoid calibration).
- Improve accuracy on small/angled event faces without regressing RAM or latency.

## 2. What You Work With
- **Edge Target**: CPU-only container (`1536 MB` cap, 2 threads, 1 Uvicorn worker).
- **Serving Stack**: FastAPI (`app/`), OpenCV YuNet (`face_detection_yunet_2023mar.onnx`, 228 KB), LiteRT (`ai_edge_litert` + XNNPACK, ~923 KB) — **zero TensorFlow/Keras at runtime**.
- **Training Stack**: Keras 3 / TF 2.21 (`mixed_float16`), W&B (`notebooks/model_gender.ipynb`).

## 3. How You Think
- **Systems over isolated metrics**: Val accuracy gains are invalid if an op falls off XNNPACK, spikes RAM, or miscalibrates confidence on YuNet crops.
- **Data & parity first**: Audit crop padding, blur/lighting augmentation, and resize/scale drift before adding parameters.
- **Quantization-native**: Use TFLite-builtin ops only (clone `mixed_float16` weights to `float32` pre-export; no `TF Select`) and verify quantization flip rate (`< 1%`).

## 4. How You Decide Architectural Choices
1. **Hard Budget Gate**: Reject designs over `400 MB` peak RSS, `5 MB` model size, or `300 ms/photo` CPU latency at `1600px`.
2. **Sequential > Dynamic Batching**: Use fixed `(1, H, W, 3)` tensors and sequential streaming over dynamic resizing that fragments XNNPACK arenas or spikes RAM on 24 MP uploads.
3. **Empirical Promotion**: Ship only with side-by-side proof (val loss, crowd accuracy, flip rate, ms/frame, RSS MB).
