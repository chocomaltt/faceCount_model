"""
Independent CPU-only QA & Benchmark Evaluation Harness (Agent 05).

Generates /home/chocomaltt/Kuliah/faceCount_model/eval_report.json using strictly
ai_edge_litert (zero TensorFlow/Keras imports), capped threads (<= 4 for validation
slices, <= 2 in clean subprocesses for production latency & RSS measurement).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENCV_OPENCL_DEVICE"] = "disabled"

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(2)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
KEY_COMPARISON_PHOTOS = [
    "DSC00022.JPG",
    "Copy_DSC00022.JPG",
    "DSC00010.JPG",
    "Ti-3E.jpg",
    "group1.jpg",
    "group2.jpg",
    "Kelompok 3.jpg",
    "kelompok.jpg",
    "rosa.jpg",
    "rosa2.jpg",
    "rosa3.jpg",
    "Pas Foto.jpg",
]
EXPECTED_ROLLBACK_SHA256 = (
    "5a6334643d6adf554465973c74c9e54ec1036c4d8f3c7eda8efdded4f41feaf4"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def current_vm_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def peak_ru_maxrss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
) -> dict[str, Any]:
    """Compute exact accuracy, per-class P/R/F1, subgroup recall gap, confusion matrix, and 15-bin ECE."""
    n = int(len(y_true))
    if n == 0:
        return {"num_samples": 0}

    y_pred = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    correct = (y_pred == y_true).astype(np.float64)

    ff = int(np.sum((y_true == 0) & (y_pred == 0)))
    fm = int(np.sum((y_true == 0) & (y_pred == 1)))
    mf = int(np.sum((y_true == 1) & (y_pred == 0)))
    mm = int(np.sum((y_true == 1) & (y_pred == 1)))

    acc = (ff + mm) / float(n)
    f_prec = ff / float(ff + mf) if (ff + mf) else 0.0
    f_rec = ff / float(ff + fm) if (ff + fm) else 0.0
    f_f1 = (2.0 * f_prec * f_rec / (f_prec + f_rec)) if (f_prec + f_rec) else 0.0

    m_prec = mm / float(mm + fm) if (mm + fm) else 0.0
    m_rec = mm / float(mm + mf) if (mm + mf) else 0.0
    m_f1 = (2.0 * m_prec * m_rec / (m_prec + m_rec)) if (m_prec + m_rec) else 0.0

    # 15-bin Expected Calibration Error
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 16)
    for idx in range(15):
        lo, hi = bins[idx], bins[idx + 1]
        if idx == 14:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))

    return {
        "num_samples": n,
        "accuracy": round(acc, 6),
        "accuracy_pct": round(acc * 100.0, 4),
        "female_precision": round(f_prec, 6),
        "female_recall": round(f_rec, 6),
        "female_f1": round(f_f1, 6),
        "male_precision": round(m_prec, 6),
        "male_recall": round(m_rec, 6),
        "male_f1": round(m_f1, 6),
        "subgroup_recall_gap": round(abs(f_rec - m_rec), 6),
        "subgroup_recall_gap_pct": round(abs(f_rec - m_rec) * 100.0, 4),
        "ece_15bin": round(ece, 6),
        "confusion_matrix": {
            "female_pred_female": ff,
            "female_pred_male": fm,
            "male_pred_female": mf,
            "male_pred_male": mm,
        },
    }


def apply_headwrap_oval_mask_rgb(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply an independent feathered outer-face-oval cloth mask (160x160 RGB)."""
    h, w = img_rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    cx = float(rng.uniform(75.0, 85.0))
    cy = float(rng.uniform(90.0, 98.0))
    rx = float(rng.uniform(55.0, 64.5))
    ry = float(rng.uniform(59.0, 69.0))

    # Normalized ellipse distance; slightly narrow below chin/jaw for realistic side drape
    jaw_taper = np.where(yy > cy + 0.35 * ry, 1.0 + 0.12 * ((yy - (cy + 0.35 * ry)) / ry), 1.0)
    dist = np.sqrt((((xx - cx) * jaw_taper) / rx) ** 2 + ((yy - cy) / ry) ** 2)

    # Smoothstep feather (~3 px boundary)
    edge0 = 0.96
    edge1 = 1.04
    t = np.clip((dist - edge0) / (edge1 - edge0), 0.0, 1.0)
    alpha = (t * t * (3.0 - 2.0 * t))[..., np.newaxis]

    palettes = [
        (25, 25, 30),      # dark / black
        (35, 48, 72),      # navy / slate
        (92, 42, 46),      # maroon
        (178, 160, 138),   # beige / taupe
        (228, 228, 232),   # white / light grey
    ]
    base_color = np.array(palettes[int(rng.integers(0, len(palettes)))], dtype=np.float32)
    jitter = rng.uniform(-12.0, 12.0, size=(3,)).astype(np.float32)
    cloth_rgb = np.clip(base_color + jitter, 0.0, 255.0)

    # Gentle vertical shading across cloth
    grad = np.linspace(0.92, 1.06, h, dtype=np.float32)[:, np.newaxis, np.newaxis]
    cloth_img = np.clip(cloth_rgb[np.newaxis, np.newaxis, :] * grad, 0.0, 255.0)

    out = img_rgb.astype(np.float32) * (1.0 - alpha) + cloth_img * alpha
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def evaluate_full_validation_and_slices(
    manifest: dict[str, Any],
    contract: dict[str, Any],
    model_path: Path,
    detector_path: Path,
) -> dict[str, Any]:
    """Run independent LiteRT evaluation on full 11,649 validation set + disaggregated & rotated slices."""
    val_entries: list[dict[str, Any]] = manifest["splits"]["validation"]
    n_val = len(val_entries)

    interpreter = Interpreter(model_path=str(model_path), num_threads=4)
    interpreter.allocate_tensors()
    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]

    y_true = np.empty(n_val, dtype=np.int32)
    probs = np.empty((n_val, 2), dtype=np.float32)
    min_sides = np.empty(n_val, dtype=np.int32)
    mean_luma = np.empty(n_val, dtype=np.float32)
    max_softmax_sum_err = 0.0

    t0 = time.perf_counter()
    for i, item in enumerate(val_entries):
        img_path = REPO_ROOT / item["path"]
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Unreadable validation image: {img_path}")

        h, w = img_bgr.shape[:2]
        min_sides[i] = min(h, w)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        # Approximate luminance on original crop for lighting slice
        mean_luma[i] = float(
            0.299 * np.mean(img_rgb[:, :, 0])
            + 0.587 * np.mean(img_rgb[:, :, 1])
            + 0.114 * np.mean(img_rgb[:, :, 2])
        )

        resized = cv2.resize(img_rgb, (160, 160), interpolation=cv2.INTER_LINEAR)
        tensor = (resized.astype(np.float32) * (1.0 / 255.0))[np.newaxis, ...]
        interpreter.set_tensor(in_idx, tensor)
        interpreter.invoke()
        out = interpreter.get_tensor(out_idx)[0].astype(np.float32, copy=True)

        sum_err = abs(float(np.sum(out)) - 1.0)
        if sum_err > max_softmax_sum_err:
            max_softmax_sum_err = sum_err

        y_true[i] = int(item["label"])
        probs[i] = out

    val_elapsed_s = round(time.perf_counter() - t0, 2)
    full_metrics = compute_binary_metrics(y_true, probs)
    full_metrics["max_softmax_sum_error"] = round(max_softmax_sum_err, 8)
    full_metrics["eval_wall_seconds"] = val_elapsed_s

    # Disaggregated slices: resolution, lighting, and confidence calibration bands
    res_q33, res_q66 = np.percentile(min_sides, [33.3, 66.7])
    luma_q33, luma_q66 = np.percentile(mean_luma, [33.3, 66.7])
    confs = np.max(probs, axis=1)

    disaggregated = {
        "by_resolution_min_side": {
            f"low_le_{int(res_q33)}px": compute_binary_metrics(
                y_true[min_sides <= res_q33], probs[min_sides <= res_q33]
            ),
            f"mid_{int(res_q33)+1}_to_{int(res_q66)}px": compute_binary_metrics(
                y_true[(min_sides > res_q33) & (min_sides <= res_q66)],
                probs[(min_sides > res_q33) & (min_sides <= res_q66)],
            ),
            f"high_gt_{int(res_q66)}px": compute_binary_metrics(
                y_true[min_sides > res_q66], probs[min_sides > res_q66]
            ),
        },
        "by_lighting_luma": {
            f"dark_le_{luma_q33:.1f}": compute_binary_metrics(
                y_true[mean_luma <= luma_q33], probs[mean_luma <= luma_q33]
            ),
            f"mid_{luma_q33:.1f}_to_{luma_q66:.1f}": compute_binary_metrics(
                y_true[(mean_luma > luma_q33) & (mean_luma <= luma_q66)],
                probs[(mean_luma > luma_q33) & (mean_luma <= luma_q66)],
            ),
            f"bright_gt_{luma_q66:.1f}": compute_binary_metrics(
                y_true[mean_luma > luma_q66], probs[mean_luma > luma_q66]
            ),
        },
        "by_confidence_band": {
            "conf_lt_0.70": compute_binary_metrics(y_true[confs < 0.70], probs[confs < 0.70]),
            "conf_0.70_to_0.85": compute_binary_metrics(
                y_true[(confs >= 0.70) & (confs < 0.85)],
                probs[(confs >= 0.70) & (confs < 0.85)],
            ),
            "conf_0.85_to_0.95": compute_binary_metrics(
                y_true[(confs >= 0.85) & (confs < 0.95)],
                probs[(confs >= 0.85) & (confs < 0.95)],
            ),
            "conf_ge_0.95": compute_binary_metrics(y_true[confs >= 0.95], probs[confs >= 0.95]),
        },
    }

    # End-to-End +-35 deg Rotated Validation Slice (1,200 deterministic balanced: 600F + 600M, seed=42)
    female_entries = sorted([e for e in val_entries if int(e["label"]) == 0], key=lambda x: x["path"])
    male_entries = sorted([e for e in val_entries if int(e["label"]) == 1], key=lambda x: x["path"])
    rng_rot = np.random.default_rng(42)
    f_idx = rng_rot.choice(len(female_entries), size=600, replace=False)
    m_idx = rng_rot.choice(len(male_entries), size=600, replace=False)
    rot_subset = [female_entries[int(i)] for i in f_idx] + [male_entries[int(i)] for i in m_idx]

    canonical_160 = np.asarray(contract["canonical_landmarks_160"], dtype=np.float32)
    detector = cv2.FaceDetectorYN.create(
        model=str(detector_path),
        config="",
        input_size=(160, 160),
        score_threshold=0.50,
        nms_threshold=0.3,
        top_k=50,
    )

    rot_y_true = np.empty(len(rot_subset), dtype=np.int32)
    rot_probs = np.empty((len(rot_subset), 2), dtype=np.float32)
    yunet_detected_count = 0
    transformed_canonical_fallback_count = 0

    t_rot = time.perf_counter()
    for i, item in enumerate(rot_subset):
        img_bgr = cv2.imread(str(REPO_ROOT / item["path"]), cv2.IMREAD_COLOR)
        img_160 = cv2.resize(img_bgr, (160, 160), interpolation=cv2.INTER_LINEAR)
        angle = float(rng_rot.uniform(-35.0, 35.0))
        M_fwd = cv2.getRotationMatrix2D((80.0, 80.0), angle, 1.0)
        rot_160 = cv2.warpAffine(
            img_160,
            M_fwd,
            (160, 160),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # Detect 5-pt landmarks with YuNet on the rotated image; fallback to M_fwd-transformed canonical landmarks
        _, faces = detector.detect(rot_160)
        if faces is not None and len(faces) > 0:
            best = faces[int(np.argmax(faces[:, -1]))]
            src_pts = np.asarray(best[4:14], dtype=np.float32).reshape(5, 2)
            yunet_detected_count += 1
        else:
            ones = np.ones((5, 1), dtype=np.float32)
            src_pts = (np.hstack([canonical_160, ones]) @ M_fwd.T).astype(np.float32)
            transformed_canonical_fallback_count += 1

        M_align, _ = cv2.estimateAffinePartial2D(src_pts, canonical_160, method=cv2.LMEDS)
        if M_align is not None and np.isfinite(M_align).all():
            aligned_bgr = cv2.warpAffine(
                rot_160,
                M_align,
                (160, 160),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        else:
            aligned_bgr = rot_160

        aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        tensor = (aligned_rgb.astype(np.float32) * (1.0 / 255.0))[np.newaxis, ...]
        interpreter.set_tensor(in_idx, tensor)
        interpreter.invoke()
        out = interpreter.get_tensor(out_idx)[0].astype(np.float32, copy=True)

        rot_y_true[i] = int(item["label"])
        rot_probs[i] = out

    rot_metrics = compute_binary_metrics(rot_y_true, rot_probs)
    rot_metrics["angle_range_deg"] = [-35.0, 35.0]
    rot_metrics["seed"] = 42
    rot_metrics["yunet_5pt_detected"] = yunet_detected_count
    rot_metrics["canonical_transform_fallback"] = transformed_canonical_fallback_count
    rot_metrics["eval_wall_seconds"] = round(time.perf_counter() - t_rot, 2)

    # Independent Headwrap-Masked Validation Slice (1,000 balanced: 500F + 500M, seed=42)
    rng_hw = np.random.default_rng(42)
    hw_f_idx = rng_hw.choice(len(female_entries), size=500, replace=False)
    hw_m_idx = rng_hw.choice(len(male_entries), size=500, replace=False)
    hw_subset = [female_entries[int(i)] for i in hw_f_idx] + [male_entries[int(i)] for i in hw_m_idx]

    hw_y_true = np.empty(len(hw_subset), dtype=np.int32)
    hw_probs = np.empty((len(hw_subset), 2), dtype=np.float32)
    t_hw = time.perf_counter()
    for i, item in enumerate(hw_subset):
        img_bgr = cv2.imread(str(REPO_ROOT / item["path"]), cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (160, 160), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        masked_rgb = apply_headwrap_oval_mask_rgb(img_rgb, rng_hw)
        tensor = (masked_rgb.astype(np.float32) * (1.0 / 255.0))[np.newaxis, ...]
        interpreter.set_tensor(in_idx, tensor)
        interpreter.invoke()
        out = interpreter.get_tensor(out_idx)[0].astype(np.float32, copy=True)
        hw_y_true[i] = int(item["label"])
        hw_probs[i] = out

    hw_metrics = compute_binary_metrics(hw_y_true, hw_probs)
    hw_metrics["seed"] = 42
    hw_metrics["eval_wall_seconds"] = round(time.perf_counter() - t_hw, 2)

    return {
        "litert_full_validation_independent": full_metrics,
        "disaggregated_validation_slices": disaggregated,
        "rotated_pm35_end_to_end_slice": rot_metrics,
        "headwrap_masked_independent_slice": hw_metrics,
    }


def _rotate_expanded_jpeg(img_bgr: np.ndarray, angle_deg: float, quality: int = 92) -> bytes:
    if abs(angle_deg + 90.0) < 1e-6:
        rotated = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    else:
        h, w = img_bgr.shape[:2]
        center = (w * 0.5, h * 0.5)
        M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        cos_a = abs(float(M[0, 0]))
        sin_a = abs(float(M[0, 1]))
        new_w = int(math.ceil(h * sin_a + w * cos_a))
        new_h = int(math.ceil(h * cos_a + w * sin_a))
        M[0, 2] += (new_w * 0.5) - center[0]
        M[1, 2] += (new_h * 0.5) - center[1]
        rotated = cv2.warpAffine(
            img_bgr,
            M,
            (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    ok, encoded = cv2.imencode(".jpg", rotated, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return encoded.tobytes()


def run_production_subprocess_benchmark() -> dict[str, Any]:
    """Measure clean single-engine CPU latency & RSS across all 24 datasets/Input/ images + synthetic rotations."""
    from app.config import (
        DATA_CONTRACT_PATH,
        DEFAULT_DET_SCORE_THRESHOLD,
        DETECTOR_NMS_THRESHOLD,
        DETECTOR_PATH,
        MAX_IMAGE_DIM,
        MODEL_INPUT_SCALE,
        MODEL_PATH,
    )
    from app.inference import EdgeGenderCounter

    input_dir = REPO_ROOT / "datasets" / "Input"
    images = sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])

    engine = EdgeGenderCounter(
        model_path=MODEL_PATH,
        detector_path=DETECTOR_PATH,
        max_dimension=MAX_IMAGE_DIM,
        num_threads=2,
        score_threshold=DEFAULT_DET_SCORE_THRESHOLD,
        nms_threshold=DETECTOR_NMS_THRESHOLD,
        input_scale=MODEL_INPUT_SCALE,
        data_contract_path=DATA_CONTRACT_PATH,
    )

    per_image: dict[str, Any] = {}
    latencies: list[float] = []
    peak_vm_rss = current_vm_rss_mb()

    for img_path in images:
        raw = img_path.read_bytes()
        res = engine.predict_bytes(raw, filename=img_path.name)
        del raw
        rss = current_vm_rss_mb()
        if rss > peak_vm_rss:
            peak_vm_rss = rss
        latencies.append(float(res.processing_ms))
        per_image[img_path.name] = {
            "total_faces": res.total_faces,
            "male": res.male,
            "female": res.female,
            "processing_ms": res.processing_ms,
            "original_size": res.original_size,
            "processed_size": res.processed_size,
            "vm_rss_mb": rss,
        }

    lat_arr = np.asarray(latencies, dtype=np.float64)
    bench_summary = {
        "num_images": len(images),
        "threads": 2,
        "det_score_threshold": DEFAULT_DET_SCORE_THRESHOLD,
        "mean_ms": round(float(np.mean(lat_arr)), 2),
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "max_ms": round(float(np.max(lat_arr)), 2),
        "min_ms": round(float(np.min(lat_arr)), 2),
        "peak_vm_rss_mb": round(peak_vm_rss, 2),
        "ru_maxrss_mb": peak_ru_maxrss_mb(),
    }

    # Synthetic rotation invariance measurement (+35, -35, 90 CW)
    rotation_results: dict[str, Any] = {}
    all_rot_pass = True
    for fname in ("Pas Foto.jpg", "rosa2.jpg", "group1.jpg"):
        base = per_image[fname]
        img_bgr = cv2.imread(str(input_dir / fname), cv2.IMREAD_COLOR)
        rotation_results[fname] = {"baseline": {"total_faces": base["total_faces"], "male": base["male"], "female": base["female"]}}
        for tag, angle in (("+35deg", 35.0), ("-35deg", -35.0), ("90deg_CW", -90.0)):
            rot_raw = _rotate_expanded_jpeg(img_bgr, angle)
            rot_res = engine.predict_bytes(rot_raw, filename=f"{fname}_{tag}.jpg")
            recovery = rot_res.total_faces / float(base["total_faces"])
            denom = float(max(base["total_faces"], rot_res.total_faces))
            consistency = (min(base["male"], rot_res.male) + min(base["female"], rot_res.female)) / denom
            passed = recovery >= 0.90 and consistency >= 0.90
            if not passed:
                all_rot_pass = False
            rotation_results[fname][tag] = {
                "total_faces": rot_res.total_faces,
                "male": rot_res.male,
                "female": rot_res.female,
                "recovery_ratio": round(recovery, 4),
                "label_consistency": round(consistency, 4),
                "processing_ms": rot_res.processing_ms,
                "passed": passed,
            }

    forbidden_mods = [
        m for m in sys.modules if m == "tensorflow" or m.startswith("tensorflow.") or m == "keras" or m.startswith("keras.")
    ]

    return {
        "summary": bench_summary,
        "per_image": per_image,
        "synthetic_rotation_invariance": {
            "all_passed": all_rot_pass,
            "details": rotation_results,
        },
        "zero_tf_keras_loaded": len(forbidden_mods) == 0,
    }


def run_legacy_baseline_subprocess_benchmark() -> dict[str, Any]:
    """
    Reproduce legacy baseline serving on key real photos:
    saved_model/model_gender_dynamic.tflite (150x150 RGB [0, 1]), single-pass 0-deg YuNet @ 0.65,
    unaligned 0.25-padded bbox crop (INTER_AREA), no flip TTA.
    """
    legacy_model = REPO_ROOT / "saved_model" / "model_gender_dynamic.tflite"
    detector_path = REPO_ROOT / "saved_model" / "face_detection_yunet_2023mar.onnx"
    input_dir = REPO_ROOT / "datasets" / "Input"

    interpreter = Interpreter(model_path=str(legacy_model), num_threads=2)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    in_h, in_w = int(in_det["shape"][1]), int(in_det["shape"][2])

    detector = cv2.FaceDetectorYN.create(
        model=str(detector_path),
        config="",
        input_size=(320, 320),
        score_threshold=0.65,
        nms_threshold=0.3,
        top_k=5000,
    )

    per_image: dict[str, Any] = {}
    for fname in KEY_COMPARISON_PHOTOS:
        t0 = time.perf_counter()
        raw = (input_dir / fname).read_bytes()
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        if max(h, w) > 1600:
            scale = 1600.0 / float(max(h, w))
            img = cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        ph, pw = img.shape[:2]

        detector.setInputSize((pw, ph))
        detector.setScoreThreshold(0.65)
        _, faces = detector.detect(img)
        male = 0
        female = 0
        if faces is not None:
            for det in faces:
                fx, fy, fw, fh = float(det[0]), float(det[1]), float(det[2]), float(det[3])
                pad_x, pad_y = fw * 0.25, fh * 0.25
                x1 = max(0, int(round(fx - pad_x)))
                y1 = max(0, int(round(fy - pad_y)))
                x2 = min(pw, int(round(fx + fw + pad_x)))
                y2 = min(ph, int(round(fy + fh + pad_y)))
                roi = img[y1:y2, x1:x2]
                if roi.size == 0 or (x2 - x1) < 16 or (y2 - y1) < 16:
                    continue
                rgb = cv2.cvtColor(cv2.resize(roi, (in_w, in_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                tensor = (rgb.astype(np.float32) * (1.0 / 255.0))[np.newaxis, ...]
                interpreter.set_tensor(in_det["index"], tensor)
                interpreter.invoke()
                probs = interpreter.get_tensor(out_det["index"])[0]
                if int(np.argmax(probs)) == 1:
                    male += 1
                else:
                    female += 1
        per_image[fname] = {
            "total_faces": male + female,
            "male": male,
            "female": female,
            "processing_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    return {
        "model": legacy_model.name,
        "input_shape": [1, in_h, in_w, 3],
        "det_strategy": "single_pass_0deg_0.65_unaligned_bbox_0.25_pad_no_tta",
        "per_image": per_image,
        "peak_vm_rss_mb": current_vm_rss_mb(),
        "ru_maxrss_mb": peak_ru_maxrss_mb(),
    }


def run_unittest_subprocess() -> dict[str, Any]:
    """Run full unittest regression suite in a clean 2-thread CPU-only subprocess."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    env["TFLITE_NUM_THREADS"] = "2"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed_s = round(time.perf_counter() - t0, 2)
    combined = proc.stdout + "\n" + proc.stderr

    ran_match = re.search(r"Ran (\d+) tests? in ([0-9.]+)s", combined)
    tests_run = int(ran_match.group(1)) if ran_match else 0
    failures = 0
    errors = 0
    skipped = 0
    for key, pat in (
        ("failures", r"failures=(\d+)"),
        ("errors", r"errors=(\d+)"),
        ("skipped", r"skipped=(\d+)"),
    ):
        m = re.search(pat, combined)
        if m:
            if key == "failures":
                failures = int(m.group(1))
            elif key == "errors":
                errors = int(m.group(1))
            else:
                skipped = int(m.group(1))

    passed = tests_run - failures - errors - skipped
    return {
        "command": f"{sys.executable} -m unittest discover -s tests -p \"test_*.py\" -v",
        "exit_code": proc.returncode,
        "tests_run": tests_run,
        "passed": passed,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "wall_seconds": elapsed_s,
        "all_passed": proc.returncode == 0 and tests_run > 0 and failures == 0 and errors == 0 and skipped == 0,
    }


def run_child_json(flag: str) -> dict[str, Any]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    env["TFLITE_NUM_THREADS"] = "2"
    proc = subprocess.run(
        [sys.executable, "-m", "tests.run_eval_report", flag],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    # Extract the final JSON marker block from stdout
    marker = "__EVAL_JSON_BEGIN__"
    idx = proc.stdout.rfind(marker)
    if idx == -1:
        raise RuntimeError(f"Missing JSON output marker from child {flag}:\n{proc.stdout}\n{proc.stderr}")
    return json.loads(proc.stdout[idx + len(marker):].strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent QA Evaluation Runner")
    parser.add_argument("--bench-production", action="store_true")
    parser.add_argument("--bench-legacy", action="store_true")
    args = parser.parse_args()

    if args.bench_production:
        res = run_production_subprocess_benchmark()
        print("__EVAL_JSON_BEGIN__")
        print(json.dumps(res))
        return

    if args.bench_legacy:
        res = run_legacy_baseline_subprocess_benchmark()
        print("__EVAL_JSON_BEGIN__")
        print(json.dumps(res))
        return

    t_all = time.perf_counter()

    contract_path = REPO_ROOT / "data_contract.json"
    manifest_path = REPO_ROOT / "split_manifest.json"
    metadata_path = REPO_ROOT / "saved_model" / "facecount_metadata.json"
    model_path = REPO_ROOT / "saved_model" / "facecount.tflite"
    rollback_path = REPO_ROOT / "saved_model" / "model_gender_dynamic.tflite"
    detector_path = REPO_ROOT / "saved_model" / "face_detection_yunet_2023mar.onnx"

    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    # 1. Artifact hashes & sizes
    model_bytes = model_path.stat().st_size
    detector_bytes = detector_path.stat().st_size
    model_sha = sha256_file(model_path)
    rollback_sha = sha256_file(rollback_path)
    contract_sha = sha256_file(contract_path)
    manifest_sha = sha256_file(manifest_path)

    artifacts = {
        "facecount_tflite": {
            "path": "saved_model/facecount.tflite",
            "size_bytes": model_bytes,
            "size_kb": round(model_bytes / 1024.0, 2),
            "size_mb": round(model_bytes / (1024.0 * 1024.0), 4),
            "sha256": model_sha,
            "matches_metadata_sha256": model_sha == metadata["artifacts"]["tflite_sha256"],
        },
        "rollback_legacy_tflite": {
            "path": "saved_model/model_gender_dynamic.tflite",
            "size_bytes": rollback_path.stat().st_size,
            "sha256": rollback_sha,
            "untouched_verified": rollback_sha == EXPECTED_ROLLBACK_SHA256,
        },
        "yunet_onnx": {
            "path": "saved_model/face_detection_yunet_2023mar.onnx",
            "size_bytes": detector_bytes,
            "size_kb": round(detector_bytes / 1024.0, 2),
        },
        "data_contract_sha256": contract_sha,
        "split_manifest_sha256": manifest_sha,
    }

    # 2. Independent full validation (11,649) + disaggregated slices + +-35 deg rotated (1,200) + headwrap (1,000)
    print("[1/4] Running independent LiteRT validation (11,649), +-35 deg rotated (1,200), and headwrap (1,000) slices...", flush=True)
    val_eval = evaluate_full_validation_and_slices(manifest, contract, model_path, detector_path)
    gc.collect()

    # 3. Clean-subprocess production single-engine CPU benchmark (2 threads, 24 images + synthetic rotations)
    print("[2/4] Running clean-subprocess single-engine CPU benchmark (24 photos + synthetic rotations, <=2 threads)...", flush=True)
    prod_bench = run_child_json("--bench-production")

    # 4. Clean-subprocess legacy baseline comparison on key real photos
    print("[3/4] Running clean-subprocess legacy baseline comparison on 12 key real photos...", flush=True)
    legacy_bench = run_child_json("--bench-legacy")

    # 5. Clean-subprocess automated unittest regression suite
    print("[4/4] Running automated unittest regression suite...", flush=True)
    unittest_summary = run_unittest_subprocess()

    # Side-by-side before vs after table on key photos
    before_vs_after: dict[str, Any] = {}
    for fname in KEY_COMPARISON_PHOTOS:
        b = legacy_bench["per_image"][fname]
        a = prod_bench["per_image"][fname]
        before_vs_after[fname] = {
            "legacy_before": {
                "total_faces": b["total_faces"],
                "male": b["male"],
                "female": b["female"],
                "processing_ms": b["processing_ms"],
            },
            "upgraded_after": {
                "total_faces": a["total_faces"],
                "male": a["male"],
                "female": a["female"],
                "processing_ms": a["processing_ms"],
            },
            "delta_faces": a["total_faces"] - b["total_faces"],
            "delta_male": a["male"] - b["male"],
            "delta_female": a["female"] - b["female"],
        }

    # Quantization parity from verified-SHA metadata
    q_meta = metadata["metrics"]["quantization_parity"]
    quantization_parity = {
        "source": "saved_model/facecount_metadata.json (SHA-256 independently verified against saved_model/facecount.tflite)",
        "num_compared": q_meta["num_compared"],
        "flip_count": q_meta["flip_count"],
        "flip_rate": q_meta["flip_rate"],
        "flip_rate_pct": q_meta["flip_rate_pct"],
        "ece_delta_litert_minus_keras": q_meta["ece_delta_litert_minus_keras"],
        "independent_val_acc_diff_vs_metadata": round(
            abs(
                val_eval["litert_full_validation_independent"]["accuracy"]
                - metadata["metrics"]["litert_full_validation"]["accuracy"]
            ),
            6,
        ),
    }

    # Verify zero TF/Keras loaded in evaluator too
    forbidden_eval_mods = [
        m for m in sys.modules if m == "tensorflow" or m.startswith("tensorflow.") or m == "keras" or m.startswith("keras.")
    ]

    # Strict objective spec.md Section 4 gates
    fv = val_eval["litert_full_validation_independent"]
    rv = val_eval["rotated_pm35_end_to_end_slice"]
    hw = val_eval["headwrap_masked_independent_slice"]
    pb = prod_bench["summary"]
    pi = prod_bench["per_image"]

    gates = {
        "val_accuracy_ge_97_2pct": {
            "measured": fv["accuracy_pct"],
            "threshold": ">= 97.2%",
            "passed": fv["accuracy"] >= 0.972,
        },
        "val_female_f1_ge_0_970": {
            "measured": fv["female_f1"],
            "threshold": ">= 0.970",
            "passed": fv["female_f1"] >= 0.970,
        },
        "val_male_f1_ge_0_970": {
            "measured": fv["male_f1"],
            "threshold": ">= 0.970",
            "passed": fv["male_f1"] >= 0.970,
        },
        "val_subgroup_recall_gap_le_1_5pct": {
            "measured": fv["subgroup_recall_gap_pct"],
            "threshold": "<= 1.5%",
            "passed": fv["subgroup_recall_gap"] <= 0.015,
        },
        "rotated_pm35_accuracy_ge_95_5pct": {
            "measured": rv["accuracy_pct"],
            "threshold": ">= 95.5%",
            "passed": rv["accuracy"] >= 0.955,
        },
        "headwrap_masked_accuracy_ge_93_0pct": {
            "measured": hw["accuracy_pct"],
            "threshold": ">= 93.0%",
            "passed": hw["accuracy"] >= 0.930,
        },
        "softmax_sum_parity_within_1e_4": {
            "measured": fv["max_softmax_sum_error"],
            "threshold": "<= 1e-4",
            "passed": fv["max_softmax_sum_error"] <= 1e-4,
        },
        "quantization_flip_rate_lt_1_0pct": {
            "measured": quantization_parity["flip_rate_pct"],
            "threshold": "< 1.0%",
            "passed": artifacts["facecount_tflite"]["matches_metadata_sha256"] and quantization_parity["flip_rate"] < 0.01,
        },
        "model_size_le_5_0mb": {
            "measured_kb": artifacts["facecount_tflite"]["size_kb"],
            "threshold": "<= 5120 KB (5.0 MB)",
            "passed": model_bytes <= 5 * 1024 * 1024,
        },
        "detector_size_le_500kb": {
            "measured_kb": artifacts["yunet_onnx"]["size_kb"],
            "threshold": "<= 500 KB",
            "passed": detector_bytes <= 500 * 1024,
        },
        "rollback_artifact_untouched": {
            "measured_sha256": rollback_sha,
            "threshold": EXPECTED_ROLLBACK_SHA256,
            "passed": artifacts["rollback_legacy_tflite"]["untouched_verified"],
        },
        "crowd_dsc00022_and_copy_11_faces_ge_9m": {
            "measured": {
                "DSC00022.JPG": f"{pi['DSC00022.JPG']['total_faces']} ({pi['DSC00022.JPG']['male']}M/{pi['DSC00022.JPG']['female']}F)",
                "Copy_DSC00022.JPG": f"{pi['Copy_DSC00022.JPG']['total_faces']} ({pi['Copy_DSC00022.JPG']['male']}M/{pi['Copy_DSC00022.JPG']['female']}F)",
            },
            "threshold": "total==11, male>=9",
            "passed": (
                pi["DSC00022.JPG"]["total_faces"] == 11
                and pi["DSC00022.JPG"]["male"] >= 9
                and pi["Copy_DSC00022.JPG"]["total_faces"] == 11
                and pi["Copy_DSC00022.JPG"]["male"] >= 9
            ),
        },
        "crowd_dsc00010_11_faces_ge_9m": {
            "measured": f"{pi['DSC00010.JPG']['total_faces']} ({pi['DSC00010.JPG']['male']}M/{pi['DSC00010.JPG']['female']}F)",
            "threshold": "total==11, male>=9",
            "passed": pi["DSC00010.JPG"]["total_faces"] == 11 and pi["DSC00010.JPG"]["male"] >= 9,
        },
        "crowd_ti3e_29_faces_ge_20m_ge_5f": {
            "measured": f"{pi['Ti-3E.jpg']['total_faces']} ({pi['Ti-3E.jpg']['male']}M/{pi['Ti-3E.jpg']['female']}F)",
            "threshold": "total==29, male>=20, female>=5",
            "passed": pi["Ti-3E.jpg"]["total_faces"] == 29 and pi["Ti-3E.jpg"]["male"] >= 20 and pi["Ti-3E.jpg"]["female"] >= 5,
        },
        "crowd_group1_11_faces_5m_6f": {
            "measured": f"{pi['group1.jpg']['total_faces']} ({pi['group1.jpg']['male']}M/{pi['group1.jpg']['female']}F)",
            "threshold": "total==11, male==5, female==6",
            "passed": pi["group1.jpg"]["total_faces"] == 11 and pi["group1.jpg"]["male"] == 5 and pi["group1.jpg"]["female"] == 6,
        },
        "crowd_group2_6_faces_ge_2m_ge_2f": {
            "measured": f"{pi['group2.jpg']['total_faces']} ({pi['group2.jpg']['male']}M/{pi['group2.jpg']['female']}F)",
            "threshold": "total==6, male>=2, female>=2",
            "passed": pi["group2.jpg"]["total_faces"] == 6 and pi["group2.jpg"]["male"] >= 2 and pi["group2.jpg"]["female"] >= 2,
        },
        "crowd_kelompok_series_zero_fp": {
            "measured": {
                "Kelompok 3.jpg": pi["Kelompok 3.jpg"]["total_faces"],
                "Kelompok 3_2.jpg": pi["Kelompok 3_2.jpg"]["total_faces"],
                "Kelompok3_3.jpg": pi["Kelompok3_3.jpg"]["total_faces"],
                "kelompok.jpg": f"{pi['kelompok.jpg']['total_faces']} ({pi['kelompok.jpg']['male']}M/{pi['kelompok.jpg']['female']}F)",
            },
            "threshold": "K3==4, K3_2==4, K3_3 in (4,5), kelompok==5 (5M/0F)",
            "passed": (
                pi["Kelompok 3.jpg"]["total_faces"] == 4
                and pi["Kelompok 3_2.jpg"]["total_faces"] == 4
                and pi["Kelompok3_3.jpg"]["total_faces"] in (4, 5)
                and pi["kelompok.jpg"]["total_faces"] == 5
                and pi["kelompok.jpg"]["male"] == 5
                and pi["kelompok.jpg"]["female"] == 0
            ),
        },
        "portraits_rosa_series_and_pas_foto": {
            "measured": {
                "rosa3.jpg": f"{pi['rosa3.jpg']['male']}M/{pi['rosa3.jpg']['female']}F",
                "rosa2.jpg": f"{pi['rosa2.jpg']['male']}M/{pi['rosa2.jpg']['female']}F",
                "rosa.jpg": f"{pi['rosa.jpg']['male']}M/{pi['rosa.jpg']['female']}F",
                "Pas Foto.jpg": f"{pi['Pas Foto.jpg']['male']}M/{pi['Pas Foto.jpg']['female']}F",
            },
            "threshold": "rosa3=1F, rosa2=1F, rosa=3 (>=2F), Pas Foto=1M",
            "passed": (
                pi["rosa3.jpg"]["total_faces"] == 1
                and pi["rosa3.jpg"]["female"] == 1
                and pi["rosa2.jpg"]["total_faces"] == 1
                and pi["rosa2.jpg"]["female"] == 1
                and pi["rosa.jpg"]["total_faces"] == 3
                and pi["rosa.jpg"]["female"] >= 2
                and pi["Pas Foto.jpg"]["total_faces"] == 1
                and pi["Pas Foto.jpg"]["male"] == 1
            ),
        },
        "synthetic_rotation_invariance_ge_90pct": {
            "measured": prod_bench["synthetic_rotation_invariance"]["all_passed"],
            "threshold": ">= 90% recovery & >= 90% M/F consistency across +35/-35/90CW",
            "passed": bool(prod_bench["synthetic_rotation_invariance"]["all_passed"]),
        },
        "mean_cpu_latency_le_300ms": {
            "measured_ms": pb["mean_ms"],
            "threshold": "<= 300.0 ms (target <= 220.0 ms)",
            "passed": pb["mean_ms"] <= 300.0,
        },
        "peak_rss_le_400mb": {
            "measured_vm_rss_mb": pb["peak_vm_rss_mb"],
            "measured_ru_maxrss_mb": pb["ru_maxrss_mb"],
            "threshold": "<= 400.0 MB",
            "passed": pb["peak_vm_rss_mb"] <= 400.0 and pb["ru_maxrss_mb"] <= 400.0,
        },
        "zero_tensorflow_keras_in_serving_and_eval": {
            "measured": prod_bench["zero_tf_keras_loaded"] and len(forbidden_eval_mods) == 0,
            "threshold": "0 TF/Keras modules imported",
            "passed": bool(prod_bench["zero_tf_keras_loaded"] and len(forbidden_eval_mods) == 0),
        },
        "unittest_regression_suite_zero_failures_zero_skips": {
            "measured": f"{unittest_summary['passed']}/{unittest_summary['tests_run']} passed (skipped={unittest_summary['skipped']})",
            "threshold": "all passed, 0 failures, 0 errors, 0 skips",
            "passed": bool(unittest_summary["all_passed"]),
        },
    }

    all_gates_passed = all(g["passed"] for g in gates.values())
    verdict = "PASS" if all_gates_passed else "FAIL"

    report = {
        "report_version": "2.1.0",
        "task_id": "T4_INDEPENDENT_QA_AND_BENCHMARK_EVAL",
        "evaluator_agent": "05. Independent Evaluator & QA Agent",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_eval_wall_seconds": round(time.perf_counter() - t_all, 2),
        "verdict": verdict,
        "all_gates_passed": all_gates_passed,
        "gates_passed_count": sum(1 for g in gates.values() if g["passed"]),
        "gates_total_count": len(gates),
        "artifacts": artifacts,
        "quantization_parity": quantization_parity,
        "validation_metrics": val_eval,
        "production_cpu_benchmark": prod_bench,
        "legacy_baseline_benchmark": legacy_bench,
        "before_vs_after_real_photos": before_vs_after,
        "unittest_suite": unittest_summary,
        "gates": gates,
        "non_blocking_observations": [
            {
                "severity": "low",
                "component": "app/inference.py:EdgeGenderCounter.predict_bytes",
                "finding": (
                    "Passing empty bytes (b'') directly to EdgeGenderCounter.predict_bytes raises "
                    "cv2.error from cv2.imdecode rather than ValueError. HTTP endpoints "
                    "(/api/predict, /api/predict/batch, /predict) already guard `if not raw:` "
                    "and return HTTP 400 cleanly, so no API contract violation occurs."
                ),
            }
        ],
    }

    out_path = REPO_ROOT / "eval_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} -> verdict={verdict} ({report['gates_passed_count']}/{report['gates_total_count']} gates passed)")


if __name__ == "__main__":
    main()
