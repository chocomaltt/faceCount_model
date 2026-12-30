#!/usr/bin/env python3
"""Deterministic data contract, 5-point alignment, and split manifest builder.

Task T1_DATA_CONTRACT_AND_ALIGNMENT_MANIFEST (spec.md Section 3.1).
CPU-only, <= 4 worker threads, deterministic (seed=42), never modifies raw data.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import concurrent.futures
import hashlib
import io
import json
import math
import random
import resource
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageFile

# Fail closed on truncated/corrupt JPEGs during verification.
ImageFile.LOAD_TRUNCATED_IMAGES = False
cv2.setNumThreads(2)

REPO_ROOT = Path(__file__).resolve().parent.parent
YUNET_PATH = REPO_ROOT / "saved_model" / "face_detection_yunet_2023mar.onnx"
DATASETS_DIR = REPO_ROOT / "datasets"
PROCESSED_FEMALE_DIR = DATASETS_DIR / "processed_aligned" / "female"
DATA_CONTRACT_PATH = REPO_ROOT / "data_contract.json"
SPLIT_MANIFEST_PATH = REPO_ROOT / "split_manifest.json"

SEED = 42
TARGET_SIZE = 160
MAX_WORKERS = 4
SAMPLE_PER_CLASS = 350  # 700 total -> guarantees >= 600 valid detections
RAW_DET_MAX_DIM = 1600
RAW_DET_SCORE_THRESHOLD = 0.60
FALLBACK_CROP_PADDING = 0.25

LANDMARK_ORDER = [
    "right_eye",
    "left_eye",
    "nose_tip",
    "right_mouth_corner",
    "left_mouth_corner",
]


def create_yunet(width: int, height: int, score_threshold: float = 0.50) -> cv2.FaceDetectorYN:
    return cv2.FaceDetectorYN.create(
        model=str(YUNET_PATH),
        config="",
        input_size=(int(width), int(height)),
        score_threshold=float(score_threshold),
        nms_threshold=0.30,
        top_k=5000,
    )


def measure_canonical_landmarks(
    female_celeba: list[Path],
    male_celeba: list[Path],
    seed: int = SEED,
    sample_per_class: int = SAMPLE_PER_CLASS,
) -> tuple[list[list[float]], list[list[float]], dict[str, Any]]:
    """Measure median normalized 5-point YuNet landmarks on CelebA crops resized to 160x160."""
    rng = random.Random(seed)
    fem_sample = rng.sample(female_celeba, min(sample_per_class, len(female_celeba)))
    male_sample = rng.sample(male_celeba, min(sample_per_class, len(male_celeba)))

    detector = create_yunet(TARGET_SIZE, TARGET_SIZE, score_threshold=0.50)
    landmarks_list: list[np.ndarray] = []
    female_detected = 0
    male_detected = 0

    for cls_name, paths in (("female", fem_sample), ("male", male_sample)):
        for path in paths:
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                continue
            resized = cv2.resize(img, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
            _, faces = detector.detect(resized)
            if faces is None or len(faces) == 0:
                continue
            # Pick highest-confidence detection on the single-face CelebA crop.
            best_idx = int(np.argmax(faces[:, 14]))
            pts = faces[best_idx, 4:14].reshape(5, 2).astype(np.float64) / float(TARGET_SIZE)
            # Basic sanity check: eyes above nose above mouth, right eye left of left eye in image coords.
            if not (0.0 < pts[0, 0] < pts[1, 0] < 1.0 and pts[0, 1] < pts[2, 1] < pts[3, 1] < 1.0):
                continue
            landmarks_list.append(pts)
            if cls_name == "female":
                female_detected += 1
            else:
                male_detected += 1

    if len(landmarks_list) < 500:
        raise RuntimeError(
            f"Insufficient CelebA landmark detections ({len(landmarks_list)} < 500)."
        )

    stacked = np.stack(landmarks_list, axis=0)  # (N, 5, 2)
    raw_median = np.median(stacked, axis=0)  # (5, 2)

    # Enforce exact horizontal symmetry around x = 0.5.
    eye_y = float((raw_median[0, 1] + raw_median[1, 1]) / 2.0)
    eye_dx = float((raw_median[1, 0] - raw_median[0, 0]) / 2.0)
    nose_y = float(raw_median[2, 1])
    mouth_y = float((raw_median[3, 1] + raw_median[4, 1]) / 2.0)
    mouth_dx = float((raw_median[4, 0] - raw_median[3, 0]) / 2.0)

    sym_norm = [
        [round(0.5 - eye_dx, 6), round(eye_y, 6)],
        [round(0.5 + eye_dx, 6), round(eye_y, 6)],
        [0.5, round(nose_y, 6)],
        [round(0.5 - mouth_dx, 6), round(mouth_y, 6)],
        [round(0.5 + mouth_dx, 6), round(mouth_y, 6)],
    ]
    sym_160 = [
        [round(x * TARGET_SIZE, 4), round(y * TARGET_SIZE, 4)] for x, y in sym_norm
    ]
    raw_median_rounded = [
        [round(float(x), 6), round(float(y), 6)] for x, y in raw_median
    ]

    stats = {
        "seed": seed,
        "sample_per_class": sample_per_class,
        "total_sampled": len(fem_sample) + len(male_sample),
        "total_detected": len(landmarks_list),
        "female_detected": female_detected,
        "male_detected": male_detected,
        "symmetry_enforced": True,
        "raw_median_landmarks_norm": raw_median_rounded,
    }
    return sym_norm, sym_160, stats


def align_face_5pt(
    img_bgr: np.ndarray,
    det_row: np.ndarray,
    dst_5pts_px: np.ndarray,
    target_size: int = TARGET_SIZE,
    fallback_padding: float = FALLBACK_CROP_PADDING,
) -> tuple[np.ndarray, bool]:
    """Warp a detected face to canonical 5-point template; fallback to padded square crop."""
    src_5pts = det_row[4:14].reshape(5, 2).astype(np.float32)
    M, _ = cv2.estimateAffinePartial2D(
        src_5pts,
        dst_5pts_px.astype(np.float32),
        method=cv2.LMEDS,
    )
    if M is not None and np.all(np.isfinite(M)):
        scale = math.hypot(float(M[0, 0]), float(M[0, 1]))
        if 1e-4 < scale < 1e4:
            aligned = cv2.warpAffine(
                img_bgr,
                M,
                (target_size, target_size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            return aligned, True

    # Fallback: square-padded bounding-box crop resized with INTER_AREA.
    h, w = img_bgr.shape[:2]
    x, y, bw, bh = [float(v) for v in det_row[:4]]
    side = max(bw, bh) * (1.0 + 2.0 * fallback_padding)
    cx = x + bw / 2.0
    cy = y + bh / 2.0
    x1 = max(0, int(round(cx - side / 2.0)))
    y1 = max(0, int(round(cy - side / 2.0)))
    x2 = min(w, int(round(cx + side / 2.0)))
    y2 = min(h, int(round(cy + side / 2.0)))
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        crop = img_bgr
    return cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA), False


def _resize_max_dim(img_bgr: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img_bgr
    scale = float(max_dim) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _rotate_image(img_bgr: np.ndarray, angle_tag: str) -> np.ndarray:
    if angle_tag == "0":
        return img_bgr
    if angle_tag == "90cw":
        return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    if angle_tag == "90ccw":
        return cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if angle_tag == "180":
        return cv2.rotate(img_bgr, cv2.ROTATE_180)
    raise ValueError(f"Unsupported angle tag: {angle_tag}")


def _is_valid_face_geometry(det_row: np.ndarray) -> bool:
    x, y, w, h = [float(v) for v in det_row[:4]]
    if w < 16.0 or h < 16.0:
        return False
    pts = det_row[4:14].reshape(5, 2)
    re, le, _nt, rcm, lcm = pts
    eye_mid_y = 0.5 * (re[1] + le[1])
    mouth_mid_y = 0.5 * (rcm[1] + lcm[1])
    if mouth_mid_y <= eye_mid_y:
        return False
    d_eye = float(np.linalg.norm(le - re))
    d_eye_mouth = float(mouth_mid_y - eye_mid_y)
    max_wh = max(w, h)
    if not (0.14 <= d_eye / max_wh <= 0.80):
        return False
    if not (0.14 <= d_eye_mouth / max_wh <= 0.80):
        return False
    return True


def process_raw_female_images(
    raw_files: list[Path],
    dst_5pts_px: np.ndarray,
) -> tuple[list[Path], list[dict[str, Any]], dict[str, int]]:
    """Detect and 5-point-align valid single-face raw images into datasets/processed_aligned/female/."""
    PROCESSED_FEMALE_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any stale outputs from previous runs in processed_aligned/female only.
    for existing in sorted(PROCESSED_FEMALE_DIR.glob("*_aligned.jpg")):
        existing.unlink()

    detector = create_yunet(640, 640, score_threshold=RAW_DET_SCORE_THRESHOLD)
    aligned_paths: list[Path] = []
    quarantine_entries: list[dict[str, Any]] = []
    stats = {
        "total_raw": len(raw_files),
        "aligned_ok": 0,
        "quarantined_unreadable": 0,
        "quarantined_zero_faces": 0,
        "quarantined_multi_faces": 0,
        "fallback_crops": 0,
        "rotated_recoveries": 0,
    }

    for path in sorted(raw_files):
        rel = path.relative_to(REPO_ROOT).as_posix()
        # Decode cleanly; OpenCV imread applies EXIF orientation by default.
        img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img_bgr is None or img_bgr.size == 0 or img_bgr.ndim != 3:
            stats["quarantined_unreadable"] += 1
            quarantine_entries.append(
                {
                    "path": rel,
                    "split": "train",
                    "class_name": "female",
                    "reason": "unreadable_raw_image",
                    "detail": "cv2.imread returned None or empty array",
                }
            )
            continue

        work_base = _resize_max_dim(img_bgr, RAW_DET_MAX_DIM)
        chosen_img: np.ndarray | None = None
        chosen_faces: list[np.ndarray] = []
        chosen_angle = "0"

        for angle_tag in ("0", "90cw", "90ccw", "180"):
            cand_img = _rotate_image(work_base, angle_tag)
            ch, cw = cand_img.shape[:2]
            detector.setInputSize((cw, ch))
            _, faces = detector.detect(cand_img)
            valid_faces: list[np.ndarray] = []
            if faces is not None and len(faces) > 0:
                for row in faces:
                    if _is_valid_face_geometry(row):
                        valid_faces.append(row)
            if len(valid_faces) > 0:
                chosen_img = cand_img
                chosen_faces = valid_faces
                chosen_angle = angle_tag
                break

        if len(chosen_faces) == 0:
            stats["quarantined_zero_faces"] += 1
            quarantine_entries.append(
                {
                    "path": rel,
                    "split": "train",
                    "class_name": "female",
                    "reason": "zero_faces_detected",
                    "detail": "YuNet found 0 valid faces across 0/90cw/90ccw/180 passes",
                }
            )
            continue

        if len(chosen_faces) != 1:
            stats["quarantined_multi_faces"] += 1
            quarantine_entries.append(
                {
                    "path": rel,
                    "split": "train",
                    "class_name": "female",
                    "reason": "multi_face_frame",
                    "detail": f"YuNet found {len(chosen_faces)} valid faces at angle={chosen_angle}",
                }
            )
            continue

        assert chosen_img is not None
        aligned_bgr, used_5pt = align_face_5pt(
            chosen_img, chosen_faces[0], dst_5pts_px, target_size=TARGET_SIZE
        )
        if not used_5pt:
            stats["fallback_crops"] += 1
        if chosen_angle != "0":
            stats["rotated_recoveries"] += 1

        out_path = PROCESSED_FEMALE_DIR / f"{path.stem}_aligned.jpg"
        aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        Image.fromarray(aligned_rgb).save(
            out_path,
            format="JPEG",
            quality=95,
            progressive=False,
            optimize=False,
        )
        aligned_paths.append(out_path)
        stats["aligned_ok"] += 1

    return sorted(aligned_paths), quarantine_entries, stats


def _verify_single_image(args: tuple[str, str, str, str]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Verify readability & non-corruption of one image file (pure worker)."""
    abs_path_str, rel_path, split_name, class_name = args
    path = Path(abs_path_str)
    label = 0 if class_name == "female" else 1
    source = "aligned_raw" if rel_path.startswith("datasets/processed_aligned/") else "celeba"

    try:
        size = path.stat().st_size
        if size <= 0:
            return None, {
                "path": rel_path,
                "split": split_name,
                "class_name": class_name,
                "reason": "zero_byte_file",
                "detail": "File size is 0 bytes",
            }
        raw = path.read_bytes()
        # Verify complete JPEG/image decode with PIL (catches truncated/SOS/corrupt streams).
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            w, h = im.size
            if w < 16 or h < 16:
                return None, {
                    "path": rel_path,
                    "split": split_name,
                    "class_name": class_name,
                    "reason": "invalid_dimensions",
                    "detail": f"Image too small: {w}x{h}",
                }
            # Ensure RGB conversion succeeds cleanly.
            if im.mode not in ("RGB", "L", "RGBA"):
                im.convert("RGB")
    except Exception as exc:
        return None, {
            "path": rel_path,
            "split": split_name,
            "class_name": class_name,
            "reason": "corrupt_or_unreadable_image",
            "detail": f"{type(exc).__name__}: {exc}",
        }

    return {
        "path": rel_path,
        "label": label,
        "class_name": class_name,
        "source": source,
    }, None


def verify_split_files(
    tasks: list[tuple[str, str, str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify images with <= MAX_WORKERS threads and return deterministically sorted clean + quarantine lists."""
    clean: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for ok_item, bad_item in pool.map(_verify_single_image, tasks, chunksize=64):
            if ok_item is not None:
                clean.append(ok_item)
            if bad_item is not None:
                quarantine.append(bad_item)

    clean.sort(key=lambda x: (x["label"], x["path"]))
    quarantine.sort(key=lambda x: x["path"])
    return clean, quarantine


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    t0 = time.monotonic()

    if not YUNET_PATH.is_file():
        print(f"ERROR: Missing YuNet model at {YUNET_PATH}", file=sys.stderr)
        return 1

    train_female_dir = DATASETS_DIR / "Training" / "female"
    train_male_dir = DATASETS_DIR / "Training" / "male"
    val_female_dir = DATASETS_DIR / "Validation" / "female"
    val_male_dir = DATASETS_DIR / "Validation" / "male"

    train_female_all = sorted(p for p in train_female_dir.iterdir() if p.is_file())
    train_female_celeba = [p for p in train_female_all if p.name.endswith(".jpg.jpg")]
    train_female_raw = [p for p in train_female_all if not p.name.endswith(".jpg.jpg")]
    train_male_celeba = sorted(p for p in train_male_dir.iterdir() if p.is_file())
    val_female_files = sorted(p for p in val_female_dir.iterdir() if p.is_file())
    val_male_files = sorted(p for p in val_male_dir.iterdir() if p.is_file())

    # 1. Measure empirical canonical 5-point YuNet landmarks on CelebA crops.
    canonical_norm, canonical_160, landmark_stats = measure_canonical_landmarks(
        train_female_celeba, train_male_celeba, seed=SEED, sample_per_class=SAMPLE_PER_CLASS
    )

    data_contract = {
        "contract_version": "2.1.0",
        "seed": SEED,
        "input_shape": [1, TARGET_SIZE, TARGET_SIZE, 3],
        "dtype": "float32",
        "color_space": "RGB",
        "input_scale": 1.0 / 255.0,
        "value_range": [0.0, 1.0],
        "output_shape": [1, 2],
        "output_dtype": "float32",
        "output_activation": "softmax",
        "label_map": {
            "0": "female",
            "1": "male",
        },
        "landmark_order": LANDMARK_ORDER,
        "canonical_landmarks_norm": canonical_norm,
        "canonical_landmarks_160": canonical_160,
        "alignment": {
            "detector_model": "saved_model/face_detection_yunet_2023mar.onnx",
            "yunet_landmark_slice": "det[4:14]",
            "transform": "cv2.estimateAffinePartial2D",
            "robust_estimator": "cv2.LMEDS",
            "warp_function": "cv2.warpAffine",
            "interpolation": "cv2.INTER_LINEAR",
            "border_mode": "cv2.BORDER_REPLICATE",
            "fallback_crop_padding": FALLBACK_CROP_PADDING,
            "fallback_interpolation": "cv2.INTER_AREA",
            "empirical_measurement": landmark_stats,
        },
    }
    contract_json = json.dumps(data_contract, indent=2) + "\n"
    DATA_CONTRACT_PATH.write_text(contract_json, encoding="utf-8")
    data_contract_sha256 = compute_sha256_bytes(contract_json.encode("utf-8"))

    # 2. Process and align the 110 raw non-CelebA Training/female images.
    dst_5pts_px = np.array(canonical_160, dtype=np.float32)
    aligned_raw_paths, raw_quarantine, raw_stats = process_raw_female_images(
        train_female_raw, dst_5pts_px
    )

    # 3. Verify readability / non-corruption across Training and Validation.
    train_tasks: list[tuple[str, str, str, str]] = []
    for p in train_female_celeba:
        train_tasks.append((str(p), p.relative_to(REPO_ROOT).as_posix(), "train", "female"))
    for p in aligned_raw_paths:
        train_tasks.append((str(p), p.relative_to(REPO_ROOT).as_posix(), "train", "female"))
    for p in train_male_celeba:
        train_tasks.append((str(p), p.relative_to(REPO_ROOT).as_posix(), "train", "male"))

    val_tasks: list[tuple[str, str, str, str]] = []
    for p in val_female_files:
        val_tasks.append((str(p), p.relative_to(REPO_ROOT).as_posix(), "validation", "female"))
    for p in val_male_files:
        val_tasks.append((str(p), p.relative_to(REPO_ROOT).as_posix(), "validation", "male"))

    clean_train, train_corrupt = verify_split_files(train_tasks)
    clean_val, val_corrupt = verify_split_files(val_tasks)

    all_quarantine = sorted(
        raw_quarantine + train_corrupt + val_corrupt,
        key=lambda x: (x["split"], x["path"]),
    )

    splits_payload = {
        "train": clean_train,
        "validation": clean_val,
    }
    canonical_splits_bytes = json.dumps(
        splits_payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    manifest_sha256 = compute_sha256_bytes(canonical_splits_bytes)

    train_female_count = sum(1 for x in clean_train if x["label"] == 0)
    train_male_count = sum(1 for x in clean_train if x["label"] == 1)
    train_aligned_raw_count = sum(1 for x in clean_train if x["source"] == "aligned_raw")
    val_female_count = sum(1 for x in clean_val if x["label"] == 0)
    val_male_count = sum(1 for x in clean_val if x["label"] == 1)

    split_manifest = {
        "manifest_version": "2.1.0",
        "seed": SEED,
        "data_contract_sha256": data_contract_sha256,
        "manifest_sha256": manifest_sha256,
        "summary": {
            "train": {
                "total": len(clean_train),
                "female": train_female_count,
                "male": train_male_count,
                "celeba_female": train_female_count - train_aligned_raw_count,
                "aligned_raw_female": train_aligned_raw_count,
                "celeba_male": train_male_count,
            },
            "validation": {
                "total": len(clean_val),
                "female": val_female_count,
                "male": val_male_count,
            },
            "raw_non_celeba_processing": raw_stats,
            "quarantine": {
                "total": len(all_quarantine),
                "raw_non_celeba": len(raw_quarantine),
                "training_corrupt": len(train_corrupt),
                "validation_corrupt": len(val_corrupt),
            },
        },
        "quarantine": all_quarantine,
        "splits": splits_payload,
    }
    manifest_json = json.dumps(split_manifest, indent=2) + "\n"
    SPLIT_MANIFEST_PATH.write_text(manifest_json, encoding="utf-8")
    manifest_file_sha256 = compute_sha256_bytes(manifest_json.encode("utf-8"))

    elapsed = time.monotonic() - t0
    peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    print("=== T1 Data Contract & Alignment Manifest Complete ===")
    print(f"Elapsed: {elapsed:.2f}s | Peak RSS RAM: {peak_ram_mb:.1f} MB")
    print(f"Canonical landmarks (norm): {canonical_norm}")
    print(f"Canonical landmarks (160px): {canonical_160}")
    print(
        f"Landmark sample: detected {landmark_stats['total_detected']}/{landmark_stats['total_sampled']} "
        f"(female={landmark_stats['female_detected']}, male={landmark_stats['male_detected']})"
    )
    print(f"Raw non-CelebA stats: {raw_stats}")
    print(
        f"Train clean: {len(clean_train)} (female={train_female_count} "
        f"[celeba={train_female_count - train_aligned_raw_count}, aligned_raw={train_aligned_raw_count}], "
        f"male={train_male_count})"
    )
    print(f"Validation clean: {len(clean_val)} (female={val_female_count}, male={val_male_count})")
    print(
        f"Quarantine total: {len(all_quarantine)} "
        f"(raw={len(raw_quarantine)}, train_corrupt={len(train_corrupt)}, val_corrupt={len(val_corrupt)})"
    )
    print(f"data_contract.json SHA-256: {data_contract_sha256}")
    print(f"split_manifest splits SHA-256: {manifest_sha256}")
    print(f"split_manifest.json file SHA-256: {manifest_file_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
