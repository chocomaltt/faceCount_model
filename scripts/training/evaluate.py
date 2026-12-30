"""Validation slice evaluation, ECE metrics, and real campus audit via `app.inference`."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from scripts.training.constants import (
    BATCH_SIZE,
    CAMPUS_AUDIT_TARGETS,
    DATA_CONTRACT_PATH,
    HEADWRAP_CX_RANGE,
    HEADWRAP_CY_RANGE,
    HEADWRAP_MASK_PROB,
    HEADWRAP_PALETTE_NAMES,
    HEADWRAP_RX_RANGE,
    HEADWRAP_RY_RANGE,
    MAX_TFLITE_SIZE_BYTES,
    NUM_PARALLEL_CALLS,
    PREFETCH_BUFFER,
    REPO_ROOT,
    RSS_GUARDRAIL_MB,
    SINGLE_PORTRAIT_SANITY_TARGETS,
    YUNET_PATH,
)
from scripts.training.data import (
    cv2_load_direct_160_rgb,
    cv2_load_headwrap_masked_160_rgb,
    cv2_load_isotropic_replicate_160_rgb,
    cv2_load_tilted_160_rgb,
    select_paired_stratified_slice,
)
from scripts.training.runtime import enforce_rss_guardrail, sha256_file


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    correct = (y_pred == y_true).astype(np.float64)

    tp_f = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn_f = int(np.sum((y_true == 0) & (y_pred == 1)))
    fp_f = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp_m = int(np.sum((y_true == 1) & (y_pred == 1)))

    prec_f = tp_f / max(1, tp_f + fp_f)
    rec_f = tp_f / max(1, tp_f + fn_f)
    f1_f = 2.0 * prec_f * rec_f / max(1e-12, prec_f + rec_f)

    prec_m = tp_m / max(1, tp_m + fn_f)
    rec_m = tp_m / max(1, tp_m + fp_f)
    f1_m = 2.0 * prec_m * rec_m / max(1e-12, prec_m + rec_m)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))

    return {
        "num_samples": int(len(y_true)),
        "accuracy": round(float(np.mean(correct)), 6),
        "female_precision": round(float(prec_f), 6),
        "female_recall": round(float(rec_f), 6),
        "female_f1": round(float(f1_f), 6),
        "male_precision": round(float(prec_m), 6),
        "male_recall": round(float(rec_m), 6),
        "male_f1": round(float(f1_m), 6),
        "subgroup_recall_gap": round(float(abs(rec_f - rec_m)), 6),
        "ece_15bin": round(float(ece), 6),
        "confusion_matrix": {
            "female_pred_female": tp_f,
            "female_pred_male": fn_f,
            "male_pred_female": fp_f,
            "male_pred_male": tp_m,
        },
    }


def _litert_predict_batch(interp: Interpreter, in_idx: int, out_idx: int, batch_rgb: np.ndarray) -> np.ndarray:
    out = np.empty((len(batch_rgb), 2), dtype=np.float32)
    for i in range(len(batch_rgb)):
        interp.set_tensor(in_idx, batch_rgb[i : i + 1])
        interp.invoke()
        out[i] = interp.get_tensor(out_idx)[0]
    return out


def evaluate_validation_slices(
    clean_model: Any,
    interp: Interpreter,
    val_entries: list[dict[str, Any]],
    slice_per_class: int,
    seed: int,
) -> dict[str, Any]:
    """Run full validation Keras-vs-LiteRT parity + tilted, headwrap, and isotropic slices."""
    in_idx = int(interp.get_input_details()[0]["index"])
    out_idx = int(interp.get_output_details()[0]["index"])

    n_val = len(val_entries)
    y_val = np.empty(n_val, dtype=np.int32)
    keras_probs = np.empty((n_val, 2), dtype=np.float32)
    litert_probs = np.empty((n_val, 2), dtype=np.float32)

    for start in range(0, n_val, BATCH_SIZE):
        chunk = val_entries[start : start + BATCH_SIZE]
        bx = np.stack([cv2_load_direct_160_rgb(REPO_ROOT / e["path"]) for e in chunk], axis=0)
        y_val[start : start + len(chunk)] = [int(e["label"]) for e in chunk]
        keras_probs[start : start + len(chunk)] = clean_model(bx, training=False).numpy()
        litert_probs[start : start + len(chunk)] = _litert_predict_batch(interp, in_idx, out_idx, bx)
        if (start // BATCH_SIZE) % 40 == 0:
            enforce_rss_guardrail("full_val_eval")

    litert_val = compute_binary_classification_metrics(y_val, litert_probs)
    keras_val = compute_binary_classification_metrics(y_val, keras_probs)
    flips = int(np.sum(np.argmax(keras_probs, axis=1) != np.argmax(litert_probs, axis=1)))
    flip_rate = float(flips) / float(max(1, n_val))
    prob_diff = np.abs(keras_probs - litert_probs)

    slice_entries, slice_seeds = select_paired_stratified_slice(
        val_entries, per_class=slice_per_class, seed=seed + 101
    )
    n_slice = len(slice_entries)
    y_slice = np.array([int(e["label"]) for e in slice_entries], dtype=np.int32)
    angles = [30.0 if (i // 2) % 2 == 0 else -30.0 for i in range(n_slice)]

    tilted_probs = np.empty((n_slice, 2), dtype=np.float32)
    hw_probs = np.empty((n_slice, 2), dtype=np.float32)
    iso_probs = np.empty((n_slice, 2), dtype=np.float32)

    for start in range(0, n_slice, BATCH_SIZE):
        sub_e = slice_entries[start : start + BATCH_SIZE]
        sub_a = angles[start : start + BATCH_SIZE]
        sub_s = slice_seeds[start : start + BATCH_SIZE]

        bx_tilt = np.stack([cv2_load_tilted_160_rgb(REPO_ROOT / e["path"], a) for e, a in zip(sub_e, sub_a)], axis=0)
        bx_hw = np.stack([cv2_load_headwrap_masked_160_rgb(REPO_ROOT / e["path"], s) for e, s in zip(sub_e, sub_s)], axis=0)
        bx_iso = np.stack([cv2_load_isotropic_replicate_160_rgb(REPO_ROOT / e["path"]) for e in sub_e], axis=0)

        tilted_probs[start : start + len(sub_e)] = _litert_predict_batch(interp, in_idx, out_idx, bx_tilt)
        hw_probs[start : start + len(sub_e)] = _litert_predict_batch(interp, in_idx, out_idx, bx_hw)
        iso_probs[start : start + len(sub_e)] = _litert_predict_batch(interp, in_idx, out_idx, bx_iso)

    return {
        "litert_full_validation": litert_val,
        "keras_fp32_full_validation": keras_val,
        "tilted_pm30_deg_slice_border_replicate": {
            **compute_binary_classification_metrics(y_slice, tilted_probs),
            "angles_deg": [-30.0, 30.0],
            "border_mode": "cv2.BORDER_REPLICATE",
        },
        "headwrap_masked_slice": {
            **compute_binary_classification_metrics(y_slice, hw_probs),
            "mask_type": "outer_face_oval_cloth_mask_feathered_3px",
        },
        "isotropic_replicate_padded_slice": {
            **compute_binary_classification_metrics(y_slice, iso_probs),
            "border_mode": "cv2.BORDER_REPLICATE",
        },
        "quantization_parity": {
            "num_compared": n_val,
            "flip_count": flips,
            "flip_rate": round(flip_rate, 6),
            "flip_rate_pct": round(flip_rate * 100.0, 4),
            "max_abs_prob_diff": round(float(np.max(prob_diff)), 6),
            "mean_abs_prob_diff": round(float(np.mean(prob_diff)), 6),
            "ece_delta_litert_minus_keras": round(litert_val["ece_15bin"] - keras_val["ece_15bin"], 6),
        },
    }


def run_campus_audit_with_production_engine(
    tflite_path: Path,
    det_thresh: float = 0.65,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Run real campus photo sanity checks directly through production `app.inference.EdgeGenderCounter`.

    Eliminates duplicate YuNet/alignment logic and skips gracefully on clean clones where
    gitignored `datasets/Input/*.jpg` files are absent.
    """
    input_dir = REPO_ROOT / "datasets" / "Input"
    missing = [name for name in CAMPUS_AUDIT_TARGETS if not (input_dir / name).exists()]
    if missing:
        print(f"  [Campus Audit] Skipping local photo gates (gitignored photos absent: {missing})")
        return {}, {}, False

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from app.inference import EdgeGenderCounter

    engine = EdgeGenderCounter(
        model_path=tflite_path,
        detector_path=YUNET_PATH,
        num_threads=2,
        score_threshold=det_thresh,
        data_contract_path=DATA_CONTRACT_PATH,
    )

    campus_results: dict[str, Any] = {}
    sanity_results: dict[str, Any] = {}

    for name in CAMPUS_AUDIT_TARGETS:
        img_path = input_dir / name
        res = engine.predict_bytes(img_path.read_bytes(), filename=name, score_threshold=det_thresh)
        if res.total_faces == 0:
            raise RuntimeError(f"EdgeGenderCounter detected 0 faces at @{det_thresh} on {name}")

        campus_results[name] = {
            "score_threshold": det_thresh,
            "total_faces": res.total_faces,
            "male": res.male,
            "female": res.female,
            "processing_ms": res.processing_ms,
            "faces": res.faces,
        }
        if name in SINGLE_PORTRAIT_SANITY_TARGETS:
            top = res.faces[0]
            sanity_results[name] = {
                "num_faces_detected": res.total_faces,
                "det_score": top.get("detection_score"),
                "predicted_label": top["label"],
                "confidence": top["confidence"],
            }

    return campus_results, sanity_results, True


def evaluate_acceptance_gates(
    export_info: dict[str, Any],
    eval_metrics: dict[str, Any],
    campus_checks: dict[str, Any],
    campus_available: bool,
    peak_rss_mb: float,
) -> dict[str, bool]:
    lv = eval_metrics["litert_full_validation"]
    tm = eval_metrics["tilted_pm30_deg_slice_border_replicate"]
    hm = eval_metrics["headwrap_masked_slice"]
    im = eval_metrics["isotropic_replicate_padded_slice"]
    qp = eval_metrics["quantization_parity"]

    gates: dict[str, bool] = {
        "size_lte_5mb": export_info["tflite_size_bytes"] <= MAX_TFLITE_SIZE_BYTES,
        "pure_builtin_xnnpack_ops": not export_info["has_flex_ops"],
        "val_accuracy_gte_97_2": lv["accuracy"] >= 0.972,
        "female_f1_gte_0_970": lv["female_f1"] >= 0.970,
        "male_f1_gte_0_970": lv["male_f1"] >= 0.970,
        "subgroup_recall_gap_lte_1_5": lv["subgroup_recall_gap"] <= 0.015,
        "tilted_pm30_accuracy_gte_95_5": tm["accuracy"] >= 0.955,
        "headwrap_masked_accuracy_gte_93_0": hm["accuracy"] >= 0.930,
        "headwrap_masked_balanced_recall": hm["subgroup_recall_gap"] <= 0.050,
        "isotropic_replicate_accuracy_gte_95_5": im["accuracy"] >= 0.955,
        "flip_rate_lt_1_0_pct": qp["flip_rate"] < 0.010,
        "rss_lte_6_0_gb": peak_rss_mb <= RSS_GUARDRAIL_MB,
    }
    if campus_available:
        gates.update(
            {
                "rosa3_predicted_female": campus_checks["rosa3.jpg"]["female"] == 1 and campus_checks["rosa3.jpg"]["male"] == 0,
                "rosa2_predicted_female": campus_checks["rosa2.jpg"]["female"] == 1 and campus_checks["rosa2.jpg"]["male"] == 0,
                "rosa_hijabi_gte_2f": campus_checks["rosa.jpg"]["female"] >= 2,
                "group2_hijabi_and_male_balanced": campus_checks["group2.jpg"]["female"] >= 2 and campus_checks["group2.jpg"]["male"] >= 2,
                "ti3e_hijabi_gte_5f_and_gte_20m": campus_checks["Ti-3E.jpg"]["female"] >= 5 and campus_checks["Ti-3E.jpg"]["male"] >= 20,
                "dsc00010_gte_9m": campus_checks["DSC00010.JPG"]["male"] >= 9,
                "dsc00022_90ccw_gte_9m": campus_checks["DSC00022.JPG"]["male"] >= 9,
                "group1_5m_6f": campus_checks["group1.jpg"]["male"] == 5 and campus_checks["group1.jpg"]["female"] == 6,
                "pas_foto_predicted_male": campus_checks["Pas Foto.jpg"]["male"] == 1 and campus_checks["Pas Foto.jpg"]["female"] == 0,
            }
        )
    return gates


def build_metadata_payload(
    *,
    seed: int,
    smoke_test: bool,
    tflite_path: Path,
    best_keras_path: Path,
    legacy_pre_sha: str | None,
    contract_sha: str,
    manifest_file_sha: str,
    manifest_canonical_sha: str | None,
    contract: dict[str, Any],
    class_weights: dict[int, float],
    train_summary: dict[str, Any],
    export_info: dict[str, Any],
    eval_metrics: dict[str, Any],
    campus_checks: dict[str, Any],
    sanity_checks: dict[str, Any],
    gpus: list[Any],
    curr_rss_mb: float,
    peak_rss_mb: float,
    total_wall_sec: float,
    gates: dict[str, bool],
) -> dict[str, Any]:
    size_bytes = export_info["tflite_size_bytes"]
    rel = lambda p: str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)
    return {
        "metadata_version": "2.2.0",
        "task_id": "T2_MOBILENETV2_TRAINING_AND_LITERT_EXPORT",
        "iteration": 2,
        "seed": seed,
        "smoke_test": smoke_test,
        "artifacts": {
            "tflite_path": rel(tflite_path),
            "tflite_sha256": sha256_file(tflite_path),
            "tflite_size_bytes": size_bytes,
            "tflite_size_kb": round(size_bytes / 1024.0, 2),
            "tflite_size_mb": round(size_bytes / (1024.0 ** 2), 4),
            "best_keras_path": rel(best_keras_path),
            "best_keras_sha256": sha256_file(best_keras_path),
            "best_keras_size_kb": round(best_keras_path.stat().st_size / 1024.0, 2),
            "rollback_model_path": "saved_model/model_gender_dynamic.tflite",
            "rollback_model_sha256_untouched": legacy_pre_sha,
            "data_contract_sha256": contract_sha,
            "split_manifest_file_sha256": manifest_file_sha,
            "split_manifest_canonical_sha256": manifest_canonical_sha,
        },
        "tensor_contract": {
            "input_name": export_info["in_name"],
            "input_shape": export_info["in_shape"],
            "input_dtype": export_info["in_dtype"],
            "color_space": "RGB",
            "external_input_scale": contract["input_scale"],
            "external_value_range": contract["value_range"],
            "internal_first_layer": "keras.layers.Rescaling(scale=2.0, offset=-1.0) -> [-1.0, 1.0]",
            "output_name": export_info["out_name"],
            "output_shape": export_info["out_shape"],
            "output_dtype": export_info["out_dtype"],
            "output_activation": "softmax",
            "label_map": contract["label_map"],
            "landmark_order": contract["landmark_order"],
            "canonical_landmarks_norm": contract["canonical_landmarks_norm"],
            "canonical_landmarks_160": contract["canonical_landmarks_160"],
        },
        "architecture_and_schedule": {
            "backbone": "MobileNetV2(input_shape=(160, 160, 3), alpha=0.75, weights='imagenet', include_top=False)",
            "head": "GlobalAveragePooling2D -> Dropout(0.30) -> Dense(2, softmax, float32)",
            "loss": "CategoricalCrossentropy(label_smoothing=0.05)",
            "augmentations": {
                "aspect_padding_border_mode": "BORDER_REPLICATE (zero reflection stripes)",
                "aspect_zoom_jitter": {"zoom_x": [0.78, 1.08], "zoom_y": [0.90, 1.12]},
                "symmetric_headwrap_frame_mask_prob": HEADWRAP_MASK_PROB,
                "headwrap_oval_160": {
                    "cx": list(HEADWRAP_CX_RANGE),
                    "cy": list(HEADWRAP_CY_RANGE),
                    "rx": list(HEADWRAP_RX_RANGE),
                    "ry": list(HEADWRAP_RY_RANGE),
                    "feather_px": 3.0,
                    "palettes": list(HEADWRAP_PALETTE_NAMES),
                },
            },
            "class_weights": {str(k): round(v, 6) for k, v in class_weights.items()},
            "warm_start": train_summary["warm_start"],
            "stage1": train_summary["stage1"],
            "stage2": train_summary["stage2"],
            "validation_bias_calibration": export_info["calibration"],
            "float32_clone_max_diff": export_info["clone_max_diff"],
        },
        "litert_runtime": {
            "quantization": "tf.lite.Optimize.DEFAULT (dynamic-range)",
            "supported_ops_policy": "TFLITE_BUILTINS_ONLY",
            "operators": export_info["op_names"],
            "has_tf_select_or_flex_ops": export_info["has_flex_ops"],
            "xnnpack_compatible": True,
        },
        "metrics": {
            **eval_metrics,
            "campus_photos_5pt_yunet_at_065": campus_checks,
            "input_sanity_checks_5pt_yunet": sanity_checks,
        },
        "resource_usage": {
            "python_executable": sys.executable,
            "gpus_detected": [g.name for g in gpus],
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "tf_num_intraop_threads": os.environ.get("TF_NUM_INTRAOP_THREADS"),
            "tf_num_interop_threads": os.environ.get("TF_NUM_INTEROP_THREADS"),
            "batch_size": BATCH_SIZE,
            "num_parallel_calls": NUM_PARALLEL_CALLS,
            "prefetch_buffer": PREFETCH_BUFFER,
            "dataset_ram_cached": False,
            "current_rss_mb": round(curr_rss_mb, 2),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "rss_guardrail_mb": RSS_GUARDRAIL_MB,
            "training_wall_time_sec": round(train_summary["training_wall_sec"], 2),
            "total_pipeline_wall_time_sec": round(total_wall_sec, 2),
        },
        "acceptance_gates": gates,
        "all_gates_passed": all(gates.values()),
    }
