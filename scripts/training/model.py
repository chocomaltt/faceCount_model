"""MobileNetV2 builder, two-stage/warm-start training, logit calibration, and LiteRT export."""

from __future__ import annotations

import gc
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter

from scripts.training.constants import (
    BATCH_SIZE,
    IMG_SIZE,
    MAX_CALIBRATION_ABS_DELTA,
    MAX_TFLITE_SIZE_BYTES,
    REPO_ROOT,
    SEED,
)
from scripts.training.data import (
    cv2_apply_headwrap_mask_160_rgb,
    cv2_load_direct_160_rgb,
    select_paired_stratified_slice,
)
from scripts.training.runtime import enforce_rss_guardrail, sha256_file


def build_gender_model(weights: str | None = "imagenet") -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build MobileNetV2 (alpha=0.75) classifier accepting float32 RGB [0.0, 1.0]."""
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), dtype="float32", name="input_rgb")
    x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0, name="rescale_minus1_to_1")(inputs)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        alpha=0.75,
        weights=weights,
        include_top=False,
    )
    x = base_model(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(0.30, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax", dtype="float32", name="gender_probs")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="facecount_mobilenetv2_075")
    return model, base_model


def reset_gender_dense_bias_to_neutral(model: tf.keras.Model) -> list[float]:
    """Reset Dense('gender_probs') bias to [0.0, 0.0] and return previous bias values."""
    dense_layer = model.get_layer("gender_probs")
    w_dense, b_dense = dense_layer.get_weights()
    prev_bias = [round(float(b_dense[0]), 6), round(float(b_dense[1]), 6)]
    dense_layer.set_weights([w_dense, np.zeros_like(b_dense, dtype=np.float32)])
    return prev_bias


def configure_stage2_unfreeze(
    base_model: tf.keras.Model,
    unfreeze_from: str = "block_5_expand",
) -> dict[str, Any]:
    """Unfreeze MobileNetV2 from `unfreeze_from` onward while keeping ALL BatchNorm layers frozen."""
    base_model.trainable = True
    layer_names = [layer.name for layer in base_model.layers]
    if unfreeze_from not in layer_names:
        raise ValueError(f"Layer {unfreeze_from!r} not found in MobileNetV2 layers.")
    unfreeze_idx = layer_names.index(unfreeze_from)

    unfrozen_layers = 0
    frozen_bn_layers = 0
    for idx, layer in enumerate(base_model.layers):
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
            frozen_bn_layers += 1
        elif idx < unfreeze_idx:
            layer.trainable = False
        else:
            layer.trainable = True
            unfrozen_layers += 1

    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization) and (
            layer.trainable or len(layer.trainable_weights) != 0
        ):
            raise AssertionError(f"BatchNormalization layer {layer.name} remained trainable!")

    return {
        "unfreeze_from": unfreeze_from,
        "unfreeze_index": unfreeze_idx,
        "total_base_layers": len(base_model.layers),
        "unfrozen_non_bn_layers": unfrozen_layers,
        "frozen_bn_layers": frozen_bn_layers,
    }


def train_two_stage_or_warm_start(
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    num_train_samples: int,
    stage1_epochs: int,
    stage2_epochs: int,
    unfreeze_from: str,
    warm_start_path: Path | None,
    warm_start_lr: float,
    best_keras_path: Path,
    rss_cb: tf.keras.callbacks.Callback,
) -> tuple[Path, dict[str, Any]]:
    """Execute optional Stage-1 head warmup + Stage-2 CosineDecay fine-tuning to a temp checkpoint."""
    t_train_start = time.perf_counter()
    warm_start_info: dict[str, Any] | None = None

    if warm_start_path is not None:
        ws_sha = sha256_file(warm_start_path)
        ws_loaded = tf.keras.models.load_model(str(warm_start_path), compile=False)
        ws_weights = ws_loaded.get_weights()
        del ws_loaded
        gc.collect()

        model, base_model = build_gender_model(weights=None)
        model.set_weights(ws_weights)
        del ws_weights
        undone_bias = reset_gender_dense_bias_to_neutral(model)
        print(f"\n--- Warm-Start Loaded: {warm_start_path} (reset bias {undone_bias} -> [0.0, 0.0]) ---")
        warm_start_info = {
            "checkpoint_path": str(warm_start_path.relative_to(REPO_ROOT))
            if warm_start_path.is_relative_to(REPO_ROOT)
            else str(warm_start_path),
            "checkpoint_sha256_before_finetune": ws_sha,
            "undone_dense_bias_before_finetune": undone_bias,
            "reset_dense_bias": [0.0, 0.0],
        }
        stage1_summary = {"skipped_via_warm_start": True, "epochs_ran": 0, "lr": None, "history": {}}
        init_lr, lr_alpha = float(warm_start_lr), 0.10
    else:
        model, base_model = build_gender_model(weights="imagenet")
        base_model.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
        )
        print(f"\n--- Stage 1: Head warmup ({stage1_epochs} epochs, lr=1e-3, frozen backbone) ---")
        hist_s1 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=stage1_epochs,
            callbacks=[rss_cb],
            verbose=2,
        )
        stage1_summary = {
            "skipped_via_warm_start": False,
            "epochs_ran": len(hist_s1.history["loss"]),
            "lr": 1e-3,
            "history": {k: [round(float(x), 6) for x in v] for k, v in hist_s1.history.items()},
        }
        init_lr, lr_alpha = 1.5e-4, 0.03

    unfreeze_info = configure_stage2_unfreeze(base_model, unfreeze_from=unfreeze_from)
    steps_per_epoch = math.ceil(num_train_samples / float(BATCH_SIZE))
    cosine_lr = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=init_lr,
        decay_steps=max(1, steps_per_epoch * stage2_epochs),
        alpha=lr_alpha,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cosine_lr),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
    )

    best_keras_path.parent.mkdir(parents=True, exist_ok=True)
    stage2_tmp_ckpt = best_keras_path.parent / f".{best_keras_path.stem}_stage2_tmp.keras"
    if stage2_tmp_ckpt.exists():
        stage2_tmp_ckpt.unlink()

    ckpt_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(stage2_tmp_ckpt),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1,
    )
    early_cb = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    )
    print(
        f"\n--- Stage 2: Fine-tuning from {unfreeze_from} ({stage2_epochs} max epochs, "
        f"CosineDecay lr={init_lr:.1e}->alpha={lr_alpha}, frozen BN={unfreeze_info['frozen_bn_layers']}) ---"
    )
    hist_s2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage2_epochs,
        callbacks=[ckpt_cb, early_cb, rss_cb],
        verbose=2,
    )
    if not stage2_tmp_ckpt.exists():
        model.save(str(stage2_tmp_ckpt))

    training_wall_sec = time.perf_counter() - t_train_start
    del model, base_model
    gc.collect()
    tf.keras.backend.clear_session()
    enforce_rss_guardrail("post_training")

    summary = {
        "warm_start": warm_start_info,
        "stage1": stage1_summary,
        "stage2": {
            **unfreeze_info,
            "max_epochs": stage2_epochs,
            "epochs_ran": len(hist_s2.history["loss"]),
            "schedule": f"CosineDecay(initial_learning_rate={init_lr:.1e}, alpha={lr_alpha})",
            "early_stopping": "EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)",
            "history": {k: [round(float(x), 6) for x in v] for k, v in hist_s2.history.items()},
        },
        "training_wall_sec": training_wall_sec,
    }
    return stage2_tmp_ckpt, summary


def _litert_predict_batch(interp: Interpreter, in_idx: int, out_idx: int, batch_rgb: np.ndarray) -> np.ndarray:
    out = np.empty((len(batch_rgb), 2), dtype=np.float32)
    for i in range(len(batch_rgb)):
        interp.set_tensor(in_idx, batch_rgb[i : i + 1])
        interp.invoke()
        out[i] = interp.get_tensor(out_idx)[0]
    return out


def calibrate_output_bias_on_validation(
    model: tf.keras.Model,
    val_entries: list[dict[str, Any]],
    per_class: int = 1500,
    max_abs_delta: float = MAX_CALIBRATION_ABS_DELTA,
    seed: int = SEED,
) -> dict[str, Any]:
    """Calibrate post-quantization LiteRT equal-recall logit shift on 50/50 clean + headwrap views."""
    pre_reset_bias = reset_gender_dense_bias_to_neutral(model)

    cal_clone, _ = build_gender_model(weights=None)
    cal_clone.set_weights(model.get_weights())
    cal_conv = tf.lite.TFLiteConverter.from_keras_model(cal_clone)
    cal_conv.optimizations = [tf.lite.Optimize.DEFAULT]
    cal_conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    cal_tflite_bytes = cal_conv.convert()
    del cal_clone, cal_conv
    gc.collect()

    chosen, mask_seeds = select_paired_stratified_slice(val_entries, per_class=per_class, seed=seed)
    n_views = len(chosen) * 2
    probs = np.empty((n_views, 2), dtype=np.float64)
    labels = np.empty(n_views, dtype=np.int32)
    is_headwrap = np.zeros(n_views, dtype=bool)

    with tempfile.NamedTemporaryFile(prefix="facecount_cal_", suffix=".tflite", delete=True) as tmp_f:
        tmp_f.write(cal_tflite_bytes)
        tmp_f.flush()
        del cal_tflite_bytes
        cal_interp = Interpreter(model_path=tmp_f.name, num_threads=4)
        cal_interp.allocate_tensors()
        c_in_idx = int(cal_interp.get_input_details()[0]["index"])
        c_out_idx = int(cal_interp.get_output_details()[0]["index"])

        cursor = 0
        half_batch = max(1, BATCH_SIZE // 2)
        for start in range(0, len(chosen), half_batch):
            sub_e = chosen[start : start + half_batch]
            sub_s = mask_seeds[start : start + half_batch]
            imgs, ys, hw_flags = [], [], []
            for entry, m_seed in zip(sub_e, sub_s):
                clean_rgb = cv2_load_direct_160_rgb(REPO_ROOT / entry["path"])
                masked_rgb = cv2_apply_headwrap_mask_160_rgb(clean_rgb, mask_seed=m_seed)
                lbl = int(entry["label"])
                imgs.extend((clean_rgb, masked_rgb))
                ys.extend((lbl, lbl))
                hw_flags.extend((False, True))
            probs[cursor : cursor + len(imgs)] = _litert_predict_batch(cal_interp, c_in_idx, c_out_idx, np.stack(imgs, axis=0))
            labels[cursor : cursor + len(imgs)] = np.array(ys, dtype=np.int32)
            is_headwrap[cursor : cursor + len(imgs)] = np.array(hw_flags, dtype=bool)
            cursor += len(imgs)
            if (start // half_batch) % 25 == 0:
                enforce_rss_guardrail("validation_bias_calibration")
        del cal_interp

    clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
    logit_diff = np.log(clipped[:, 0]) - np.log(clipped[:, 1])
    clean_f, clean_m = (~is_headwrap) & (labels == 0), (~is_headwrap) & (labels == 1)
    hw_f, hw_m = is_headwrap & (labels == 0), is_headwrap & (labels == 1)

    best_delta, best_obj = 0.0, -1e9
    best_rf = best_rm = best_hw_rf = best_hw_rm = 0.0
    for delta in np.linspace(-max_abs_delta, max_abs_delta, 701):
        pred = np.where(logit_diff + delta > 0.0, 0, 1)
        rf, rm = float(np.mean(pred[labels == 0] == 0)), float(np.mean(pred[labels == 1] == 1))
        rf_clean, rm_clean = float(np.mean(pred[clean_f] == 0)), float(np.mean(pred[clean_m] == 1))
        rf_hw, rm_hw = float(np.mean(pred[hw_f] == 0)), float(np.mean(pred[hw_m] == 1))
        obj = 0.5 * (rf + rm) - 0.90 * abs(rf_clean - rm_clean) - 0.45 * abs(rf_hw - rm_hw) - 0.35 * abs(rf - rm)
        if obj > best_obj:
            best_obj = obj
            best_delta = float(np.clip(delta, -max_abs_delta, max_abs_delta))
            best_rf, best_rm, best_hw_rf, best_hw_rm = rf, rm, rf_hw, rm_hw

    dense_layer = model.get_layer("gender_probs")
    w_dense, _ = dense_layer.get_weights()
    b_cal = np.array([0.5 * best_delta, -0.5 * best_delta], dtype=np.float32)
    dense_layer.set_weights([w_dense, b_cal])

    return {
        "method": "equal_recall_50_50_clean_and_headwrap_masked_validation_logit_shift",
        "max_abs_logit_delta_clamp": max_abs_delta,
        "num_validation_images": len(chosen),
        "num_calibrated_views": n_views,
        "optimal_logit_delta_female_minus_male": round(best_delta, 6),
        "calibrated_view_female_recall": round(best_rf, 6),
        "calibrated_view_male_recall": round(best_rm, 6),
        "calibrated_headwrap_female_recall": round(best_hw_rf, 6),
        "calibrated_headwrap_male_recall": round(best_hw_rm, 6),
        "pre_reset_trained_dense_bias": pre_reset_bias,
        "pre_calibration_dense_bias": [0.0, 0.0],
        "post_calibration_dense_bias": [round(float(b_cal[0]), 6), round(float(b_cal[1]), 6)],
    }


def calibrate_and_export_litert(
    stage2_tmp_ckpt: Path,
    best_keras_path: Path,
    tflite_path: Path,
    val_entries: list[dict[str, Any]],
    cal_per_class: int,
    seed: int,
) -> tuple[tf.keras.Model, dict[str, Any], dict[str, Any]]:
    """Calibrate checkpoint, clone into pure float32 graph, export LiteRT TFLite, and verify ops."""
    tf.keras.mixed_precision.set_global_policy("float32")
    best_loaded = tf.keras.models.load_model(str(stage2_tmp_ckpt), compile=False)

    calibration_info = calibrate_output_bias_on_validation(
        best_loaded,
        val_entries,
        per_class=cal_per_class,
        max_abs_delta=MAX_CALIBRATION_ABS_DELTA,
        seed=seed,
    )
    print(
        f"  [Validation Calibration] delta*={calibration_info['optimal_logit_delta_female_minus_male']:+.4f} "
        f"(views={calibration_info['num_calibrated_views']}, "
        f"headwrap recall F={calibration_info['calibrated_headwrap_female_recall']:.4f} / "
        f"M={calibration_info['calibrated_headwrap_male_recall']:.4f}, "
        f"bias -> {calibration_info['post_calibration_dense_bias']})"
    )
    best_loaded.save(str(stage2_tmp_ckpt))
    stage2_tmp_ckpt.replace(best_keras_path)

    probe = np.random.RandomState(seed).rand(4, IMG_SIZE, IMG_SIZE, 3).astype(np.float32)
    probe_out = best_loaded(probe, training=False).numpy()
    trained_weights = best_loaded.get_weights()
    del best_loaded
    gc.collect()
    tf.keras.backend.clear_session()

    clean_model, _ = build_gender_model(weights=None)
    clean_model.set_weights(trained_weights)
    del trained_weights
    gc.collect()

    clone_max_diff = float(np.max(np.abs(probe_out - clean_model(probe, training=False).numpy())))
    if clone_max_diff > 1e-5:
        raise AssertionError(f"Float32 weight clone discrepancy too high: {clone_max_diff}")

    converter = tf.lite.TFLiteConverter.from_keras_model(clean_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tflite_bytes = converter.convert()

    tmp_tflite = tflite_path.with_suffix(".tflite.tmp")
    tmp_tflite.write_bytes(tflite_bytes)
    tmp_tflite.replace(tflite_path)

    size_bytes = tflite_path.stat().st_size
    print(f"Exported {tflite_path}: {size_bytes / 1024.0:.2f} KB ({size_bytes / (1024.0 ** 2):.3f} MB)")

    interp = Interpreter(model_path=str(tflite_path), num_threads=4)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_shape = [int(x) for x in in_det["shape"]]
    out_shape = [int(x) for x in out_det["shape"]]
    in_dtype = np.dtype(in_det["dtype"]).name
    out_dtype = np.dtype(out_det["dtype"]).name
    op_names = sorted({str(d.get("op_name", "")) for d in interp._get_ops_details()})
    has_flex_ops = any("FLEX" in op.upper() or "SELECT" in op.upper() for op in op_names)

    if in_shape != [1, IMG_SIZE, IMG_SIZE, 3] or in_dtype != "float32":
        raise AssertionError(f"LiteRT input mismatch: shape={in_shape}, dtype={in_dtype}")
    if out_shape != [1, 2] or out_dtype != "float32":
        raise AssertionError(f"LiteRT output mismatch: shape={out_shape}, dtype={out_dtype}")
    if has_flex_ops:
        raise AssertionError(f"Forbidden Flex/TF Select ops detected: {op_names}")
    if size_bytes > MAX_TFLITE_SIZE_BYTES:
        raise AssertionError(f"TFLite size {size_bytes} exceeds 5.0 MB ceiling!")

    export_info = {
        "calibration": calibration_info,
        "clone_max_diff": clone_max_diff,
        "tflite_size_bytes": size_bytes,
        "in_name": str(in_det["name"]),
        "out_name": str(out_det["name"]),
        "in_shape": in_shape,
        "out_shape": out_shape,
        "in_dtype": in_dtype,
        "out_dtype": out_dtype,
        "op_names": op_names,
        "has_flex_ops": has_flex_ops,
    }
    return clean_model, interp, export_info
