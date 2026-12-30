"""Streaming tf.data pipeline, unified headwrap oval masking, and validation slice loaders."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tensorflow as tf

from scripts.training.constants import (
    BATCH_SIZE,
    DETERMINISTIC_CLOTH_PALETTE_RGB,
    HEADWRAP_CX_RANGE,
    HEADWRAP_CY_RANGE,
    HEADWRAP_DRAPE_PROB,
    HEADWRAP_DRAPE_RATIO_RANGE,
    HEADWRAP_JAW_TAPER_RANGE,
    HEADWRAP_MASK_PROB,
    HEADWRAP_RX_RANGE,
    HEADWRAP_RY_RANGE,
    IMG_SIZE,
    NUM_PARALLEL_CALLS,
    PREFETCH_BUFFER,
    REPO_ROOT,
    SEED,
)

_NP_YY, _NP_XX = np.meshgrid(
    np.arange(IMG_SIZE, dtype=np.float32),
    np.arange(IMG_SIZE, dtype=np.float32),
    indexing="ij",
)


# ---------------------------------------------------------------------------
# Unified Headwrap Alpha & Cloth Rendering (TF Graph + NumPy Slice Parity)
# ---------------------------------------------------------------------------


def _tf_headwrap_alpha_160(
    cx: tf.Tensor,
    cy: tf.Tensor,
    rx: tf.Tensor,
    ry: tf.Tensor,
    jaw_taper: tf.Tensor,
    use_drape: tf.Tensor,
    drape_ratio: tf.Tensor,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Compute feathered [160, 160, 1] outer-oval cloth mask alpha in TensorFlow."""
    coords = tf.range(IMG_SIZE, dtype=tf.float32)
    yy, xx = tf.meshgrid(coords, coords, indexing="ij")
    rx_eff = tf.where(yy > cy, rx * jaw_taper, rx)
    r_ell = tf.sqrt(tf.square((xx - cx) / rx_eff) + tf.square((yy - cy) / ry) + 1e-8)
    r_drape = tf.where(yy > cy, tf.abs(xx - cx) / (rx * drape_ratio), 0.0)
    r_norm = tf.cond(use_drape, lambda: tf.maximum(r_ell, r_drape), lambda: r_ell)
    t = tf.clip_by_value((r_norm - 0.975) / 0.050, 0.0, 1.0)
    alpha = tf.expand_dims(t * t * (3.0 - 2.0 * t), axis=-1)
    return alpha, yy, xx


def _tf_sample_cloth_color_rgb() -> tf.Tensor:
    """Sample headscarf/hood/cap cloth RGB in [0, 1] across the 5 campus palettes."""
    palette_id = tf.random.uniform((), minval=0, maxval=5, dtype=tf.int32)
    v_dark = tf.random.uniform((), 0.06, 0.18)
    c_dark = tf.stack(
        [
            v_dark + tf.random.uniform((), -0.012, 0.012),
            v_dark + tf.random.uniform((), -0.010, 0.010),
            v_dark + tf.random.uniform((), -0.010, 0.016),
        ]
    )
    c_navy = tf.stack(
        [
            tf.random.uniform((), 0.10, 0.24),
            tf.random.uniform((), 0.14, 0.28),
            tf.random.uniform((), 0.23, 0.42),
        ]
    )
    sub_warm = tf.random.uniform((), minval=0, maxval=3, dtype=tf.int32)
    c_earth = tf.switch_case(
        sub_warm,
        {
            0: lambda: tf.stack([tf.random.uniform((), 0.28, 0.48), tf.random.uniform((), 0.09, 0.21), tf.random.uniform((), 0.12, 0.25)]),
            1: lambda: tf.stack([tf.random.uniform((), 0.21, 0.35), tf.random.uniform((), 0.24, 0.39), tf.random.uniform((), 0.15, 0.27)]),
            2: lambda: tf.stack([tf.random.uniform((), 0.30, 0.50), tf.random.uniform((), 0.21, 0.36), tf.random.uniform((), 0.15, 0.28)]),
        },
    )
    vb = tf.random.uniform((), 0.50, 0.72)
    c_beige = tf.stack([vb + tf.random.uniform((), 0.03, 0.09), vb + tf.random.uniform((), -0.02, 0.03), vb - tf.random.uniform((), 0.03, 0.10)])
    vl = tf.random.uniform((), 0.78, 0.94)
    c_light = tf.stack([vl + tf.random.uniform((), -0.015, 0.018), vl + tf.random.uniform((), -0.015, 0.015), vl + tf.random.uniform((), -0.018, 0.018)])

    chosen = tf.switch_case(
        palette_id,
        {0: lambda: c_dark, 1: lambda: c_navy, 2: lambda: c_earth, 3: lambda: c_beige, 4: lambda: c_light},
    )
    return tf.clip_by_value(chosen, 0.04, 0.96)


def _tf_apply_random_headwrap_160(img: tf.Tensor) -> tf.Tensor:
    cx = tf.random.uniform((), *HEADWRAP_CX_RANGE)
    cy = tf.random.uniform((), *HEADWRAP_CY_RANGE)
    rx = tf.random.uniform((), *HEADWRAP_RX_RANGE)
    ry = tf.random.uniform((), *HEADWRAP_RY_RANGE)
    alpha, yy, xx = _tf_headwrap_alpha_160(
        cx=cx,
        cy=cy,
        rx=rx,
        ry=ry,
        jaw_taper=tf.random.uniform((), *HEADWRAP_JAW_TAPER_RANGE),
        use_drape=tf.random.uniform(()) < HEADWRAP_DRAPE_PROB,
        drape_ratio=tf.random.uniform((), *HEADWRAP_DRAPE_RATIO_RANGE),
    )
    base_rgb = tf.reshape(_tf_sample_cloth_color_rgb(), [1, 1, 3])
    grad = tf.random.uniform((), 0.025, 0.065)
    y_norm = (yy / float(IMG_SIZE - 1)) - 0.45
    x_fold = tf.square((xx - cx) / float(0.5 * IMG_SIZE)) * 0.035
    shade = tf.expand_dims(1.0 - grad * y_norm - x_fold, axis=-1)
    grain = tf.random.normal([IMG_SIZE, IMG_SIZE, 3], mean=0.0, stddev=0.008)
    cloth = tf.clip_by_value(base_rgb * shade + grain, 0.02, 0.97)
    return tf.ensure_shape(tf.clip_by_value(img * (1.0 - alpha) + cloth * alpha, 0.0, 1.0), [IMG_SIZE, IMG_SIZE, 3])


def _tf_apply_deterministic_val_headwrap_160(img: tf.Tensor, idx: tf.Tensor) -> tf.Tensor:
    """Apply deterministic headwrap mask to exact 35% (7/20) of validation monitoring samples."""
    apply_mask = tf.math.floormod(idx, 20) < 7

    def _masked() -> tf.Tensor:
        f_idx = tf.cast(tf.math.floormod(idx, 97), tf.float32) / 97.0
        cx = HEADWRAP_CX_RANGE[0] + (HEADWRAP_CX_RANGE[1] - HEADWRAP_CX_RANGE[0]) * f_idx
        cy = HEADWRAP_CY_RANGE[0] + (HEADWRAP_CY_RANGE[1] - HEADWRAP_CY_RANGE[0]) * tf.math.floormod(f_idx * 3.7, 1.0)
        rx = HEADWRAP_RX_RANGE[0] + (HEADWRAP_RX_RANGE[1] - HEADWRAP_RX_RANGE[0]) * tf.math.floormod(f_idx * 5.3, 1.0)
        ry = HEADWRAP_RY_RANGE[0] + (HEADWRAP_RY_RANGE[1] - HEADWRAP_RY_RANGE[0]) * tf.math.floormod(f_idx * 7.1, 1.0)
        alpha, yy, _ = _tf_headwrap_alpha_160(
            cx=cx,
            cy=cy,
            rx=rx,
            ry=ry,
            jaw_taper=tf.constant(0.90, dtype=tf.float32),
            use_drape=tf.constant(True),
            drape_ratio=tf.constant(0.90, dtype=tf.float32),
        )
        palette_table = tf.constant(DETERMINISTIC_CLOTH_PALETTE_RGB, dtype=tf.float32)
        base_rgb = tf.reshape(tf.gather(palette_table, tf.math.floormod(idx, 5)), [1, 1, 3])
        shade = tf.expand_dims(1.0 - 0.045 * ((yy / float(IMG_SIZE - 1)) - 0.45), axis=-1)
        cloth = tf.clip_by_value(base_rgb * shade, 0.02, 0.97)
        return tf.ensure_shape(tf.clip_by_value(img * (1.0 - alpha) + cloth * alpha, 0.0, 1.0), [IMG_SIZE, IMG_SIZE, 3])

    return tf.cond(apply_mask, _masked, lambda: img)


def cv2_apply_headwrap_mask_160_rgb(rgb: np.ndarray, mask_seed: int) -> np.ndarray:
    """Deterministic NumPy headwrap mask sharing identical oval bounds with TF training."""
    rng = np.random.RandomState(int(mask_seed) & 0x7FFFFFFF)
    cx = float(rng.uniform(*HEADWRAP_CX_RANGE))
    cy = float(rng.uniform(*HEADWRAP_CY_RANGE))
    rx = float(rng.uniform(*HEADWRAP_RX_RANGE))
    ry = float(rng.uniform(*HEADWRAP_RY_RANGE))
    jaw_taper = float(rng.uniform(*HEADWRAP_JAW_TAPER_RANGE))

    rx_eff = np.where(_NP_YY > cy, rx * jaw_taper, rx)
    r_ell = np.sqrt(((_NP_XX - cx) / rx_eff) ** 2 + ((_NP_YY - cy) / ry) ** 2 + 1e-8)
    if rng.rand() < HEADWRAP_DRAPE_PROB:
        drape_ratio = float(rng.uniform(*HEADWRAP_DRAPE_RATIO_RANGE))
        r_drape = np.where(_NP_YY > cy, np.abs(_NP_XX - cx) / (rx * drape_ratio), 0.0)
        r_norm = np.maximum(r_ell, r_drape)
    else:
        r_norm = r_ell

    t = np.clip((r_norm - 0.975) / 0.050, 0.0, 1.0)
    alpha = (t * t * (3.0 - 2.0 * t))[..., np.newaxis].astype(np.float32)

    pid = int(rng.randint(0, 5))
    if pid == 0:
        v = float(rng.uniform(0.06, 0.18))
        base = [v + rng.uniform(-0.012, 0.012), v + rng.uniform(-0.010, 0.010), v + rng.uniform(-0.010, 0.016)]
    elif pid == 1:
        base = [rng.uniform(0.10, 0.24), rng.uniform(0.14, 0.28), rng.uniform(0.23, 0.42)]
    elif pid == 2:
        sub = int(rng.randint(0, 3))
        ranges = (
            ((0.28, 0.48), (0.09, 0.21), (0.12, 0.25)),
            ((0.21, 0.35), (0.24, 0.39), (0.15, 0.27)),
            ((0.30, 0.50), (0.21, 0.36), (0.15, 0.28)),
        )[sub]
        base = [rng.uniform(*ranges[0]), rng.uniform(*ranges[1]), rng.uniform(*ranges[2])]
    elif pid == 3:
        vb = float(rng.uniform(0.50, 0.72))
        base = [vb + rng.uniform(0.03, 0.09), vb + rng.uniform(-0.02, 0.03), vb - rng.uniform(0.03, 0.10)]
    else:
        vl = float(rng.uniform(0.78, 0.94))
        base = [vl + rng.uniform(-0.015, 0.018), vl + rng.uniform(-0.015, 0.015), vl + rng.uniform(-0.018, 0.018)]

    base_arr = np.clip(np.array(base, dtype=np.float32), 0.04, 0.96).reshape((1, 1, 3))
    grad = float(rng.uniform(0.025, 0.065))
    y_norm = (_NP_YY / float(IMG_SIZE - 1)) - 0.45
    x_fold = (((_NP_XX - cx) / float(0.5 * IMG_SIZE)) ** 2) * 0.035
    shade = (1.0 - grad * y_norm - x_fold)[..., np.newaxis].astype(np.float32)
    cloth = np.clip(base_arr * shade, 0.02, 0.97)
    return np.clip(rgb * (1.0 - alpha) + cloth * alpha, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Geometric & Photometric TF Augmentations
# ---------------------------------------------------------------------------


def _tf_replicate_aspect_preserve_160(img: tf.Tensor) -> tf.Tensor:
    shape = tf.shape(img)
    h, w = shape[0], shape[1]
    scale = tf.cast(IMG_SIZE, tf.float32) / tf.maximum(tf.cast(tf.maximum(h, w), tf.float32), 1.0)
    new_h = tf.clip_by_value(tf.cast(tf.math.round(tf.cast(h, tf.float32) * scale), tf.int32), 1, IMG_SIZE)
    new_w = tf.clip_by_value(tf.cast(tf.math.round(tf.cast(w, tf.float32) * scale), tf.int32), 1, IMG_SIZE)
    resized = tf.image.resize(img, [new_h, new_w], method=tf.image.ResizeMethod.BILINEAR)

    pt, pl = (IMG_SIZE - new_h) // 2, (IMG_SIZE - new_w) // 2
    row_idx = tf.clip_by_value(tf.range(IMG_SIZE, dtype=tf.int32) - pt, 0, new_h - 1)
    col_idx = tf.clip_by_value(tf.range(IMG_SIZE, dtype=tf.int32) - pl, 0, new_w - 1)
    return tf.ensure_shape(tf.gather(tf.gather(resized, row_idx, axis=0), col_idx, axis=1), [IMG_SIZE, IMG_SIZE, 3])


def _tf_affine_warp_160(
    img: tf.Tensor,
    theta_rad: tf.Tensor,
    zoom_x: tf.Tensor,
    zoom_y: tf.Tensor,
    tx_px: tf.Tensor,
    ty_px: tf.Tensor,
) -> tf.Tensor:
    coords = tf.range(IMG_SIZE, dtype=tf.float32)
    yy, xx = tf.meshgrid(coords, coords, indexing="ij")
    center = 0.5 * float(IMG_SIZE - 1)
    dx, dy = xx - center, yy - center

    cos_t, sin_t = tf.cos(theta_rad), tf.sin(theta_rad)
    src_x = (cos_t * dx + sin_t * dy) / tf.maximum(zoom_x, 0.25) + center - tx_px
    src_y = (-sin_t * dx + cos_t * dy) / tf.maximum(zoom_y, 0.25) + center - ty_px

    x0 = tf.cast(tf.floor(src_x), tf.int32)
    y0 = tf.cast(tf.floor(src_y), tf.int32)
    wx = tf.expand_dims(src_x - tf.floor(src_x), axis=-1)
    wy = tf.expand_dims(src_y - tf.floor(src_y), axis=-1)

    x0_b = tf.clip_by_value(x0, 0, IMG_SIZE - 1)
    x1_b = tf.clip_by_value(x0 + 1, 0, IMG_SIZE - 1)
    y0_b = tf.clip_by_value(y0, 0, IMG_SIZE - 1)
    y1_b = tf.clip_by_value(y0 + 1, 0, IMG_SIZE - 1)

    flat = tf.reshape(img, [IMG_SIZE * IMG_SIZE, 3])
    top = tf.gather(flat, y0_b * IMG_SIZE + x0_b) * (1.0 - wx) + tf.gather(flat, y0_b * IMG_SIZE + x1_b) * wx
    bot = tf.gather(flat, y1_b * IMG_SIZE + x0_b) * (1.0 - wx) + tf.gather(flat, y1_b * IMG_SIZE + x1_b) * wx
    return tf.ensure_shape(top * (1.0 - wy) + bot * wy, [IMG_SIZE, IMG_SIZE, 3])


def _tf_random_cutout_local_mean(img: tf.Tensor) -> tf.Tensor:
    cut_h = tf.random.uniform((), minval=18, maxval=28, dtype=tf.int32)
    cut_w = tf.random.uniform((), minval=18, maxval=28, dtype=tf.int32)
    cy = tf.random.uniform((), minval=0, maxval=IMG_SIZE - cut_h + 1, dtype=tf.int32)
    cx = tf.random.uniform((), minval=0, maxval=IMG_SIZE - cut_w + 1, dtype=tf.int32)

    local_mean = tf.reduce_mean(img[cy : cy + cut_h, cx : cx + cut_w, :], axis=[0, 1], keepdims=True)
    fill_color = 0.5 * local_mean + 0.25
    ry = tf.range(IMG_SIZE, dtype=tf.int32)[:, None]
    rx = tf.range(IMG_SIZE, dtype=tf.int32)[None, :]
    mask = tf.expand_dims((ry >= cy) & (ry < cy + cut_h) & (rx >= cx) & (rx < cx + cut_w), axis=-1)
    return tf.ensure_shape(tf.where(mask, tf.broadcast_to(fill_color, [IMG_SIZE, IMG_SIZE, 3]), img), [IMG_SIZE, IMG_SIZE, 3])


def make_train_preprocess_fn():
    deg_to_rad = float(math.pi / 180.0)
    shift_primary, shift_full = 0.10 * float(IMG_SIZE), 0.12 * float(IMG_SIZE)

    def _preprocess(path: tf.Tensor, label: tf.Tensor, weight: tf.Tensor):
        img = tf.image.convert_image_dtype(tf.io.decode_jpeg(tf.io.read_file(path), channels=3), tf.float32)

        used_iso = tf.random.uniform(()) < 0.22
        img = tf.cond(
            used_iso,
            lambda: _tf_replicate_aspect_preserve_160(img),
            lambda: tf.ensure_shape(tf.image.resize(img, [IMG_SIZE, IMG_SIZE]), [IMG_SIZE, IMG_SIZE, 3]),
        )
        img = tf.image.random_flip_left_right(img)

        apply_hw = tf.random.uniform(()) < HEADWRAP_MASK_PROB
        img = tf.cond(apply_hw, lambda: _tf_apply_random_headwrap_160(img), lambda: img)

        u_geo = tf.random.uniform(())

        def _geo() -> tf.Tensor:
            max_deg = tf.where(u_geo < 0.68, 22.0, 33.0)
            max_s = tf.where(u_geo < 0.68, shift_primary, shift_full)
            theta = tf.random.uniform((), -max_deg * deg_to_rad, max_deg * deg_to_rad)
            zx = tf.cond(used_iso, lambda: tf.random.uniform((), 0.93, 1.07), lambda: tf.random.uniform((), 0.78, 1.08))
            zy = tf.random.uniform((), 0.90, 1.12)
            return _tf_affine_warp_160(img, theta, zx, zy, tf.random.uniform((), -max_s, max_s), tf.random.uniform((), -max_s, max_s))

        img = tf.cond(u_geo < 0.82, _geo, lambda: img)

        def _lowres() -> tf.Tensor:
            sz = tf.random.uniform((), minval=28, maxval=69, dtype=tf.int32)
            small = tf.image.resize(img, [sz, sz], method=tf.image.ResizeMethod.AREA)
            return tf.ensure_shape(tf.image.resize(small, [IMG_SIZE, IMG_SIZE]), [IMG_SIZE, IMG_SIZE, 3])

        img = tf.cond(tf.random.uniform(()) < 0.30, _lowres, lambda: img)

        def _light() -> tf.Tensor:
            lit = tf.image.random_brightness(img, max_delta=0.12)
            lit = tf.image.random_contrast(lit, lower=0.82, upper=1.18)
            lit = tf.image.random_saturation(lit, lower=0.82, upper=1.18)
            return tf.clip_by_value(tf.image.random_hue(lit, max_delta=0.025), 0.0, 1.0)

        img = tf.cond(tf.random.uniform(()) < 0.75, _light, lambda: img)
        img = tf.cond(tf.random.uniform(()) < 0.20, lambda: _tf_random_cutout_local_mean(img), lambda: img)
        img = tf.ensure_shape(tf.clip_by_value(img, 0.0, 1.0), [IMG_SIZE, IMG_SIZE, 3])

        is_fem = tf.equal(label, 0)
        cond_mult = tf.where(apply_hw, tf.where(is_fem, 1.10, 0.90), tf.where(is_fem, 0.56, 1.44))
        return img, tf.one_hot(label, depth=2, dtype=tf.float32), weight * tf.cast(cond_mult, tf.float32)

    return _preprocess


def preprocess_val_sample(idx: tf.Tensor, path: tf.Tensor, label: tf.Tensor):
    img = tf.image.convert_image_dtype(tf.io.decode_jpeg(tf.io.read_file(path), channels=3), tf.float32)
    img = tf.ensure_shape(tf.clip_by_value(tf.image.resize(img, [IMG_SIZE, IMG_SIZE]), 0.0, 1.0), [IMG_SIZE, IMG_SIZE, 3])
    img = _tf_apply_deterministic_val_headwrap_160(img, idx)
    return img, tf.one_hot(label, depth=2, dtype=tf.float32)


def build_datasets(
    train_entries: list[dict[str, Any]],
    val_entries: list[dict[str, Any]],
    seed: int = SEED,
) -> tuple[tf.data.Dataset, tf.data.Dataset, dict[int, float]]:
    shuffled_train = list(train_entries)
    random.Random(seed).shuffle(shuffled_train)

    n_total = len(shuffled_train)
    n_fem = max(1, sum(1 for e in shuffled_train if int(e["label"]) == 0))
    n_male = max(1, sum(1 for e in shuffled_train if int(e["label"]) == 1))
    class_weights = {0: float(n_total) / (2.0 * n_fem), 1: float(n_total) / (2.0 * n_male)}

    train_paths = [str(REPO_ROOT / e["path"]) for e in shuffled_train]
    train_labels = [int(e["label"]) for e in shuffled_train]
    train_weights = [float(class_weights[int(e["label"])]) for e in shuffled_train]

    shuffled_val = list(val_entries)
    random.Random(seed).shuffle(shuffled_val)
    val_paths = [str(REPO_ROOT / e["path"]) for e in shuffled_val]
    val_labels = [int(e["label"]) for e in shuffled_val]

    train_ds = (
        tf.data.Dataset.from_tensor_slices((train_paths, train_labels, train_weights))
        .shuffle(buffer_size=min(4096, len(train_paths)), seed=seed, reshuffle_each_iteration=True)
        .map(make_train_preprocess_fn(), num_parallel_calls=NUM_PARALLEL_CALLS, deterministic=False)
        .batch(BATCH_SIZE, drop_remainder=False)
        .prefetch(PREFETCH_BUFFER)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((list(range(len(shuffled_val))), val_paths, val_labels))
        .map(preprocess_val_sample, num_parallel_calls=NUM_PARALLEL_CALLS, deterministic=True)
        .batch(BATCH_SIZE, drop_remainder=False)
        .prefetch(PREFETCH_BUFFER)
    )
    return train_ds, val_ds, class_weights


# ---------------------------------------------------------------------------
# Deterministic OpenCV Slice Loaders (Offline Evaluation & Calibration)
# ---------------------------------------------------------------------------


def cv2_load_direct_160_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise RuntimeError(f"Failed to read validation image: {path}")
    resized = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)


def cv2_load_tilted_160_rgb(path: Path, angle_deg: float) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise RuntimeError(f"Failed to read validation image: {path}")
    resized = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    rot_m = cv2.getRotationMatrix2D((0.5 * (IMG_SIZE - 1), 0.5 * (IMG_SIZE - 1)), float(angle_deg), 1.0)
    tilted = cv2.warpAffine(resized, rot_m, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(tilted, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)


def cv2_load_isotropic_replicate_160_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise RuntimeError(f"Failed to read validation image: {path}")
    h, w = bgr.shape[:2]
    scale = float(IMG_SIZE) / float(max(h, w))
    new_w = max(1, min(IMG_SIZE, int(round(w * scale))))
    new_h = max(1, min(IMG_SIZE, int(round(h * scale))))
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    rem_h, rem_w = IMG_SIZE - new_h, IMG_SIZE - new_w
    padded = cv2.copyMakeBorder(
        resized,
        rem_h // 2,
        rem_h - rem_h // 2,
        rem_w // 2,
        rem_w - rem_w // 2,
        borderType=cv2.BORDER_REPLICATE,
    )
    return cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)


def cv2_load_headwrap_masked_160_rgb(path: Path, mask_seed: int) -> np.ndarray:
    return cv2_apply_headwrap_mask_160_rgb(cv2_load_direct_160_rgb(path), mask_seed=mask_seed)


def select_paired_stratified_slice(
    val_entries: list[dict[str, Any]],
    per_class: int = 1000,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], list[int]]:
    rng = random.Random(seed)
    females = [e for e in val_entries if int(e["label"]) == 0]
    males = [e for e in val_entries if int(e["label"]) == 1]
    k = min(per_class, len(females), len(males))
    f_sample, m_sample = rng.sample(females, k), rng.sample(males, k)
    entries: list[dict[str, Any]] = []
    mask_seeds: list[int] = []
    for idx in range(k):
        m_seed = seed * 10007 + idx
        entries.extend((f_sample[idx], m_sample[idx]))
        mask_seeds.extend((m_seed, m_seed))
    return entries, mask_seeds
