#!/usr/bin/env python3
"""CLI orchestrator for MobileNetV2 gender classifier training & LiteRT export.

Delegates runtime guardrails, streaming augmentations, model training/calibration,
and production-parity evaluation to the modular `scripts.training` package.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Enforce thread caps, offline W&B, and pip CUDA library paths BEFORE importing TF/OpenCV.
from scripts.training.runtime import bootstrap_process_env

bootstrap_process_env()

import argparse
import gc
import json
import random
import tempfile
import time
from typing import Any

import tensorflow as tf

from scripts.training.constants import (
    DATA_CONTRACT_PATH,
    DEFAULT_BEST_KERAS_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_TFLITE_PATH,
    IMG_SIZE,
    LEGACY_DYNAMIC_TFLITE_PATH,
    RSS_GUARDRAIL_MB,
    SEED,
    SPLIT_MANIFEST_PATH,
)
from scripts.training.data import build_datasets
from scripts.training.evaluate import (
    build_metadata_payload,
    evaluate_acceptance_gates,
    evaluate_validation_slices,
    run_campus_audit_with_production_engine,
)
from scripts.training.model import calibrate_and_export_litert, train_two_stage_or_warm_start
from scripts.training.runtime import (
    configure_tf_and_cv2,
    enforce_rss_guardrail,
    make_rss_guardrail_callback,
    set_all_seeds,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train pose- & headwrap-robust MobileNetV2 and export LiteRT TFLite."
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--warm-start", type=str, default=None, help="Optional warm-start .keras checkpoint.")
    parser.add_argument("--warm-start-lr", type=float, default=5e-5, help="Initial CosineDecay LR for warm-start.")
    parser.add_argument("--stage1-epochs", type=int, default=2)
    parser.add_argument("--stage2-epochs", type=int, default=9)
    parser.add_argument("--unfreeze-from", type=str, default="block_5_expand")
    parser.add_argument("--slice-per-class", type=int, default=1000)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Fast end-to-end check in a temp directory without touching saved_model/.",
    )
    return parser.parse_args()


def _load_and_verify_contracts() -> tuple[dict[str, Any], dict[str, Any], str, str]:
    contract = json.loads(DATA_CONTRACT_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    contract_sha = sha256_file(DATA_CONTRACT_PATH)
    manifest_sha = sha256_file(SPLIT_MANIFEST_PATH)

    if contract_sha != manifest.get("data_contract_sha256"):
        raise RuntimeError(
            f"data_contract.json SHA-256 mismatch: {contract_sha} != {manifest.get('data_contract_sha256')}"
        )
    if contract["input_shape"] != [1, IMG_SIZE, IMG_SIZE, 3] or contract["dtype"] != "float32":
        raise RuntimeError(f"Unexpected tensor contract: {contract['input_shape']} {contract['dtype']}")
    if contract["label_map"] != {"0": "female", "1": "male"}:
        raise RuntimeError(f"Unexpected label_map: {contract['label_map']}")
    return contract, manifest, contract_sha, manifest_sha


def _resolve_warm_start(raw_arg: str | None) -> Path | None:
    if not raw_arg:
        return None
    cand = Path(raw_arg)
    if not cand.is_absolute():
        cand = (REPO_ROOT / cand).resolve()
    if not cand.exists():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {cand}")
    return cand


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args()
    gpus = configure_tf_and_cv2()
    set_all_seeds(args.seed)
    enforce_rss_guardrail("startup")

    contract, manifest, contract_sha, manifest_file_sha = _load_and_verify_contracts()
    legacy_pre_sha = sha256_file(LEGACY_DYNAMIC_TFLITE_PATH) if LEGACY_DYNAMIC_TFLITE_PATH.exists() else None
    warm_start_path = _resolve_warm_start(args.warm_start)

    train_entries: list[dict[str, Any]] = manifest["splits"]["train"]
    val_entries: list[dict[str, Any]] = manifest["splits"]["validation"]

    tmp_ctx = tempfile.TemporaryDirectory(prefix="facecount_smoke_") if args.smoke_test else None
    try:
        if args.smoke_test and tmp_ctx is not None:
            tmp_dir = Path(tmp_ctx.name)
            best_keras_path = tmp_dir / "model_gender_best.keras"
            tflite_path = tmp_dir / "facecount.tflite"
            metadata_path = tmp_dir / "facecount_metadata.json"
            rng = random.Random(args.seed)
            train_entries = rng.sample(train_entries, min(256, len(train_entries)))
            val_entries = rng.sample(val_entries, min(128, len(val_entries)))
            stage1_epochs, stage2_epochs, slice_per_class, cal_per_class = 1, 1, 32, 32
        else:
            best_keras_path = DEFAULT_BEST_KERAS_PATH
            tflite_path = DEFAULT_TFLITE_PATH
            metadata_path = DEFAULT_METADATA_PATH
            stage1_epochs = 0 if warm_start_path is not None else args.stage1_epochs
            stage2_epochs = args.stage2_epochs
            slice_per_class = args.slice_per_class
            cal_per_class = 1500

        print(
            f"=== FaceCount MobileNetV2 Training & LiteRT Export "
            f"(warm_start={warm_start_path}, smoke_test={args.smoke_test}, GPUs={gpus}) ==="
        )
        print(f"Train samples: {len(train_entries)} | Validation samples: {len(val_entries)}")

        # 1. Build streaming datasets
        tf.keras.mixed_precision.set_global_policy("float32")
        train_ds, val_ds, class_weights = build_datasets(train_entries, val_entries, seed=args.seed)
        rss_cb = make_rss_guardrail_callback(limit_mb=RSS_GUARDRAIL_MB)

        # 2. Train Stage 1 + Stage 2 (or warm-start Stage 2)
        stage2_tmp_ckpt, train_summary = train_two_stage_or_warm_start(
            train_ds=train_ds,
            val_ds=val_ds,
            num_train_samples=len(train_entries),
            stage1_epochs=stage1_epochs,
            stage2_epochs=stage2_epochs,
            unfreeze_from=args.unfreeze_from,
            warm_start_path=warm_start_path,
            warm_start_lr=args.warm_start_lr,
            best_keras_path=best_keras_path,
            rss_cb=rss_cb,
        )
        del train_ds, val_ds
        gc.collect()

        # 3. Calibrate output bias & export pure-Builtin LiteRT TFLite
        print("\n--- Stage 3: Clean 50/50 calibration & LiteRT float32 export ---")
        clean_model, interp, export_info = calibrate_and_export_litert(
            stage2_tmp_ckpt=stage2_tmp_ckpt,
            best_keras_path=best_keras_path,
            tflite_path=tflite_path,
            val_entries=val_entries,
            cal_per_class=cal_per_class,
            seed=args.seed,
        )

        # 4. Evaluate validation slices & production campus audit
        print("\n--- Stage 4: Validation slices & production EdgeGenderCounter campus audit ---")
        eval_metrics = evaluate_validation_slices(
            clean_model=clean_model,
            interp=interp,
            val_entries=val_entries,
            slice_per_class=slice_per_class,
            seed=args.seed,
        )
        campus_checks, sanity_checks, campus_available = run_campus_audit_with_production_engine(
            tflite_path=tflite_path,
            det_thresh=0.65,
        )

        if legacy_pre_sha is not None and sha256_file(LEGACY_DYNAMIC_TFLITE_PATH) != legacy_pre_sha:
            raise AssertionError("saved_model/model_gender_dynamic.tflite was unexpectedly modified!")

        curr_rss_mb, peak_rss_mb = enforce_rss_guardrail("final")
        peak_rss_mb = max(peak_rss_mb, rss_cb.peak_rss_mb)
        total_wall_sec = time.perf_counter() - t0

        # 5. Evaluate gates & persist metadata
        gates = evaluate_acceptance_gates(
            export_info=export_info,
            eval_metrics=eval_metrics,
            campus_checks=campus_checks,
            campus_available=campus_available,
            peak_rss_mb=peak_rss_mb,
        )
        metadata = build_metadata_payload(
            seed=args.seed,
            smoke_test=bool(args.smoke_test),
            tflite_path=tflite_path,
            best_keras_path=best_keras_path,
            legacy_pre_sha=legacy_pre_sha,
            contract_sha=contract_sha,
            manifest_file_sha=manifest_file_sha,
            manifest_canonical_sha=manifest.get("manifest_sha256"),
            contract=contract,
            class_weights=class_weights,
            train_summary=train_summary,
            export_info=export_info,
            eval_metrics=eval_metrics,
            campus_checks=campus_checks,
            sanity_checks=sanity_checks,
            gpus=gpus,
            curr_rss_mb=curr_rss_mb,
            peak_rss_mb=peak_rss_mb,
            total_wall_sec=total_wall_sec,
            gates=gates,
        )
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        lv = eval_metrics["litert_full_validation"]
        qp = eval_metrics["quantization_parity"]
        print(
            f"\n=== VERIFICATION SUMMARY ===\n"
            f"LiteRT Val Acc: {lv['accuracy'] * 100:.2f}% | Gap: {lv['subgroup_recall_gap'] * 100:.2f}% | "
            f"Flip Rate: {qp['flip_rate_pct']:.4f}% | Peak RSS: {peak_rss_mb:.1f} MB | Wall: {total_wall_sec:.1f}s\n"
            f"Gates ({sum(gates.values())}/{len(gates)}): {json.dumps(gates)}"
        )

        if not args.smoke_test and not all(gates.values()):
            failed = [k for k, v in gates.items() if not v]
            raise RuntimeError(f"Acceptance gates failed: {failed}")
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
