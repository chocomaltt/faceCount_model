"""Prediction endpoints: single image, sequential multi-image batch, and legacy mobile API."""

from __future__ import annotations

import asyncio
from dataclasses import asdict

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile

from app.config import DEFAULT_DET_SCORE_THRESHOLD, MAX_BATCH_FILES
from app.dependencies import get_engine, read_upload_limited
from app.inference import EdgeGenderCounter, get_process_memory_mb, release_memory
from app.schemas import (
    BatchErrorItem,
    BatchPredictResponse,
    BatchSummary,
    ImageResultResponse,
    LegacyPredictResponse,
)

router = APIRouter()


@router.post("/api/predict", response_model=ImageResultResponse, tags=["Inference"])
async def predict_single(
    file: UploadFile = File(..., description="Single event image (JPEG, PNG, WebP)"),
    score_threshold: float = Query(
        default=DEFAULT_DET_SCORE_THRESHOLD,
        ge=0.3,
        le=0.95,
        description="YuNet face detection confidence threshold",
    ),
    min_confidence: float = Query(default=0.0, ge=0.0, le=0.99, description="Minimum gender confidence"),
    engine: EdgeGenderCounter = Depends(get_engine),
):
    raw = await read_upload_limited(file)
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        res = await asyncio.to_thread(
            engine.predict_bytes,
            raw,
            file.filename or "upload.jpg",
            score_threshold,
            min_confidence,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        del raw

    payload = asdict(res)
    payload["memory_rss_mb"] = get_process_memory_mb()
    return ImageResultResponse(**payload)


@router.post("/api/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
async def predict_batch_sequential(
    files: list[UploadFile] = File(..., description="Multiple event images processed sequentially"),
    score_threshold: float = Query(
        default=DEFAULT_DET_SCORE_THRESHOLD,
        ge=0.3,
        le=0.95,
        description="YuNet face detection confidence threshold",
    ),
    min_confidence: float = Query(default=0.0, ge=0.0, le=0.99, description="Minimum gender confidence"),
    engine: EdgeGenderCounter = Depends(get_engine),
):
    """
    Accepts multiple uploaded images and processes them strictly ONE AT A TIME
    (sequentially) to keep peak RAM flat on 2 GB edge devices.
    """
    if not files:
        raise HTTPException(status_code=400, detail="At least one image file is required.")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {MAX_BATCH_FILES} images allowed per batch request to protect edge memory.",
        )

    results: list[ImageResultResponse] = []
    errors: list[BatchErrorItem] = []
    total_male = 0
    total_female = 0
    total_ms = 0.0

    for upload in files:
        fname = upload.filename or "unnamed.jpg"
        try:
            raw = await read_upload_limited(upload)
            if not raw:
                errors.append(BatchErrorItem(filename=fname, error="File is empty."))
                continue

            res = await asyncio.to_thread(
                engine.predict_bytes,
                raw,
                fname,
                score_threshold,
                min_confidence,
            )
            del raw

            total_male += res.male
            total_female += res.female
            total_ms += res.processing_ms

            item_dict = asdict(res)
            item_dict["memory_rss_mb"] = get_process_memory_mb()
            results.append(ImageResultResponse(**item_dict))
        except HTTPException as exc:
            errors.append(BatchErrorItem(filename=fname, error=str(exc.detail)))
        except ValueError as exc:
            errors.append(BatchErrorItem(filename=fname, error=str(exc)))
        except Exception as exc:
            errors.append(BatchErrorItem(filename=fname, error=f"Processing failed: {exc}"))
        finally:
            await upload.close()

    release_memory()

    total_faces = total_male + total_female
    succeeded = len(results)
    summary = BatchSummary(
        total_images=len(files),
        succeeded=succeeded,
        failed=len(errors),
        total_male=total_male,
        total_female=total_female,
        total_faces=total_faces,
        male_ratio=round((total_male / total_faces) * 100.0, 1) if total_faces else 0.0,
        female_ratio=round((total_female / total_faces) * 100.0, 1) if total_faces else 0.0,
        total_processing_ms=round(total_ms, 1),
        avg_ms_per_image=round(total_ms / succeeded, 1) if succeeded else 0.0,
    )

    return BatchPredictResponse(
        summary=summary,
        results=results,
        errors=errors,
        memory_rss_mb=get_process_memory_mb(),
    )


@router.post("/predict", response_model=LegacyPredictResponse, tags=["Legacy Mobile API"])
async def predict_legacy(
    files: UploadFile = File(...),
    engine: EdgeGenderCounter = Depends(get_engine),
):
    """Backward-compatible single-image endpoint matching the original mobile app API."""
    raw = await read_upload_limited(files)
    if not raw:
        raise HTTPException(status_code=400, detail=f"{files.filename} is empty")
    try:
        res = await asyncio.to_thread(engine.predict_bytes, raw, files.filename or "upload.jpg")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        del raw

    return LegacyPredictResponse(male=res.male, female=res.female, image=res.image)
