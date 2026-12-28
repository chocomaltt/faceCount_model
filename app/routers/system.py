"""System telemetry (/api/health) and bundled recruiter demo sample endpoints."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response

from app.config import (
    CURATED_SAMPLES,
    DEFAULT_DET_SCORE_THRESHOLD,
    MAX_BATCH_FILES,
    MAX_UPLOAD_MB,
    SAMPLES_DIR,
)
from app.dependencies import get_engine
from app.inference import EdgeGenderCounter, get_process_memory_mb
from app.schemas import ImageResultResponse

router = APIRouter(prefix="/api")


def _resolve_sample(sample_id: str) -> tuple[dict[str, str], Path]:
    for item in CURATED_SAMPLES:
        if item["id"] == sample_id:
            file_path = SAMPLES_DIR / item["filename"]
            if file_path.exists():
                return item, file_path
            break
    raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")


@router.get("/health", tags=["System"])
async def health(engine: EdgeGenderCounter = Depends(get_engine)) -> dict[str, Any]:
    return {
        "status": "ready",
        "model": {
            "name": engine.model_path.name,
            "runtime": "LiteRT (ai_edge_litert) + XNNPACK",
            "quantization": "Dynamic-Range Quantized TFLite",
            "size_kb": engine.model_size_kb,
            "input_shape": engine.input_shape,
            "detector": "OpenCV YuNet (face_detection_yunet_2023mar.onnx)",
            "detector_size_kb": engine.detector_size_kb,
        },
        "edge_config": {
            "processing_mode": "sequential_per_image",
            "target_ram_budget_mb": 2048,
            "max_image_dimension": engine.max_dimension,
            "max_upload_mb": MAX_UPLOAD_MB,
            "max_batch_files": MAX_BATCH_FILES,
            "tflite_threads": engine.num_threads,
        },
        "telemetry": {
            "memory_rss_mb": get_process_memory_mb(),
        },
    }


@router.get("/samples", tags=["Demo Samples"])
async def list_samples() -> dict[str, Any]:
    available = []
    for item in CURATED_SAMPLES:
        path = SAMPLES_DIR / item["filename"]
        if path.exists():
            available.append(
                {
                    "id": item["id"],
                    "filename": item["filename"],
                    "title": item["title"],
                    "description": item["description"],
                    "size_kb": round(path.stat().st_size / 1024.0, 1),
                    "thumb_url": f"/api/samples/{item['id']}/thumb",
                }
            )
    return {"samples": available}


@router.get("/samples/{sample_id}/thumb", tags=["Demo Samples"])
async def sample_thumbnail(sample_id: str) -> Response:
    _, file_path = _resolve_sample(sample_id)

    def _build_thumb() -> bytes:
        img = cv2.imread(str(file_path))
        if img is None:
            raise ValueError("Unable to decode sample image.")
        h, w = img.shape[:2]
        max_side = 360
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok:
            raise ValueError("Failed to encode thumbnail.")
        return buf.tobytes()

    jpeg_bytes = await asyncio.to_thread(_build_thumb)
    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.post("/samples/{sample_id}/predict", response_model=ImageResultResponse, tags=["Demo Samples"])
async def predict_sample(
    sample_id: str,
    score_threshold: float = Query(default=DEFAULT_DET_SCORE_THRESHOLD, ge=0.3, le=0.95),
    min_confidence: float = Query(default=0.0, ge=0.0, le=0.99),
    engine: EdgeGenderCounter = Depends(get_engine),
):
    item, file_path = _resolve_sample(sample_id)
    raw = await asyncio.to_thread(file_path.read_bytes)
    try:
        res = await asyncio.to_thread(
            engine.predict_bytes,
            raw,
            item["filename"],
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
