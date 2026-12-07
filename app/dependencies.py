"""Shared FastAPI dependencies and upload utilities."""

from __future__ import annotations

from fastapi import HTTPException, Request, UploadFile

from app.config import MAX_UPLOAD_BYTES, MAX_UPLOAD_MB
from app.inference import EdgeGenderCounter


def get_engine(request: Request) -> EdgeGenderCounter:
    """Retrieve the shared LiteRT inference engine initialized during app lifespan."""
    engine: EdgeGenderCounter | None = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine is not initialized.")
    return engine


async def read_upload_limited(upload: UploadFile) -> bytes:
    """Read an uploaded file in chunks while enforcing MAX_UPLOAD_BYTES."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 512 * 1024  # 512 KB chunks
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            await upload.close()
            raise HTTPException(
                status_code=413,
                detail=f"'{upload.filename}' exceeds the {MAX_UPLOAD_MB} MB file size limit.",
            )
        chunks.append(chunk)
    await upload.close()
    return b"".join(chunks)
