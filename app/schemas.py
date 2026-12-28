"""Pydantic response schemas for the FaceCount API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class FaceDetail(BaseModel):
    label: str
    confidence: float
    box: list[int]
    detection_score: float | None = None


class ImageResultResponse(BaseModel):
    filename: str
    male: int
    female: int
    total_faces: int
    processing_ms: float
    original_size: list[int]
    processed_size: list[int]
    image: str
    faces: list[FaceDetail] = Field(default_factory=list)
    memory_rss_mb: float


class BatchSummary(BaseModel):
    total_images: int
    succeeded: int
    failed: int
    total_male: int
    total_female: int
    total_faces: int
    male_ratio: float
    female_ratio: float
    total_processing_ms: float
    avg_ms_per_image: float
    processing_strategy: str = "sequential_edge_pipeline"


class BatchErrorItem(BaseModel):
    filename: str
    error: str


class BatchPredictResponse(BaseModel):
    summary: BatchSummary
    results: list[ImageResultResponse]
    errors: list[BatchErrorItem] = Field(default_factory=list)
    memory_rss_mb: float


class LegacyPredictResponse(BaseModel):
    male: int
    female: int
    image: str
