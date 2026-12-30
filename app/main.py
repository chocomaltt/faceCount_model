"""
FaceCount Edge AI — FastAPI Application Entrypoint.

Wires together the lifespan-managed LiteRT inference engine, CORS middleware,
static portfolio web interface, and modular API routers.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    DATA_CONTRACT_PATH,
    DEFAULT_DET_SCORE_THRESHOLD,
    DETECTOR_NMS_THRESHOLD,
    DETECTOR_PATH,
    MAX_IMAGE_DIM,
    MODEL_INPUT_SCALE,
    MODEL_PATH,
    NUM_THREADS,
    PORT,
    STATIC_DIR,
)
from app.inference import EdgeGenderCounter, release_memory
from app.routers import predict, system


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.engine = EdgeGenderCounter(
        model_path=MODEL_PATH,
        detector_path=DETECTOR_PATH,
        max_dimension=MAX_IMAGE_DIM,
        num_threads=NUM_THREADS,
        score_threshold=DEFAULT_DET_SCORE_THRESHOLD,
        nms_threshold=DETECTOR_NMS_THRESHOLD,
        input_scale=MODEL_INPUT_SCALE,
        data_contract_path=DATA_CONTRACT_PATH,
    )
    yield
    application.state.engine = None
    release_memory()


app = FastAPI(
    title="FaceCount Edge AI",
    description=(
        "Event participant gender counting powered by a dynamic-range quantized "
        "MobileNetV2 LiteRT classifier (facecount.tflite, 1.58 MB) and multi-angle "
        "OpenCV YuNet ONNX face detector (228 KB) with 5-point similarity alignment, "
        "architected for <= 2 GB RAM edge devices."
    ),
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

app.include_router(system.router)
app.include_router(predict.router)


@app.get("/", include_in_schema=False)
async def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Web UI not found.")
    return FileResponse(index_file)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=PORT, workers=1)
