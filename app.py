"""
DeepScan — FastAPI backend
==========================
Exposes:
  POST /api/analyze   – deepfake prediction (also aliased as /api/predict)
  GET  /api/health    – liveness probe

Run from the project root:
  uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

import shutil
import tempfile
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
import uvicorn
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.logger.logger import logging
from src.config.configuration import ConfigurationManager
from src.components.model_preparation import ModelPreparation
from src.components.prediction import Prediction

# ── Constants ──
MAX_VIDEO_SIZE_BYTES = 500 * 1024 * 1024          # 500 MB hard cap
ALLOWED_EXTENSIONS   = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg", ".wmv", ".flv"}
DEVICE               = "cuda" if torch.cuda.is_available() else "cpu"

# ── Application-level singleton 
# The model is expensive to load (~162 MB) so we load it once at startup and
# reuse the same Prediction object for every request.
_prediction: Prediction | None = None


def _load_model() -> Prediction:
    """Build model + load best_model.pth once at startup."""
    logging.info(f"Loading model on device: {DEVICE}")
    config = ConfigurationManager()

    model_preparation_config = config.get_model_preparation_config()
    model_preparation = ModelPreparation(
        model_preparation_config=model_preparation_config,
        dataset_creation_artifact=None,
    )
    model = model_preparation.build_model_for_inference()

    prediction_config = config.get_prediction_config()
    prediction = Prediction(
        prediction_config=prediction_config,
        model=model,
    )
    logging.info("Model loaded and ready.")
    return prediction


# ── Lifespan (replaces deprecated on_event) 
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _prediction
    logging.info("=== DeepScan API startup ===")
    _prediction = _load_model()
    yield
    logging.info("=== DeepScan API shutdown ===")


# ── FastAPI app  
app = FastAPI(
    title="DeepScan — AI Deepfake Detection",
    description=(
        "Upload a video to receive a frame-by-frame deepfake analysis using "
        "EfficientNet-B4 + Transformer Encoder + InsightFace."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS  ───────
# Allow all origins during development; restrict in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers  ────
def _validate_video_upload(file: UploadFile) -> None:
    """Raise HTTP 400/413 if the upload does not look like a valid video."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename provided.",
        )

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file type '{suffix}'. "
                f"Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            ),
        )


# ── Endpoints  ──
@app.get("/api/health", summary="Health check")
async def health():
    """Returns server status and compute device."""
    return {
        "status": "ok",
        "device": DEVICE,
        "model_loaded": _prediction is not None,
    }


async def _run_prediction(file: UploadFile) -> JSONResponse:
    """
    Shared implementation for /api/analyze and /api/predict.

    Lifecycle:
      1. Validate upload
      2. Stream to a temp file (avoids loading 500 MB into RAM)
      3. Run api_inference() which extracts frames, detects faces,
         runs the model, and returns a plain dict
      4. Delete the temp directory unconditionally (finally block)
    """
    _validate_video_upload(file)

    if _prediction is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded yet. Please retry in a moment.",
        )

    tmp_dir  = Path(tempfile.mkdtemp(prefix="deepscan_"))
    video_path = tmp_dir / file.filename

    try:
        # ── Stream upload to disk 
        bytes_written = 0
        with open(video_path, "wb") as out:
            chunk_size = 1024 * 1024  # 1 MB chunks
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                bytes_written += len(chunk)
                if bytes_written > MAX_VIDEO_SIZE_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds the 500 MB size limit.",
                    )
                out.write(chunk)

        logging.info(
            f"Received video: '{file.filename}' "
            f"({bytes_written / (1024**2):.1f} MB) → {video_path}"
        )

        # ── Run inference 
        result = _prediction.api_inference(
            video_path=video_path,
            tmp_dir=tmp_dir,
        )

        return JSONResponse(content=result)

    except HTTPException:
        raise  # pass through FastAPI HTTP errors unchanged

    except ValueError as exc:
        # Raised by api_inference when no faces are detected.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )

    except Exception as exc:
        logging.error(f"Prediction error: {exc}\n{traceback.format_exc()}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal analysis error: {exc}",
        )

    finally:
        # Always delete temp directory — no video is stored permanently.
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
            logging.info(f"Cleaned up temp dir: {tmp_dir}")


@app.post(
    "/api/analyze",
    summary="Analyze video for deepfakes",
    response_description="Deepfake analysis result with frame-level scores",
)
async def analyze_video(video: UploadFile = File(..., description="Video file to analyze")):
    """
    Upload a video file (MP4, AVI, MOV, MKV, WebM — max 500 MB).

    Returns:
    - `prediction`: REAL or DEEPFAKE
    - `real_probability` / `deepfake_probability`: 0–1 floats
    - `confidence`: probability of the winning class
    - `frames_analyzed`: number of frames sampled (≤ 32)
    - `faces_detected`: frames that had a detectable face
    - `processing_time_seconds`: wall-clock time for the full pipeline
    - `frame_scores`: per-frame list with `score`, `timestamp`, `thumbnail` (base64 JPEG),
      and `is_influential` (True for the top-5 frames by temporal attention weight)

    > **Note**: `is_influential` identifies frames that contributed most to the model's
    > decision — it is a model-interpretability signal, not direct evidence of manipulation.
    """
    return await _run_prediction(video)


@app.post(
    "/api/predict",
    summary="Analyze video for deepfakes (alias)",
    include_in_schema=True,
)
async def predict_video(video: UploadFile = File(...)):
    """Alias of /api/analyze for backward compatibility."""
    return await _run_prediction(video)


# ── Dev entry point 
if __name__ == "__main__":
    uvicorn.run("app:app",host="0.0.0.0",port=8000,reload=True,log_level="info",)

