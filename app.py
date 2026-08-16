import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
import uvicorn
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# from src.logger.logger import logging
from src.config.configuration import ConfigurationManager
from src.components.model_preparation import ModelPreparation
from src.components.prediction import Prediction

# Constants 
MAX_VIDEO_SIZE_BYTES = 500 * 1024 * 1024          # 500 MB hard cap
ALLOWED_EXTENSIONS   = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg", ".wmv", ".flv"}
DEVICE               = "cuda" if torch.cuda.is_available() else "cpu"
_prediction: Prediction | None = None


def _load_model() -> Prediction:
    """Build model + load best_model.pth once at startup."""
    # logging.info(f"Loading model on device: {DEVICE}")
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
    # logging.info("Model loaded and ready.")
    return prediction


# its used to load model at startup the model and avoid loading it for every request
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _prediction
    # logging.info("=== DeepScan API startup ===")
    _prediction = _load_model()
    yield
    # logging.info("=== DeepScan API shutdown ===")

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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # ["http://localhost:5173"] but used allow all for development using ["*"]
    allow_credentials=True, # cookies/auth credentials are allowed
    allow_methods=["*"],    # ["GET", "POST"] , but we used allow all for development using ["*"]
    allow_headers=["*"],    # which request headers
)

# Helpers
def _validate_video_upload(file: UploadFile) -> None:
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,detail="No filename provided.",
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

# Endpoints
@app.get("/api/health", summary="Health check")
async def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "model_loaded": _prediction is not None,
    }

async def _run_prediction(file: UploadFile) -> JSONResponse:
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

        result = _prediction.api_inference(
            video_path=video_path,
            tmp_dir=tmp_dir,
        )

        return JSONResponse(content=result)

    except HTTPException: # intentional API errors
        raise

    except ValueError as exc: # Invalid processing/input like prediction pipeline might raise
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )

    except Exception as exc: # Unexpected errors
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal analysis error: {exc}",
        )

    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

@app.post("/api/analyze",summary="Analyze video for deepfakes",response_description="Deepfake analysis result with frame-level scores",)
async def analyze_video(video: UploadFile = File(..., description="Video file to analyze")):
    return await _run_prediction(video)

# @app.post("/api/predict",summary="Analyze video for deepfakes (alias)",include_in_schema=True,)
# async def predict_video(video: UploadFile = File(...)):
#     return await _run_prediction(video)

# Dev entry point 
if __name__ == "__main__":
    uvicorn.run("app:app",host="0.0.0.0",port=8000,reload=True,log_level="info",)

