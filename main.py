"""FastAPI backend: upload a face image or video, get Real/Fake, confidence and Grad-CAM++ heatmaps."""
import io
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from config import (
    ALLOWED_TYPES,
    ALLOWED_VIDEO_TYPES,
    DISCLAIMER,
    MAX_UPLOAD_MB,
    MAX_VIDEO_MB,
    MODEL_PATH,
    STATIC_DIR,
)
from model_service import DeepfakeDetector

detector = None   # filled in when the server starts


@asynccontextmanager
async def lifespan(app):
    """Runs once when the server starts: load the model so requests are fast."""
    global detector
    detector = DeepfakeDetector(MODEL_PATH)
    print("Model loaded on:", detector.device)
    yield


app = FastAPI(title="Deepfake Detection API", version="1.0", lifespan=lifespan)

# Allows a web page on another address to call this API. Restrict this in production.
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------- What the API sends back ----------
class Probabilities(BaseModel):
    Real: float
    Fake: float


class KeyFrame(BaseModel):
    timestamp: float
    prediction: str
    confidence: float
    probabilities: Probabilities
    face_found: bool
    original_image: str
    heatmap_image: str
    overlay_image: str


class PredictionResponse(BaseModel):
    prediction: str              # "Real" or "Fake"
    confidence: float            # percent, for the predicted class
    probabilities: Probabilities
    face_found: bool             # False means the whole image was used
    original_image: str          # picture the model saw (data URL)
    heatmap_image: str           # Grad-CAM++ heatmap (data URL)
    overlay_image: str           # heatmap on top of the picture (data URL)
    disclaimer: str
    is_video: Optional[bool] = False
    frames_analyzed: Optional[int] = None
    fake_frames: Optional[int] = None
    real_frames: Optional[int] = None
    key_frames: Optional[List[KeyFrame]] = None


def is_video_file(file: UploadFile) -> bool:
    ext = Path(file.filename or "").suffix.lower()
    return (
        file.content_type in ALLOWED_VIDEO_TYPES
        or (file.content_type and file.content_type.startswith("video/"))
        or ext in {".mp4", ".mov", ".webm", ".avi", ".mkv"}
    )


def is_image_file(file: UploadFile) -> bool:
    ext = Path(file.filename or "").suffix.lower()
    return (
        file.content_type in ALLOWED_TYPES
        or (file.content_type and file.content_type.startswith("image/"))
        or ext in {".jpg", ".jpeg", ".png", ".webp"}
    )


def process_video_upload(file: UploadFile) -> dict:
    max_bytes = MAX_VIDEO_MB * 1024 * 1024
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        written = 0
        try:
            while chunk := file.file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video file is too big. Maximum allowed size is {MAX_VIDEO_MB} MB."
                    )
                tmp.write(chunk)
            tmp.flush()
        except HTTPException:
            tmp.close()
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    try:
        result = detector.predict_video(tmp_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process video: {str(e)}")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    result["disclaimer"] = DISCLAIMER
    return result


def process_image_upload(file: UploadFile) -> dict:
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Image file is too big. Maximum allowed size is {MAX_UPLOAD_MB} MB."
        )

    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="This file is not a valid image.")

    result = detector.predict(image)
    result["is_video"] = False
    result["disclaimer"] = DISCLAIMER
    return result


# ---------- Endpoints ----------
@app.get("/", include_in_schema=False)
def home():
    """A simple web page for trying the API."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    """Check that the server is running and the model is loaded."""
    if detector is None:
        return {"status": "starting", "model_loaded": False}
    return {
        "status": "ok",
        "model_loaded": True,
        "device": detector.device,
        "max_video_mb": MAX_VIDEO_MB,
        "max_image_mb": MAX_UPLOAD_MB,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(file: UploadFile = File(...)):
    """Upload an image (up to 5 MB) or video (up to 20 MB). Returns prediction, confidence and Grad-CAM++ heatmap."""
    if is_video_file(file):
        return process_video_upload(file)
    elif is_image_file(file):
        return process_image_upload(file)
    else:
        raise HTTPException(
            status_code=415,
            detail=(
                "Unsupported file format. Please upload a photo "
                f"(JPG, PNG, WEBP up to {MAX_UPLOAD_MB} MB) or video "
                f"(MP4, WEBM, MOV, AVI up to {MAX_VIDEO_MB} MB)."
            ),
        )


@app.post("/predict-video", response_model=PredictionResponse)
def predict_video(file: UploadFile = File(...)):
    """Explicit endpoint for video uploads (up to 20 MB). Analyzes 20 sampled frames."""
    if not is_video_file(file):
        raise HTTPException(
            status_code=415,
            detail=f"Please upload a supported video format (MP4, WEBM, MOV, AVI up to {MAX_VIDEO_MB} MB).",
        )
    return process_video_upload(file)
