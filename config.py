"""Settings for the deepfake detection API. Change values here, not in the other files."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Where the trained model file is (copy best_vit.pt from your Google Drive into the models folder)
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "models" / "best_vit.pt"))
STATIC_DIR = BASE_DIR / "static"

# These must match the values used when the model was trained in the notebook
IMG_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASSES = ["Real", "Fake"]        # Real = 0, Fake = 1
DETECT_WIDTH = 640                # face detection runs on a smaller copy (faster)
FACE_MARGIN = 0.3                 # extra space around the face

# Video rules: we sample 20 frames spread across the clip, score each one and combine them
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/quicktime", "video/webm", "video/x-msvideo", "video/x-matroska"}
MAX_VIDEO_MB = 20
VIDEO_FRAMES = 20        # 20 frames sampled from each video
KEY_FRAMES = 3           # frames shown with a Grad-CAM++ explanation

# Upload rules
MAX_UPLOAD_MB = 5
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALL_ALLOWED_TYPES = ALLOWED_TYPES | ALLOWED_VIDEO_TYPES

# Shown with every result
DISCLAIMER = (
    "The heatmap shows regions that influenced the model's decision. "
    "It is a visual explanation, NOT proof that media is fake."
)
