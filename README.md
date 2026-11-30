<div align="center">

# Unmask — Deepfake Detection API

**FastAPI service and interactive web UI for detecting deepfakes in photos and videos using a Vision Transformer (ViT), MTCNN face detection, and Grad-CAM++ visual explanations.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/ViT-timm-FF6F00?style=for-the-badge)
![Explainability](https://img.shields.io/badge/Explainability-Grad--CAM%2B%2B-E53935?style=for-the-badge)

<br />

![Unmask Web UI Hero](docs/screenshots/hero-ui.png)

</div>

> [!NOTE]
> The Grad-CAM++ heatmap highlights image regions that influenced the model's prediction. It is a **visual explanation**, not proof that media is fake.

---

## ✨ Features

- **Photo Analysis** — Supports `JPG`, `PNG`, and `WEBP` uploads up to **5 MB** with automatic EXIF orientation handling.
- **Video Analysis** — Supports `MP4`, `MOV`, `WEBM`, `AVI`, and `MKV` uploads up to **20 MB**. Samples **20 evenly spaced frames** across the clip, aggregates per-frame probabilities, and generates Grad-CAM++ explanations for the **3 key frames**.
- **Automatic Face Cropping** — Uses **MTCNN** (`facenet-pytorch`) to locate the largest face and crop with configurable margin (falls back to the full frame if no face is detected, setting `face_found: false`).
- **Grad-CAM++ Explainability** — Computes attention heatmaps from the last Vision Transformer block (`blocks[-1].norm1`) and returns the cropped input, raw heatmap, and blended overlay as base64 PNG data URLs.
- **Interactive Web UI & OpenAPI Docs** — Built-in frontend at `/` and interactive Swagger documentation at `/docs`.

---

## 📸 Screenshots

### Live Prediction & Confidence Breakdown
![Prediction Result](docs/screenshots/prediction-result.png)

### Grad-CAM++ Heatmap & Attention Explanation
![Grad-CAM++ Explanation](docs/screenshots/gradcam-explain.png)

---

## ⚙️ How It Works

```text
Upload (Image / Video)
   │
   ├─► Image ─► EXIF transpose ─► RGB
   └─► Video ─► Sample 20 evenly spaced frames (video_utils.py)
                     │
                     ▼
             MTCNN Face Detection (largest face + 30% margin)
                     │
                     ▼
        ViT Classifier (vit_small_patch16_224, 2 classes: Real / Fake)
                     │
                     ▼
      Grad-CAM++ Heatmap + Overlay (last transformer block)
                     │
                     ▼
         JSON Response (prediction, confidence, data URLs)
```

---

## 📁 Project Structure

```text
deepfake_api/
├── main.py                # FastAPI app, lifespan model loading, /health, /predict, /predict-video
├── model_service.py       # DeepfakeDetector: ViT inference, MTCNN cropping, Grad-CAM++
├── video_utils.py         # Evenly spaced video frame sampler (OpenCV + Pillow)
├── config.py              # Model path, image size, normalization, upload & video limits
├── requirements.txt       # Python dependencies
├── models/
│   └── .gitkeep           # Place best_vit.pt here (gitignored)
├── static/
│   ├── index.html         # Interactive "Unmask" web interface
│   └── hero.jpg           # Landing page artwork
└── docs/
    └── screenshots/       # README screenshots
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/ayse-hatun/Deepfake.git
cd Deepfake
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
pip install facenet-pytorch --no-deps
```
*(If `facenet-pytorch` complains about missing sub-dependencies on your platform, install it normally with `pip install facenet-pytorch`.)*

### 3. Add the trained model weights
Place your trained Vision Transformer weights at:
```text
models/best_vit.pt
```
Or point to a custom path via the `MODEL_PATH` environment variable:
```bash
# Windows PowerShell
$env:MODEL_PATH="C:\path\to\best_vit.pt"

# macOS / Linux
export MODEL_PATH=/path/to/best_vit.pt
```

### 4. Start the server
```bash
uvicorn main:app --reload
```

Open in your browser:
- **Web UI:** http://127.0.0.1:8000
- **Swagger Docs:** http://127.0.0.1:8000/docs

---

## 🔌 API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Interactive web interface |
| `GET` | `/health` | Server status, loaded device (`cpu`/`cuda`), and upload limits |
| `POST` | `/predict` | Analyze an image (≤ 5 MB) or video (≤ 20 MB) |
| `POST` | `/predict-video` | Dedicated video endpoint (≤ 20 MB, 20 sampled frames) |

### Example Requests

**Analyze an image:**
```bash
curl -X POST http://127.0.0.1:8000/predict -F "file=@face.jpg"
```

**Analyze a video:**
```bash
curl -X POST http://127.0.0.1:8000/predict-video -F "file=@clip.mp4"
```

### Example Response

```json
{
  "prediction": "Fake",
  "confidence": 91.2,
  "probabilities": {
    "Real": 8.8,
    "Fake": 91.2
  },
  "face_found": true,
  "original_image": "data:image/png;base64,...",
  "heatmap_image": "data:image/png;base64,...",
  "overlay_image": "data:image/png;base64,...",
  "disclaimer": "The heatmap shows regions that influenced the model's decision. It is a visual explanation, NOT proof that media is fake.",
  "is_video": false
}
```

> Video responses also include `frames_analyzed`, `fake_frames`, `real_frames`, and `key_frames` (top 3 frames with timestamps and individual Grad-CAM++ heatmaps).

### Error Codes

| Status | Meaning |
|---|---|
| `400` | Invalid or unreadable image/video file |
| `413` | File exceeds size limit (`5 MB` for images, `20 MB` for videos) |
| `415` | Unsupported media format |
| `422` | Missing `file` field in request |

---

## 🛠️ Configuration & Notes

- **Settings:** All model/preprocessing constants (`IMG_SIZE = 224`, `MEAN`, `STD`, `FACE_MARGIN = 0.3`, `VIDEO_FRAMES = 20`, `KEY_FRAMES = 3`) live in [`config.py`](config.py) and should match your training setup.
- **Hardware:** Runs automatically on CUDA GPU when available, with CPU fallback.
- **Concurrency:** Inference uses a `threading.Lock` in [`model_service.py`](model_service.py) because the ViT model and Grad-CAM++ hooks are shared.
- **CORS:** `allow_origins=["*"]` is enabled in [`main.py`](main.py) for local development—restrict this before deploying publicly.
