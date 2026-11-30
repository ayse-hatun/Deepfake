# Deepfake Detection API (FastAPI)

Upload a face image or video and get back **Real / Fake**, the **confidence**, and **Grad-CAM++ heatmaps**.

> The heatmap shows regions that influenced the model. It is a visual explanation, **not proof** that media is fake.

## Features
- **Photo analysis**: JPG, PNG, WEBP up to 5 MB.
- **Video analysis**: MP4, WEBM, MOV, AVI up to 20 MB, sampling 20 evenly-spaced frames with Grad-CAM++ for key moments.
- **Explainability**: Grad-CAM++ heatmaps and attention zones.

## Folder structure

```
deepfake_api/
├── main.py            # the API (endpoints, image & video upload checks)
├── model_service.py   # loads the model, finds faces, runs Grad-CAM++
├── video_utils.py     # samples evenly-spaced frames from video
├── config.py          # all settings in one place
├── requirements.txt
├── static/index.html  # interactive web UI supporting photo & video
└── models/            # put best_vit.pt here
```

## Setup

1. **Copy your trained model** into the `models/` folder as `best_vit.pt`.
2. **Start the server:**
   ```bash
   py -3.14 -m uvicorn main:app --reload
   ```
3. Open:
   - http://127.0.0.1:8000 for the web interface
   - http://127.0.0.1:8000/docs for the Swagger API docs

## Endpoints

| Method | URL | What it does |
|---|---|---|
| GET | `/` | Web page for trying the API |
| GET | `/health` | Checks the server, model status, and upload limits |
| POST | `/predict` | Upload an image (up to 5 MB) or video (up to 20 MB) |
| POST | `/predict-video` | Dedicated video upload endpoint (up to 20 MB, 20 frames) |

### Example requests

**Photo:**
```bash
curl -X POST http://127.0.0.1:8000/predict -F "file=@face.jpg"
```

**Video:**
```bash
curl -X POST http://127.0.0.1:8000/predict -F "file=@clip.mp4"
```

### Example response

```json
{
  "prediction": "Fake",
  "confidence": 91.2,
  "probabilities": {"Real": 8.8, "Fake": 91.2},
  "face_found": true,
  "original_image": "data:image/png;base64,...",
  "heatmap_image": "data:image/png;base64,...",
  "overlay_image": "data:image/png;base64,...",
  "disclaimer": "The heatmap shows regions that influenced the model's decision. ..."
}
```

The three images are *data URLs*, so you can put them straight into `<img src="...">`.

### Errors

| Code | Meaning |
|---|---|
| 400 | The file is not a valid image |
| 413 | The file is bigger than 5 MB |
| 415 | The file type is not JPG, PNG or WEBP |
| 422 | No file was sent |

## How it works (in short)

1. The server loads the model **once** when it starts.
2. `/predict` checks the upload, then opens it as an image.
3. MTCNN finds the face and crops it (if no face is found, the whole image is used and `face_found` is `false`).
4. The Vision Transformer predicts Real or Fake with a confidence.
5. Grad-CAM++ builds the heatmap, and everything is returned as JSON.

## Good to know

- It is **much faster on a GPU**, but works on CPU (expect a second or two per image).
- Only one request uses the model at a time (a lock in `model_service.py`), because Grad-CAM++ and the model are shared.
- Keep the settings in `config.py` (image size, normalization, face margin) the same as in the training notebook.
- Change the model location with an environment variable: `MODEL_PATH=/path/to/best_vit.pt uvicorn main:app`.
- `allow_origins=["*"]` in `main.py` is fine for learning. Restrict it before putting this online.
