"""Loads the trained Vision Transformer and explains its predictions with Grad-CAM++."""
import base64
import io
import threading

import cv2
import numpy as np
import timm
import torch
from facenet_pytorch import MTCNN
from PIL import Image
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms as T

from config import (
    CLASSES,
    DETECT_WIDTH,
    FACE_MARGIN,
    IMG_SIZE,
    KEY_FRAMES,
    MEAN,
    STD,
    VIDEO_FRAMES,
)
from video_utils import sample_frames


def vit_reshape(tokens, height=14, width=14):
    """Turn ViT tokens into a (batch, channels, 14, 14) grid for Grad-CAM++."""
    patches = tokens[:, 1:, :]                                  # drop the CLS token
    grid = patches.reshape(tokens.size(0), height, width, tokens.size(2))
    return grid.permute(0, 3, 1, 2)


def to_data_url(rgb_array):
    """Turn an RGB image (numpy array) into a text string a web page can show."""
    buffer = io.BytesIO()
    Image.fromarray(rgb_array).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return "data:image/png;base64," + encoded


class DeepfakeDetector:
    """Loads everything once, then predicts and explains one image at a time."""

    def __init__(self, model_path):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}. "
                "Copy best_vit.pt from your Google Drive into the models folder."
            )

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. The Transformer model, with the weights you trained in the notebook
        self.model = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=2)
        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        if isinstance(state_dict, dict):
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            elif "model" in state_dict:
                state_dict = state_dict["model"]
            elif "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device)
        self.model.eval()

        # 2. The face detector (same one used in the notebook)
        self.face_detector = MTCNN(keep_all=True, device=self.device)

        # 3. Grad-CAM++ on the last transformer block
        self.cam = GradCAMPlusPlus(model=self.model,
                                   target_layers=[self.model.blocks[-1].norm1],
                                   reshape_transform=vit_reshape)

        # 4. Turns a picture into numbers the model understands
        self.transform = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

        # Grad-CAM++ and the model are shared, so only one request may use them at a time
        self.lock = threading.Lock()

    def crop_face(self, image):
        """Return a square crop around the biggest face, or None if no face is found."""
        width, height = image.size

        # Detect on a smaller copy, because big images are slow
        scale = min(1.0, DETECT_WIDTH / width)
        small = image.resize((int(width * scale), int(height * scale)))

        boxes, _ = self.face_detector.detect(small)
        if boxes is None or len(boxes) == 0:
            return None

        # Pick the biggest face and convert its position back to the full-size image
        x1, y1, x2, y2 = max(boxes, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
        x1, y1, x2, y2 = x1 / scale, y1 / scale, x2 / scale, y2 / scale

        # Make a square box with some extra space around the face
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1) * (1 + 2 * FACE_MARGIN)
        left = int(max(center_x - side / 2, 0))
        top = int(max(center_y - side / 2, 0))
        right = int(min(center_x + side / 2, width))
        bottom = int(min(center_y + side / 2, height))
        return image.crop((left, top, right, bottom))

    def predict(self, image):
        """Predict Real/Fake for a PIL image and build the Grad-CAM++ pictures."""
        with self.lock:
            # 1. Find the face (if none is found, use the whole image)
            face = self.crop_face(image)
            face_found = face is not None
            if not face_found:
                face = image
            face = face.resize((IMG_SIZE, IMG_SIZE))
            face_array = np.array(face)                         # RGB, values 0-255
            tensor = self.transform(face).unsqueeze(0).to(self.device)

            # 2. Prediction and confidence
            with torch.no_grad():
                probs = self.model(tensor).softmax(dim=1)[0].cpu().numpy()
            predicted = int(probs.argmax())

            # 3. Grad-CAM++ heatmap for the predicted class
            heatmap = self.cam(input_tensor=tensor,
                               targets=[ClassifierOutputTarget(predicted)])[0]

        # 4. Make the colour heatmap and the overlay pictures
        colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        overlay = show_cam_on_image(face_array.astype(np.float32) / 255, heatmap, use_rgb=True)

        return {
            "prediction": CLASSES[predicted],
            "confidence": round(float(probs[predicted]) * 100, 2),
            "probabilities": {CLASSES[0]: round(float(probs[0]) * 100, 2),
                              CLASSES[1]: round(float(probs[1]) * 100, 2)},
            "face_found": face_found,
            "original_image": to_data_url(face_array),
            "heatmap_image": to_data_url(colored),
            "overlay_image": to_data_url(overlay),
        }

    def predict_video(self, video_path):
        """Predict Real/Fake across 20 sampled frames and build Grad-CAM++ for key frames."""
        frames = sample_frames(video_path, count=VIDEO_FRAMES)
        if not frames:
            raise ValueError("No frames could be extracted from this video.")

        frame_results = []
        with self.lock:
            for timestamp, frame_img in frames:
                face = self.crop_face(frame_img)
                face_found = face is not None
                if not face_found:
                    face = frame_img
                face = face.resize((IMG_SIZE, IMG_SIZE))
                face_array = np.array(face)
                tensor = self.transform(face).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    probs = self.model(tensor).softmax(dim=1)[0].cpu().numpy()
                predicted = int(probs.argmax())

                frame_results.append({
                    "timestamp": timestamp,
                    "face_found": face_found,
                    "face_array": face_array,
                    "tensor": tensor,
                    "predicted": predicted,
                    "probs": probs,
                })

            avg_real = float(np.mean([fr["probs"][0] for fr in frame_results]))
            avg_fake = float(np.mean([fr["probs"][1] for fr in frame_results]))
            overall_pred = 1 if avg_fake >= 0.5 else 0
            overall_conf = round(float(avg_fake if overall_pred == 1 else avg_real) * 100, 2)

            fake_count = sum(1 for fr in frame_results if fr["predicted"] == 1)
            real_count = len(frame_results) - fake_count

            # Select key frames for Grad-CAM++ visualization
            sorted_by_relevance = sorted(
                frame_results,
                key=lambda fr: fr["probs"][overall_pred],
                reverse=True
            )
            key_candidates = sorted_by_relevance[:min(KEY_FRAMES, len(frame_results))]
            key_candidates.sort(key=lambda fr: fr["timestamp"])

            key_frames_data = []
            for fr in key_candidates:
                pred = fr["predicted"]
                heatmap = self.cam(input_tensor=fr["tensor"],
                                   targets=[ClassifierOutputTarget(pred)])[0]
                colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
                colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
                overlay = show_cam_on_image(fr["face_array"].astype(np.float32) / 255, heatmap, use_rgb=True)

                key_frames_data.append({
                    "timestamp": fr["timestamp"],
                    "prediction": CLASSES[pred],
                    "confidence": round(float(fr["probs"][pred]) * 100, 2),
                    "probabilities": {
                        CLASSES[0]: round(float(fr["probs"][0]) * 100, 2),
                        CLASSES[1]: round(float(fr["probs"][1]) * 100, 2),
                    },
                    "face_found": fr["face_found"],
                    "original_image": to_data_url(fr["face_array"]),
                    "heatmap_image": to_data_url(colored),
                    "overlay_image": to_data_url(overlay),
                })

        primary = key_frames_data[0] if key_frames_data else None

        return {
            "prediction": CLASSES[overall_pred],
            "confidence": overall_conf,
            "probabilities": {
                CLASSES[0]: round(avg_real * 100, 2),
                CLASSES[1]: round(avg_fake * 100, 2),
            },
            "face_found": any(fr["face_found"] for fr in frame_results),
            "is_video": True,
            "frames_analyzed": len(frame_results),
            "fake_frames": fake_count,
            "real_frames": real_count,
            "original_image": primary["original_image"] if primary else "",
            "heatmap_image": primary["heatmap_image"] if primary else "",
            "overlay_image": primary["overlay_image"] if primary else "",
            "key_frames": key_frames_data,
        }
