"""Reads evenly spaced frames from a video file."""
import cv2
import numpy as np
from PIL import Image

MAX_SIDE = 1280   # large frames are shrunk to save memory


def sample_frames(video_path, count):
    """Return a list of (time_in_seconds, PIL image) spread evenly across the video."""
    video = cv2.VideoCapture(str(video_path))
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = video.get(cv2.CAP_PROP_FPS) or 25.0

    if total <= 0:
        video.release()
        raise ValueError("Could not read this video. Try an MP4 file.")

    frames = []
    for number in np.unique(np.linspace(0, total - 1, count).astype(int)):
        video.set(cv2.CAP_PROP_POS_FRAMES, int(number))
        success, bgr = video.read()
        if not success:
            continue
        image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        frames.append((round(float(number) / fps, 2), image))

    video.release()
    if not frames:
        raise ValueError("Could not read any frames from this video.")
    return frames
