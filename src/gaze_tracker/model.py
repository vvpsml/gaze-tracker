"""Download and create the MediaPipe face landmarker."""

import urllib.request
from pathlib import Path

import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
DEFAULT_MODEL = Path("models/face_landmarker.task")


def ensure_model(path: Path = DEFAULT_MODEL) -> Path:
    """Download the model file on first use."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading model to {path} ...")
        partial = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(MODEL_URL, partial)
        partial.replace(path)  # only a complete download gets the real name
    return path


def create_landmarker(video: bool, model: Path = DEFAULT_MODEL) -> vision.FaceLandmarker:
    """VIDEO mode tracks across frames (webcam); IMAGE mode handles single photos."""
    mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model(model))),
        running_mode=mode,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(options)


def landmarks_to_pixels(result, width: int, height: int) -> np.ndarray | None:
    """First face's landmarks as an (N, 2) pixel array, or None if no face."""
    if not result.face_landmarks:
        return None
    return np.array([(lm.x * width, lm.y * height) for lm in result.face_landmarks[0]])
