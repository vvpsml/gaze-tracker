"""Blink detection with the eye aspect ratio (EAR).

EAR = eye height / eye width, using the lid and corner landmarks. It is about
0.25-0.35 with the eye open and drops toward 0 during a blink. While the eye
is closed the iris landmarks are guesses, so those samples should be dropped.
"""

import numpy as np

from .gaze import LEFT_EYE, RIGHT_EYE

DEFAULT_THRESHOLD = 0.18


def eye_aspect_ratio(points: np.ndarray, indices: tuple[int, int, int, int, int]) -> float:
    left_corner, right_corner, upper, lower, _iris = (points[i] for i in indices)
    width = np.linalg.norm(right_corner - left_corner)
    if width == 0:
        return 0.0
    return float(np.linalg.norm(lower - upper) / width)


def is_blinking(points: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> bool:
    """True if the mean EAR of both eyes is below the threshold."""
    ear = (eye_aspect_ratio(points, RIGHT_EYE) + eye_aspect_ratio(points, LEFT_EYE)) / 2
    return ear < threshold
