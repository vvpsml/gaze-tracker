"""From face landmarks to a gaze signal.

MediaPipe's face landmarker returns 478 points; 468-477 are the irises.
For each eye we take the two corners, the two eyelids and the iris center,
and express the iris position as a ratio inside the eye:

    horizontal: 0.0 = at the image-left corner, 1.0 = at the image-right corner
    vertical:   0.0 = at the upper lid,          1.0 = at the lower lid

Looking straight ahead gives roughly 0.5 / 0.5. Coordinates are in image
space (the subject's right eye appears on the left of the image).
"""

from dataclasses import dataclass

import numpy as np

# Landmark indices (MediaPipe face mesh with refined iris).
# Each tuple: (image-left corner, image-right corner, upper lid, lower lid, iris center)
RIGHT_EYE = (33, 133, 159, 145, 468)   # subject's right eye, image left
LEFT_EYE = (362, 263, 386, 374, 473)   # subject's left eye, image right


@dataclass(frozen=True)
class EyeRatio:
    horizontal: float
    vertical: float


@dataclass(frozen=True)
class GazeSample:
    right: EyeRatio
    left: EyeRatio

    @property
    def horizontal(self) -> float:
        return (self.right.horizontal + self.left.horizontal) / 2

    @property
    def vertical(self) -> float:
        return (self.right.vertical + self.left.vertical) / 2


def _project(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """Position of `point` along the segment start->end (0 at start, 1 at end)."""
    axis = end - start
    length_sq = float(axis @ axis)
    if length_sq == 0:
        raise ValueError("degenerate eye: both reference points coincide")
    return float((point - start) @ axis / length_sq)


def eye_ratio(points: np.ndarray, indices: tuple[int, int, int, int, int]) -> EyeRatio:
    """Iris position inside one eye. `points` is an (N, 2) array of x, y."""
    left_corner, right_corner, upper, lower, iris = (points[i] for i in indices)
    return EyeRatio(
        horizontal=_project(iris, left_corner, right_corner),
        vertical=_project(iris, upper, lower),
    )


def gaze_from_points(points: np.ndarray) -> GazeSample:
    """Gaze ratios for both eyes from all face landmarks."""
    if points.shape[0] < 478:
        raise ValueError(f"expected 478 landmarks with iris, got {points.shape[0]}")
    return GazeSample(right=eye_ratio(points, RIGHT_EYE), left=eye_ratio(points, LEFT_EYE))
