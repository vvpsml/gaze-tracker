import numpy as np
import pytest

from gaze_tracker.blink import eye_aspect_ratio, is_blinking
from gaze_tracker.gaze import LEFT_EYE, RIGHT_EYE


def face(eye_height: float) -> np.ndarray:
    pts = np.zeros((478, 2))
    for (lc, rc, up, lo, iris), x0 in ((RIGHT_EYE, 100.0), (LEFT_EYE, 200.0)):
        pts[lc], pts[rc] = (x0, 50), (x0 + 40, 50)
        pts[up], pts[lo] = (x0 + 20, 50 - eye_height / 2), (x0 + 20, 50 + eye_height / 2)
        pts[iris] = (x0 + 20, 50)
    return pts


def test_open_eye():
    assert eye_aspect_ratio(face(12), RIGHT_EYE) == pytest.approx(0.3)
    assert not is_blinking(face(12))


def test_closed_eye():
    assert is_blinking(face(2))
