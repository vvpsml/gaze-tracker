import numpy as np
import pytest

from gaze_tracker.gaze import LEFT_EYE, RIGHT_EYE, eye_ratio, gaze_from_points


def face_with_iris_at(h: float, v: float) -> np.ndarray:
    """478 fake landmarks: two 40x20 px eyes, iris placed at ratio (h, v)."""
    pts = np.zeros((478, 2))
    for indices, x0 in ((RIGHT_EYE, 100.0), (LEFT_EYE, 200.0)):
        lc, rc, up, lo, iris = indices
        pts[lc] = (x0, 50)
        pts[rc] = (x0 + 40, 50)
        pts[up] = (x0 + 20, 40)
        pts[lo] = (x0 + 20, 60)
        pts[iris] = (x0 + 40 * h, 40 + 20 * v)
    return pts


@pytest.mark.parametrize("h,v", [(0.5, 0.5), (0.2, 0.5), (0.8, 0.3), (0.0, 1.0)])
def test_ratios_match_iris_position(h, v):
    g = gaze_from_points(face_with_iris_at(h, v))
    assert g.horizontal == pytest.approx(h)
    assert g.vertical == pytest.approx(v)
    assert g.right.horizontal == pytest.approx(g.left.horizontal)


def test_degenerate_eye_raises():
    pts = np.zeros((478, 2))
    with pytest.raises(ValueError):
        eye_ratio(pts, RIGHT_EYE)


def test_needs_iris_landmarks():
    with pytest.raises(ValueError):
        gaze_from_points(np.zeros((468, 2)))
