"""Map gaze ratios to screen coordinates.

The user looks at known points on the screen (a 3x3 grid). For each point we
record the median gaze ratio (h, v). Then we fit, by least squares, a
second-order polynomial for each screen axis:

    x = c0 + c1*h + c2*v + c3*h*v + c4*h^2 + c5*v^2      (same form for y)

Six coefficients per axis and nine points, so the fit is overdetermined and
the residual tells how good the calibration is.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def grid_targets(width: int, height: int, margin: float = 0.1) -> list[tuple[int, int]]:
    """3x3 grid of screen points, `margin` (fraction) away from the edges."""
    xs = np.linspace(margin, 1 - margin, 3) * width
    ys = np.linspace(margin, 1 - margin, 3) * height
    return [(int(x), int(y)) for y in ys for x in xs]


def _features(h: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones_like(h), h, v, h * v, h**2, v**2])


@dataclass
class Calibration:
    coef_x: np.ndarray
    coef_y: np.ndarray
    screen: tuple[int, int]
    rms_error_px: float

    def to_screen(self, h: float, v: float) -> tuple[float, float]:
        f = _features(np.array([h]), np.array([v]))
        return float((f @ self.coef_x)[0]), float((f @ self.coef_y)[0])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "coef_x": self.coef_x.tolist(), "coef_y": self.coef_y.tolist(),
            "screen": list(self.screen), "rms_error_px": self.rms_error_px,
        }, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["coef_x"]), np.array(d["coef_y"]), tuple(d["screen"]), d["rms_error_px"])


def fit(gaze: list[tuple[float, float]], targets: list[tuple[int, int]], screen: tuple[int, int]) -> Calibration:
    """Least-squares fit from gaze ratios to the screen points they looked at."""
    if len(gaze) != len(targets) or len(gaze) < 6:
        raise ValueError("need the same number of gaze samples and targets, at least 6")
    g = np.asarray(gaze, dtype=float)
    t = np.asarray(targets, dtype=float)
    a = _features(g[:, 0], g[:, 1])
    coef_x, *_ = np.linalg.lstsq(a, t[:, 0], rcond=None)
    coef_y, *_ = np.linalg.lstsq(a, t[:, 1], rcond=None)
    predicted = np.column_stack([a @ coef_x, a @ coef_y])
    rms = float(np.sqrt(np.mean(np.sum((predicted - t) ** 2, axis=1))))
    return Calibration(coef_x, coef_y, screen, rms)
