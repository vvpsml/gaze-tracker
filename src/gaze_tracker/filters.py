"""Smoothing filters for the gaze signal.

Raw iris positions jitter from frame to frame. Two classic filters:

- Moving average over the last N samples: simple, but it lags behind fast
  eye movements by about N/2 frames.
- Kalman filter with a constant-velocity model: keeps an estimate of position
  and velocity, predicts the next sample and corrects it with the measurement.
  It reacts to saccades faster than a moving average for the same smoothness.

Both work on one value at a time so they can run live, frame by frame.
"""

from collections import deque

import numpy as np


class MovingAverage:
    def __init__(self, window: int = 5):
        if window < 1:
            raise ValueError("window must be >= 1")
        self._buf: deque[float] = deque(maxlen=window)

    def update(self, value: float) -> float:
        self._buf.append(value)
        return sum(self._buf) / len(self._buf)


class Kalman1D:
    """Constant-velocity Kalman filter for one coordinate.

    process_var: how much the true velocity may change per second^2 (higher =
    follows the measurement more). measurement_var: variance of the raw signal
    (estimate it from a log while looking at a fixed point).
    """

    def __init__(self, process_var: float = 1.0, measurement_var: float = 1e-4):
        self.q = process_var
        self.r = measurement_var
        self.x: np.ndarray | None = None      # state: [position, velocity]
        self.p = np.eye(2)                    # state covariance
        self._h = np.array([[1.0, 0.0]])      # we only measure position

    def update(self, z: float, dt: float) -> float:
        if self.x is None:                    # first sample initializes the state
            self.x = np.array([z, 0.0])
            self.p = np.diag([self.r, 1.0])
            return z

        f = np.array([[1.0, dt], [0.0, 1.0]])
        # white-acceleration process noise
        q = self.q * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])

        # predict
        self.x = f @ self.x
        self.p = f @ self.p @ f.T + q

        # correct
        s = (self._h @ self.p @ self._h.T)[0, 0] + self.r
        k = (self.p @ self._h.T)[:, 0] / s
        self.x = self.x + k * (z - self.x[0])
        self.p = (np.eye(2) - np.outer(k, self._h[0])) @ self.p
        return float(self.x[0])
