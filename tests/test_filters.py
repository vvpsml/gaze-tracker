import numpy as np
import pytest

from gaze_tracker.filters import Kalman1D, MovingAverage


def test_moving_average():
    f = MovingAverage(3)
    assert [f.update(v) for v in (3, 6, 9, 12)] == [3, 4.5, 6, 9]


def test_moving_average_rejects_bad_window():
    with pytest.raises(ValueError):
        MovingAverage(0)


def noisy_step(n=300, dt=1 / 30, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    truth = np.where(np.arange(n) < n // 2, 0.3, 0.7)  # a saccade halfway
    return truth, truth + rng.normal(0, noise, n), dt


def test_kalman_reduces_noise():
    truth, z, dt = noisy_step()
    k = Kalman1D(process_var=1.0, measurement_var=0.01**2)
    est = np.array([k.update(v, dt) for v in z])
    steady = slice(20, 140)
    assert np.std(est[steady] - truth[steady]) < 0.6 * np.std(z[steady] - truth[steady])


def test_kalman_follows_saccade_faster_than_wide_average():
    truth, z, dt = noisy_step()
    k, ma = Kalman1D(process_var=50.0, measurement_var=0.01**2), MovingAverage(15)
    est_k = [k.update(v, dt) for v in z]
    est_m = [ma.update(v) for v in z]
    after = 150 + 5  # five frames after the jump
    assert abs(est_k[after] - 0.7) < abs(est_m[after] - 0.7)
