import numpy as np
import pytest

from gaze_tracker.calibration import Calibration, fit, grid_targets


def test_grid_has_nine_points_inside_screen():
    pts = grid_targets(1920, 1080)
    assert len(pts) == 9
    assert all(0 < x < 1920 and 0 < y < 1080 for x, y in pts)
    assert pts[4] == (960, 540)


def fake_gaze(targets, screen, noise=0.0, seed=0):
    """Pretend the eye ratio is a slightly nonlinear function of the screen point."""
    rng = np.random.default_rng(seed)
    out = []
    for x, y in targets:
        u, w = x / screen[0], y / screen[1]
        out.append((0.4 + 0.2 * u + 0.02 * u * u + rng.normal(0, noise),
                    0.4 + 0.15 * w + rng.normal(0, noise)))
    return out


def test_fit_recovers_mapping():
    screen = (1920, 1080)
    targets = grid_targets(*screen)
    cal = fit(fake_gaze(targets, screen), targets, screen)
    assert cal.rms_error_px < 5
    x, y = cal.to_screen(*fake_gaze([(700, 300)], screen)[0])
    assert x == pytest.approx(700, abs=15)
    assert y == pytest.approx(300, abs=15)


def test_noise_increases_error():
    screen = (1920, 1080)
    targets = grid_targets(*screen)
    clean = fit(fake_gaze(targets, screen), targets, screen)
    noisy = fit(fake_gaze(targets, screen, noise=0.01), targets, screen)
    assert noisy.rms_error_px > clean.rms_error_px


def test_save_and_load(tmp_path):
    screen = (800, 600)
    targets = grid_targets(*screen)
    cal = fit(fake_gaze(targets, screen), targets, screen)
    cal.save(tmp_path / "cal.json")
    loaded = Calibration.load(tmp_path / "cal.json")
    assert loaded.screen == screen
    assert loaded.to_screen(0.5, 0.5) == pytest.approx(cal.to_screen(0.5, 0.5))


def test_fit_needs_enough_points():
    with pytest.raises(ValueError):
        fit([(0.5, 0.5)] * 3, [(1, 1)] * 3, (10, 10))
