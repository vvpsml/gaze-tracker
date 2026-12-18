# gaze-tracker

Webcam eye tracking in Python that treats gaze as a sensor signal: it detects
the irises with MediaPipe, turns their position into a gaze ratio for each eye
and logs it to CSV so the signal can be measured (noise, latency, accuracy).

![tests](https://github.com/vvpsml/gaze-tracker/actions/workflows/tests.yml/badge.svg)

## Features

- Iris tracking from the webcam with MediaPipe's face landmarker
- Gaze ratio per eye and averaged, logged to CSV with timestamps
- Live smoothing: moving average or a constant-velocity Kalman filter
- Blink detection with the eye aspect ratio; blink frames are not filtered
- 9-point calibration (least-squares polynomial) and an on-screen gaze point

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -e ".[dev]"

gaze-tracker                     # live view, press q to quit
gaze-tracker --log logs/run.csv  # also record the signal
gaze-tracker --image face.jpg    # single photo
gaze-tracker --filter none       # raw signal, no smoothing (default: kalman)

gaze-tracker --calibrate cal.json --screen 1920x1080    # look at each dot
gaze-tracker --calibration cal.json --screen 1920x1080  # gaze point on screen
pytest
```

The face landmarker model (about 4 MB) downloads to `models/` on the first run.

## How it works

MediaPipe's face landmarker returns 478 points per face; 468 to 477 are the irises.
For each eye the iris center is projected onto:

- the line between the two eye corners -> horizontal ratio (0 = image left, 1 = image right)
- the line between the upper and lower lid -> vertical ratio (0 = up, 1 = down)

Looking straight ahead gives about 0.5 / 0.5. The two eyes are averaged. Each eye
alone is biased toward its outer corner, which calibration removes.

**Smoothing.** The Kalman filter tracks position and velocity of each coordinate,
so it follows fast eye movements (saccades) with less lag than a moving average
of similar smoothness. See `filters.py` and `tests/test_filters.py`.

**Blinks.** The eye aspect ratio (lid distance / corner distance) drops during a
blink. Below the threshold (0.18 by default) the frame is marked as a blink and
not fed to the filter, since the iris landmarks are guesses with the eye closed.

**Calibration.** The user looks at a 3x3 grid of dots. For each dot the median
gaze ratio is recorded, and a second-order polynomial per axis is fitted by least
squares. The RMS error on the 9 points is printed and saved with the coefficients.

## Log format

```
timestamp_s,right_h,right_v,left_h,left_v,gaze_h,gaze_v,smooth_h,smooth_v,blink
0.0951,0.4265,0.4816,0.5738,0.5061,0.5001,0.4939,0.5005,0.4937,0
```

The log can be analyzed with [meas-analyzer](https://github.com/vvpsml/meas-analyzer).

## Roadmap

- [x] 1. Iris landmarks from the webcam, gaze ratios per eye, CSV log, tests
- [x] 2. Smoothing: moving average and a Kalman filter
- [x] 3. Blink detection (eye aspect ratio) to drop invalid samples
- [x] 4. Calibration: 9 points on the screen, polynomial mapping to screen coordinates
- [x] 5. GitHub Actions running the tests
- [ ] 6. Metrics: accuracy and precision in degrees of visual angle, latency per frame
- [ ] 7. Compare filters on recorded logs with meas-analyzer
- [ ] 8. Demo video for the README
