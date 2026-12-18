# gaze-tracker

Webcam eye tracking in Python that treats gaze as a sensor signal: it detects
the irises with MediaPipe, turns their position into a gaze ratio for each eye
and logs it to CSV so the signal can be measured (noise, latency, accuracy).

## Status

Milestone 1 of the roadmap below: live iris tracking, gaze ratios and CSV logging.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -e ".[dev]"

gaze-tracker                     # live view, press q to quit
gaze-tracker --log logs/run.csv  # also record the signal
gaze-tracker --image face.jpg    # single photo
pytest
```

The face landmarker model (about 4 MB) downloads to `models/` on the first run.

## How it works

MediaPipe's face landmarker returns 478 points per face; 468 to 477 are the irises.
For each eye the iris center is projected onto:

- the line between the two eye corners -> horizontal ratio (0 = image left, 1 = image right)
- the line between the upper and lower lid -> vertical ratio (0 = up, 1 = down)

Looking straight ahead gives about 0.5 / 0.5. The two eyes are averaged. Each eye
alone is biased toward its outer corner, which the calibration step will remove.

## Log format

```
timestamp_s,right_h,right_v,left_h,left_v,gaze_h,gaze_v
0.0333,0.4246,0.4819,0.5761,0.5047,0.5003,0.4933
```

The log can be analyzed with [meas-analyzer](https://github.com/vvpsml/meas-analyzer).

## Roadmap

- [x] 1. Iris landmarks from the webcam, gaze ratios per eye, CSV log, tests
- [ ] 2. Smoothing: moving average and a Kalman filter, compared on recorded logs
- [ ] 3. Calibration: look at 9 points on the screen, fit a mapping to screen coordinates
- [ ] 4. Metrics: accuracy and precision in degrees, latency per frame
- [ ] 5. Blink detection (eye aspect ratio) to drop invalid samples
- [ ] 6. Demo: gaze cursor on screen, short video for the README
