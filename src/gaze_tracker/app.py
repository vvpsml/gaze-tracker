"""Run the tracker on the webcam (or on a photo) and log gaze to CSV.

    gaze-tracker                      # webcam 0, live view, press q to quit
    gaze-tracker --log logs/run.csv   # also record a CSV log
    gaze-tracker --image face.jpg     # single photo, prints the ratios
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import mediapipe as mp

from .gaze import LEFT_EYE, RIGHT_EYE, GazeSample, gaze_from_points
from .model import create_landmarker, landmarks_to_pixels

CSV_HEADER = ["timestamp_s", "right_h", "right_v", "left_h", "left_v", "gaze_h", "gaze_v"]


def process(landmarker, frame_bgr, timestamp_ms: int | None):
    """Landmarks (pixels) and gaze for one frame, or (None, None) without a face."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    if timestamp_ms is None:
        result = landmarker.detect(image)
    else:
        result = landmarker.detect_for_video(image, timestamp_ms)
    h, w = frame_bgr.shape[:2]
    points = landmarks_to_pixels(result, w, h)
    if points is None:
        return None, None
    return points, gaze_from_points(points)


def draw(frame, points, gaze: GazeSample | None) -> None:
    if points is None:
        cv2.putText(frame, "no face", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return
    for eye in (RIGHT_EYE, LEFT_EYE):
        for i in eye[:4]:
            cv2.circle(frame, tuple(points[i].astype(int)), 2, (0, 255, 0), -1)
        cv2.circle(frame, tuple(points[eye[4]].astype(int)), 3, (0, 0, 255), -1)
    text = f"h={gaze.horizontal:.2f}  v={gaze.vertical:.2f}"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)


def row(t: float, g: GazeSample) -> list[str]:
    values = [t, g.right.horizontal, g.right.vertical, g.left.horizontal, g.left.vertical,
              g.horizontal, g.vertical]
    return [f"{v:.4f}" for v in values]


def run_image(path: str) -> int:
    frame = cv2.imread(path)
    if frame is None:
        print(f"error: cannot read {path}")
        return 1
    with create_landmarker(video=False) as landmarker:
        points, gaze = process(landmarker, frame, None)
    if gaze is None:
        print("no face found")
        return 1
    print(f"right eye: h={gaze.right.horizontal:.3f} v={gaze.right.vertical:.3f}")
    print(f"left eye:  h={gaze.left.horizontal:.3f} v={gaze.left.vertical:.3f}")
    print(f"gaze:      h={gaze.horizontal:.3f} v={gaze.vertical:.3f}")
    return 0


def run_camera(camera: int, log_path: str | None) -> int:
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"error: cannot open camera {camera}")
        return 1

    log_file = writer = None
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "w", newline="")
        writer = csv.writer(log_file)
        writer.writerow(CSV_HEADER)

    start = time.monotonic()
    try:
        with create_landmarker(video=True) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = time.monotonic() - start
                points, gaze = process(landmarker, frame, int(t * 1000))
                if writer and gaze:
                    writer.writerow(row(t, gaze))
                draw(frame, points, gaze)
                cv2.imshow("gaze-tracker (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if log_file:
            log_file.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Webcam eye tracking with gaze logging.")
    p.add_argument("--camera", type=int, default=0, help="camera index")
    p.add_argument("--log", help="write gaze samples to this CSV")
    p.add_argument("--image", help="analyze a single photo instead of the webcam")
    a = p.parse_args(argv)
    return run_image(a.image) if a.image else run_camera(a.camera, a.log)


if __name__ == "__main__":
    raise SystemExit(main())
