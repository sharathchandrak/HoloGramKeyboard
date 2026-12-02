"""Clean camera/inference benchmark: ONE fresh camera open per configuration,
no mid-stream reconfiguration (DirectShow tends to stall on that).

    python profile_camera.py
"""
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np

from hologram_keyboard import layout_qwerty, calibrator, tracker_rgb, app as app_main

FRAME_DUMP = os.path.join(os.environ["TEMP"], "holo_bench_frame.jpg")


def bench_config(label, use_mjpg, width, height, n=25):
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[{label}] camera failed to open")
        return
    if use_mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    t0 = time.time()
    ok, last = 0, None
    for _ in range(n):
        ret, frame = cap.read()
        if ret:
            ok += 1
            last = frame
    dt = time.time() - t0
    per = dt / n
    print(f"[{label}] actual {aw}x{ah}: {per * 1000:.0f} ms/frame "
          f"({1.0 / max(per, 1e-6):.1f} fps) | {ok}/{n} frames in {dt:.1f}s", flush=True)
    if last is not None:
        cv2.imwrite(FRAME_DUMP, last)
    cap.release()


def main():
    bench_config("default 1280x720", False, 1280, 720)
    bench_config("MJPG 1280x720", True, 1280, 720)
    bench_config("MJPG 640x480", True, 640, 480)
    bench_config("MJPG 640x360", True, 640, 360)

    print("\n-- Offline inference cost (no camera) --", flush=True)
    frame = cv2.imread(FRAME_DUMP)
    if frame is None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cal = calibrator.HomographyCalibrator()
    keys = layout_qwerty.build_qwerty_layout()
    tracker = tracker_rgb.RGBHandTracker(cal, keys)
    for (w, h) in [(1280, 720), (640, 480), (640, 360)]:
        f = cv2.resize(frame, (w, h))
        for _ in range(3):
            tracker.process_frame(f)
        t0 = time.time()
        for _ in range(15):
            tracker.process_frame(f)
        per = (time.time() - t0) / 15
        print(f"[INFERENCE] {w}x{h}: {per * 1000:.0f} ms/frame "
              f"({1.0 / max(per, 1e-6):.1f} fps)", flush=True)
    tracker.close()
    print("[DONE]")


if __name__ == "__main__":
    main()
