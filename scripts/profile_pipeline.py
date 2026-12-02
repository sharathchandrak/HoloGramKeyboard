"""Performance breakdown for the Hologram Keyboard: camera read vs inference.

    python profile_pipeline.py

Measures frame delivery rate at several resolutions / formats, and MediaPipe
inference cost separately, so we know what limits the pipeline to ~3 fps.
"""
import os
import platform
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2

from hologram_keyboard import layout_qwerty, calibrator, tracker_rgb, app as app_main


def bench_camera(cap, n=20):
    for _ in range(5):
        cap.read()
    t0 = time.time()
    ok = 0
    for _ in range(n):
        ret, _ = cap.read()
        if ret:
            ok += 1
    per = (time.time() - t0) / n
    return ok, per


def bench_inference(tracker, frame, n=15):
    for _ in range(3):
        tracker.process_frame(frame)
    t0 = time.time()
    for _ in range(n):
        tracker.process_frame(frame)
    return (time.time() - t0) / n


def main():
    print("CPU:", platform.processor())
    print("Arch:", platform.machine(), "| Python:", platform.python_version())
    try:
        import psutil
        print(f"Cores: {psutil.cpu_count(logical=False)} physical / "
              f"{psutil.cpu_count()} logical | current CPU load: {psutil.cpu_percent(interval=1)}%")
    except ImportError:
        print("(psutil not installed - skipping CPU load)")

    cap = app_main.open_camera()
    for (w, h) in [(1280, 720), (640, 480), (640, 360)]:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, per = bench_camera(cap)
        print(f"[CAMERA] {aw}x{ah}: {per * 1000:.0f} ms/frame "
              f"({1.0 / max(per, 1e-6):.1f} fps), ok {ok}/20")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, per = bench_camera(cap)
    print(f"[CAMERA MJPG] {aw}x{ah}: {per * 1000:.0f} ms/frame "
          f"({1.0 / max(per, 1e-6):.1f} fps), ok {ok}/20")

    ret, frame = cap.read()
    cal = calibrator.HomographyCalibrator()
    keys = layout_qwerty.build_qwerty_layout()
    tracker = tracker_rgb.RGBHandTracker(cal, keys)
    print("[INFO] Inference timing below uses the live desk frame "
          "(palm detection only if no hand is visible; with a hand it costs more).")
    for (w, h) in [(1280, 720), (640, 480), (640, 360)]:
        per = bench_inference(tracker, cv2.resize(frame, (w, h)))
        print(f"[INFERENCE] {w}x{h}: {per * 1000:.0f} ms/frame "
              f"({1.0 / max(per, 1e-6):.1f} fps)")
    tracker.close()
    cap.release()
    print("[DONE]")


if __name__ == "__main__":
    main()
