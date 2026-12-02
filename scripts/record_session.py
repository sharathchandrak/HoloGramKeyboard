"""Record labelled tapping sessions for offline accuracy tuning.

    python record_session.py phrase            # tap a known phrase (60 s)
    python record_session.py rest              # rest fingers, NO taps (20 s)
    python record_session.py air               # tap in the air, NO paper contact (20 s)
    python record_session.py phrase 90 --text "hello world"
    python record_session.py rest 20 --seconds-countdown 5

Each run writes two files into sessions/:
    <timestamp>_<mode>.jsonl   raw MediaPipe hand landmarks for every frame
                               (image + world, handedness, capture time) plus the
                               calibration in use - everything replay needs.
    <timestamp>_<mode>.mp4     small preview video (for inspecting bad taps).

Replay and score them with:  python replay_session.py sessions/*.jsonl
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2

from hologram_keyboard import config, layout_qwerty, calibrator, tracker_rgb, app as app_main

SESSIONS_DIR = config.SESSIONS_DIR
DEFAULT_PHRASE = "the quick brown fox jumps over the lazy dog"
VIDEO_SCALE = 0.5   # preview video at half resolution (keeps encoding cheap)
WIN = "Recording Session"

INSTRUCTIONS = {
    "phrase": [
        "Tap each character of the phrase ONCE, in order, at your natural speed.",
        "Use the SPACE bar for spaces. Do NOT go back to fix mistakes.",
        "Rest your hands on the paper between taps if you like.",
    ],
    "rest": [
        "Rest all fingers on the paper. Do NOT tap anything.",
        "Shift, wiggle and re-settle your fingers naturally, like pausing while typing.",
    ],
    "air": [
        "Hover 2-5 cm ABOVE the paper and make tapping motions in the air.",
        "Never touch the paper. Vary fingers and speed.",
    ],
}
DEFAULT_SECONDS = {"phrase": 60.0, "rest": 20.0, "air": 20.0}


def _round_pts(pts, nd=5):
    return [[round(float(a), nd) for a in p] for p in pts]


def _draw_overlay(frame, lines, color=(0, 255, 255)):
    y = 30
    for text in lines:
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
        y += 26


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["phrase", "rest", "air"])
    ap.add_argument("seconds", nargs="?", type=float, default=None)
    ap.add_argument("--text", default=DEFAULT_PHRASE, help="phrase to tap (phrase mode)")
    ap.add_argument("--seconds-countdown", type=float, default=3.0)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    duration = args.seconds if args.seconds is not None else DEFAULT_SECONDS[args.mode]

    app_main._set_timer_resolution(True)
    cam = app_main.ThreadedCamera(app_main.open_camera())
    keys = layout_qwerty.build_qwerty_layout()
    cal = calibrator.HomographyCalibrator()
    tracker = tracker_rgb.RGBHandTracker(cal, keys)
    writer = None
    try:
        first = app_main._first_frame(cam)
        if first is None:
            print("[ERROR] Camera delivered no frames.")
            return
        h, w = first.shape[:2]
        if cal.matrix is None or cal.aspect_mismatch(first.shape):
            if cal.auto_calibrate(first):
                print("[OK] Auto-calibrated sub-pixel template corners from initial frame.")
            else:
                print("[ERROR] No calibration for this camera mode. Run main.py and press A or C first.")
                return
        cal.set_frame_shape(first.shape)

        os.makedirs(SESSIONS_DIR, exist_ok=True)
        stem = os.path.join(SESSIONS_DIR, f"{datetime.now():%Y%m%d_%H%M%S}_{args.mode}")
        jsonl_path, video_path = stem + ".jsonl", stem + ".mp4"
        if not args.no_video:
            vw, vh = int(w * VIDEO_SCALE), int(h * VIDEO_SCALE)
            writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (vw, vh))
            if not writer.isOpened():
                print("[WARN] Could not open video writer; continuing without preview video.")
                writer = None

        meta = {
            "type": "meta",
            "mode": args.mode,
            "phrase": args.text if args.mode == "phrase" else None,
            "duration_s": duration,
            "frame_size": [w, h],
            "calibration": cal.to_state(),
            "created": datetime.now().isoformat(timespec="seconds"),
            "video": os.path.basename(video_path) if writer is not None else None,
            "config": {k: getattr(config, k) for k in dir(config)
                       if k.isupper() and isinstance(getattr(config, k), (int, float, bool, str))},
        }

        instr = INSTRUCTIONS[args.mode]
        print(f"\n=== Recording mode: {args.mode.upper()} for {duration:.0f}s ===")
        for line in instr:
            print("  " + line)
        if args.mode == "phrase":
            print(f"  PHRASE: \"{args.text}\"")
        print("  (Q / ESC ends early)\n")

        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, min(w, 960), int(min(w, 960) * h / w))
        cv2.moveWindow(WIN, 20, 30)

        # --- Countdown (not recorded) --------------------------------------
        t_end = time.time() + args.seconds_countdown
        seq = -1
        raised = False
        while time.time() < t_end:
            seq, ret, frame, _ = cam.read_latest(seq)
            if not ret or frame is None:
                continue
            disp = frame.copy()
            cal.draw_quad_overlay(disp)
            remaining = t_end - time.time()
            _draw_overlay(disp, [f"{args.mode.upper()} - starting in {remaining:.1f}s (press A if green box drifted)"]
                          + instr
                          + ([f'PHRASE: "{args.text}"'] if args.mode == "phrase" else []))
            cv2.imshow(WIN, disp)
            if not raised:
                app_main._bring_windows_to_front([WIN])
                raised = True
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), ord("Q"), 27):
                print("[EXIT] Cancelled before recording started.")
                return
            if k in (ord("a"), ord("A")):
                if cal.auto_calibrate(frame):
                    meta["calibration"] = cal.to_state()
                    print("[OK] Auto-calibrated sub-pixel template corners.")
                else:
                    print("[WARN] Keep hands clear of the 4 red bullseyes when pressing A.")

        # --- Recording ------------------------------------------------------
        n_frames, n_hand_frames, live_taps = 0, 0, []
        t0 = time.time()
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(meta) + "\n")
            while time.time() - t0 < duration:
                seq, ret, frame, t_cap = cam.read_latest(seq)
                if not ret or frame is None:
                    continue
                observations = tracker.engine.update(
                    tracker.detect(frame, t_cap), w, h, t_cap)
                hands = tracker.last_hands
                rec = {
                    "type": "frame",
                    "i": n_frames,
                    "cam_seq": seq,
                    "t": round(t_cap, 4),
                    "hands": [
                        {
                            "handedness": hs.handedness,
                            "score": round(hs.score, 3),
                            "landmarks": _round_pts(hs.landmarks),
                            "world": _round_pts(hs.world) if hs.world is not None else None,
                        }
                        for hs in hands
                    ],
                }
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                n_frames += 1
                n_hand_frames += bool(hands)
                for o in observations:
                    if o.tapped_key is not None:
                        live_taps.append(o.tapped_key.code)

                if writer is not None:
                    writer.write(cv2.resize(frame, (int(w * VIDEO_SCALE), int(h * VIDEO_SCALE)),
                                            interpolation=cv2.INTER_AREA))
                cal.draw_quad_overlay(frame)
                for o in observations:
                    cv2.circle(frame, o.cam_xy, 6, (0, 255, 255), -1)
                remaining = duration - (time.time() - t0)
                cv2.circle(frame, (w - 30, 28), 10, (0, 0, 255), -1)
                _draw_overlay(frame, [f"REC {args.mode.upper()}  {remaining:4.1f}s left"]
                              + ([f'PHRASE: "{args.text}"'] if args.mode == "phrase" else instr[:1]),
                              color=(0, 255, 0))
                cv2.imshow(WIN, frame)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                    print("[INFO] Ended early.")
                    break

        elapsed = max(time.time() - t0, 1e-6)
        print(f"[OK] Saved {jsonl_path}")
        if writer is not None:
            print(f"[OK] Saved {video_path}")
        print(f"     {n_frames} frames ({n_frames / elapsed:.1f} fps), {n_hand_frames} with hands")
        print(f"     Current settings fired {len(live_taps)} taps: {' '.join(live_taps) if live_taps else '-'}")
    finally:
        if writer is not None:
            writer.release()
        cam.release()
        tracker.close()
        cv2.destroyAllWindows()
        app_main._set_timer_resolution(False)


if __name__ == "__main__":
    main()
