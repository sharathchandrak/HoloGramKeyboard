"""Headless setup validation for the Hologram Keyboard (no GUI windows).

Checks imports, the MediaPipe model + a blank-frame inference, the saved
calibration + warp, audio/HID construction, and camera availability.
Run: python scripts/validate_setup.py
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np


def main():
    print("== 1. Module imports ==")
    from hologram_keyboard import config, layout_qwerty, tap_logic, calibrator, audio_feedback, hid_output, gpu_accel  # noqa: F401
    print("[OK] hologram_keyboard core modules")
    from hologram_keyboard import tracker_rgb, app as app_main
    print("[OK] tracker_rgb (mediapipe tasks) and app")

    print("\n== 2. Hand landmarker model ==")
    model = tracker_rgb.ensure_hand_model()
    print(f"[OK] Model file: {model} ({os.path.getsize(model)} bytes)")
    keys = layout_qwerty.build_qwerty_layout()
    cal = calibrator.HomographyCalibrator()
    tracker = tracker_rgb.RGBHandTracker(cal, keys)
    print(tracker.gpu_caps.summary_line())
    print(f"[OK] HandLandmarker created (VIDEO mode, backend={tracker.gpu_caps.landmarker_backend})")
    obs = tracker.process_frame(np.zeros((720, 1280, 3), dtype=np.uint8))
    print(f"[OK] Blank-frame inference returned {len(obs)} observations")
    tracker.close()

    print("\n== 3. Calibration ==")
    print(f"[INFO] Calibrated: {cal.matrix is not None}")
    warped = None
    if cal.matrix is not None:
        cal.set_frame_shape((720, 1280, 3))
        print(f"[INFO] Matrix:\n{cal.matrix}")
        print(cal.health_report((720, 1280, 3)))
        warped = cal.warp_to_canonical(np.zeros((720, 1280, 3), dtype=np.uint8))
        print(f"[OK] warp_to_canonical -> {warped.shape}")
        print(f"[OK] Frame center maps to canonical {cal.camera_to_canonical(640.0, 360.0)}")
        # The same physical point must map identically at any camera resolution
        p_720 = cal.camera_to_canonical(640.0, 360.0)
        cal.set_frame_shape((480, 640, 3))
        p_480 = cal.camera_to_canonical(320.0, 240.0)
        err = abs(p_720[0] - p_480[0]) + abs(p_720[1] - p_480[1])
        assert err < 1e-3, f"resolution-dependent mapping: {p_720} vs {p_480}"
        print(f"[OK] Resolution-invariant mapping (error {err:.2e} px)")
        cal.set_frame_shape((720, 1280, 3))

    print("\n== 3b. HUD rendering (no windows opened) ==")
    import time as _time
    now = _time.time()
    demo_obs = [
        tracker_rgb.FingerObservation(  # in-frame, just tapped a key
            finger_uid="Left_8", cam_xy=(10, 10), canon_xy=(500.0, 200.0),
            hovered_key=keys[15], tapped_key=keys[15], vy=0.0, state_label="TAP!",
        ),
        tracker_rgb.FingerObservation(  # off-frame: parallax projection, clipped
            finger_uid="Left_12", cam_xy=(20, 20), canon_xy=(-50.0, -20.0),
            hovered_key=None, tapped_key=None, vy=900.0, state_label="STRIKING",
        ),
    ]
    hud = app_main.draw_virtual_hud(warped, keys, demo_obs, "hello", 30.0,
                                    {keys[15].code: now}, now, "DRY_RUN")
    print(f"[OK] draw_virtual_hud with tap flash + off-frame dot -> {hud.shape}")

    print("\n== 4. Audio / HID (DRY_RUN only; no OS keystrokes are sent) ==")
    audio = audio_feedback.ClickAudio()
    print(f"[INFO] Audio enabled: {audio.enabled}")
    hid = hid_output.HIDDispatcher()
    print(f"[INFO] Output mode: {hid.mode}")
    hid.send_key("q")  # DRY_RUN print only

    print("\n== 5. Camera ==")
    print("[INFO] Probing camera (can take several seconds on some systems)...")
    cap = app_main.open_camera()
    print(f"[INFO] Camera {config.CAMERA_INDEX} opened: {cap.isOpened()}")
    cap.release()
    print("\n[DONE] Setup validation complete.")


def live_check(frames=45):
    """Bounded end-to-end run on real camera frames, with NO GUI windows.

    Exercises the exact main-loop path: camera -> tracker -> warp -> HUD,
    plus DRY_RUN key dispatch if a tap happens to occur.
    """
    import time
    from hologram_keyboard import layout_qwerty, calibrator, tracker_rgb, hid_output, app as app_main

    print("\n== 6. Live pipeline (bounded, no GUI) ==")
    cap = app_main.open_camera()
    keys = layout_qwerty.build_qwerty_layout()
    cal = calibrator.HomographyCalibrator()
    if cal.matrix is None:
        print("[SKIP] No calibration on file; run main.py and calibrate first.")
        cap.release()
        return
    tracker = tracker_rgb.RGBHandTracker(cal, keys)
    hid = hid_output.HIDDispatcher()
    obs_total, taps, health_printed, processed = 0, [], False, 0
    flash = {}
    try:
        for _ in range(frames):
            ret, frame = cap.read()
            if not ret:
                continue
            processed += 1
            cal.set_frame_shape(frame.shape)
            if not health_printed:
                print(cal.health_report(frame.shape))
                health_printed = True
            now = time.time()
            observations = tracker.process_frame(frame)
            obs_total += len(observations)
            for obs in observations:
                if obs.tapped_key is not None:
                    taps.append(obs.tapped_key.code)
                    flash[obs.tapped_key.code] = now
                    hid.send_key(obs.tapped_key.code)
            warped = cal.warp_to_canonical(frame)
            app_main.draw_virtual_hud(warped, keys, observations, "", 0.0, flash, now, hid.mode)
    finally:
        cap.release()
        tracker.close()
    print(f"[OK] Processed {processed} live frames | fingertip observations: {obs_total} "
          f"| taps: {taps if taps else 'none'}")


if __name__ == "__main__":
    import sys
    main()
    if "--live" in sys.argv:
        live_check()
