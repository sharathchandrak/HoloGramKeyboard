"""Live tap diagnostic for the Hologram Keyboard (no GUI windows).

    python scripts/diagnose_tap.py            # 30 second session
    python scripts/diagnose_tap.py 15         # custom duration in seconds

While it runs, hold your hand over the printout and tap 5-10 keys exactly the
way you normally would. Every fingertip state transition is traced with its
signals. At the end a SUMMARY block is printed - paste it back if taps still
misbehave; it pinpoints which stage of the tap pipeline is failing.
"""
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from hologram_keyboard import config, layout_qwerty, calibrator, tracker_rgb, hid_output, app as app_main
from hologram_keyboard.tap_logic import STRIKING, CONFIRMING


def main(duration_s: float):
    print(__doc__)
    cap = app_main.open_camera()
    keys = layout_qwerty.build_qwerty_layout()
    cal = calibrator.HomographyCalibrator()
    if cal.matrix is None:
        print("[ERROR] No calibration found. Run main.py and calibrate first.")
        cap.release()
        return
    tracker = tracker_rgb.RGBHandTracker(cal, keys)
    hid = hid_output.HIDDispatcher()
    print(f"[CONFIG] USE_DEPTH_GATE={config.USE_DEPTH_GATE} "
          f"DEPTH_AWAY_RATE={config.DEPTH_AWAY_RATE} m/s | "
          f"TAP_VEL={config.TAP_VEL_PX_S} ARM_DRIFT={config.ARM_DRIFT_PX_S} "
          f"STOP_VEL={config.STOP_VEL_PX_S} STOP_DRIFT={config.STOP_DRIFT_PX_S} "
          f"CONFIRM_FRAMES={config.CONFIRM_FRAMES}")
    print(f"[INFO] Session runs for {duration_s:.0f}s. TAP KEYS NOW (Ctrl+C to end early).\n")

    t0 = time.time()
    stats = dict(frames=0, hand_frames=0, strikes=0, confirms=0, taps=[],
                 max_vx=0.0, max_vy=0.0, max_z=0.0, min_z=0.0)
    infer_by_hands = {0: [], 1: [], 2: []}
    rest_z = []          # |z-rate| samples while HOVERing (depth noise floor)
    strike_to_tap = []   # ms from STRIKING to TAP per finger
    strike_start = {}
    prev_states = {}
    health_printed = False
    try:
        while time.time() - t0 < duration_s:
            ret, frame = cap.read()
            t_cap = time.time()
            if not ret:
                continue
            cal.set_frame_shape(frame.shape)
            if not health_printed:
                print(cal.health_report(frame.shape))
                health_printed = True
            now = t_cap
            observations = tracker.process_frame(frame, timestamp=t_cap)
            infer_by_hands.setdefault(min(tracker.last_num_hands, 2), []).append(tracker.last_infer_ms)
            stats["frames"] += 1
            if observations:
                stats["hand_frames"] += 1
            for o in observations:
                stats["max_vx"] = max(stats["max_vx"], abs(o.vx))
                stats["max_vy"] = max(stats["max_vy"], abs(o.vy))
                stats["max_z"] = max(stats["max_z"], o.z_rate)
                stats["min_z"] = min(stats["min_z"], o.z_rate)
                if o.state_label == "HOVER":
                    rest_z.append(abs(o.z_rate))
                if o.state_label != prev_states.get(o.finger_uid):
                    if o.state_label == STRIKING:
                        stats["strikes"] += 1
                        strike_start[o.finger_uid] = now
                    if o.state_label == CONFIRMING:
                        stats["confirms"] += 1
                    print(f"[{now - t0:6.2f}s] {o.finger_uid}: "
                          f"{prev_states.get(o.finger_uid)} -> {o.state_label} | "
                          f"vx={o.vx:8.0f} vy={o.vy:8.0f} z={o.z_rate:+.3f}m/s "
                          f"@({o.canon_xy[0]:.0f},{o.canon_xy[1]:.0f})")
                    prev_states[o.finger_uid] = o.state_label
                if o.tapped_key is not None:
                    stats["taps"].append(o.tapped_key.code)
                    if o.finger_uid in strike_start:
                        strike_to_tap.append((now - strike_start.pop(o.finger_uid)) * 1000)
                    hid.send_key(o.tapped_key.code)
    except KeyboardInterrupt:
        print("\n[INFO] Session ended early.")
    finally:
        cap.release()
        tracker.close()

    def _avg(xs):
        return sum(xs) / len(xs) if xs else 0.0

    elapsed = max(time.time() - t0, 1e-6)
    print("\n================ SUMMARY (paste this for help) ================")
    print(f"Frames processed: {stats['frames']} ({stats['frames'] / elapsed:.1f} fps) "
          f"| with hands: {stats['hand_frames']}")
    for n in (0, 1, 2):
        xs = infer_by_hands.get(n, [])
        if xs:
            print(f"Inference with {n} hand(s): avg {_avg(xs):.1f} ms, max {max(xs):.1f} ms "
                  f"over {len(xs)} frames")
    print(f"World landmarks available: {tracker.world_landmarks_available}")
    print(f"Strikes armed: {stats['strikes']} | Impact-confirm entered: {stats['confirms']} "
          f"| Taps fired: {len(stats['taps'])} {stats['taps']}")
    if strike_to_tap:
        print(f"Strike->tap latency: avg {_avg(strike_to_tap):.0f} ms, max {max(strike_to_tap):.0f} ms")
    if rest_z:
        rs = sorted(rest_z)
        print(f"Resting |z-rate|: median {rs[len(rs) // 2]:.3f}, p90 {rs[int(len(rs) * 0.9)]:.3f} m/s "
              f"(arming threshold >= {config.DEPTH_AWAY_RATE} m/s)")
    print(f"Max |vx|: {stats['max_vx']:.0f} px/s | Max |vy|: {stats['max_vy']:.0f} px/s")
    print(f"z-rate range: {stats['min_z']:+.3f} .. {stats['max_z']:+.3f} m/s")
    if stats["frames"] == 0:
        print("-> No frames read. Check the camera.")
    elif stats["hand_frames"] == 0:
        print("-> No hands detected. Improve lighting / hand visibility in frame.")
    elif stats["taps"]:
        print("-> Taps fired. Pipeline is working.")
    elif stats["confirms"] > 0:
        print("-> Armed and stopped, but no tap: landing between keys or sliding off. "
              "Aim at key centers and stay still ~0.1s.")
    elif stats["strikes"] > 0:
        print("-> Armed but never reached a clean stop on a key: rest the finger on "
              "the paper ~0.1s; if you peck very fast, lower CONFIRM_FRAMES to 1.")
    elif not tracker.world_landmarks_available:
        print("-> No strikes armed AND no world landmarks: depth gate cannot work on "
              "this build. Needs a different arming signal.")
    else:
        print("-> No strikes armed. Compare the signals above with the config: "
              f"need z-rate >= {config.DEPTH_AWAY_RATE} m/s or "
              f"vy >= {config.TAP_VEL_PX_S} px/s with |vx| <= {config.ARM_DRIFT_PX_S}.")
    print("=============================================================")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 30.0)
