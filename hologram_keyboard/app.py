import os
import ctypes
import threading
import time
import cv2
import numpy as np

from .config import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    CAMERA_USE_MJPG,
    TARGET_FPS,
    CAMERA_EXPOSURE,
    CAMERA_BRIGHTNESS,
    CAMERA_FOCUS,
    CANONICAL_WIDTH,
    CANONICAL_HEIGHT,
    TAP_FLASH_S,
)
from .tap_logic import TAP
from .layout_qwerty import build_qwerty_layout
from .calibrator import HomographyCalibrator
from .tracker_rgb import RGBHandTracker
from .audio_feedback import ClickAudio
from .hid_output import HIDDispatcher

RAW_WIN = "1. Raw Webcam Feed"
HUD_WIN = "2. Virtual Hologram Keyboard HUD"
_HUD_STATIC_CACHE = {}


def _get_static_key_overlay(keys):
    """Pre-render static key borders and labels once to avoid 60+ putText calls/frame."""
    cache_key = (id(keys), len(keys), CANONICAL_WIDTH, CANONICAL_HEIGHT)
    cached = _HUD_STATIC_CACHE.get(cache_key)
    if cached is not None:
        return cached
    fg = np.zeros((CANONICAL_HEIGHT, CANONICAL_WIDTH, 3), dtype=np.uint8)
    for k in keys:
        cv2.rectangle(fg, (k.x, k.y), (k.x + k.w, k.y + k.h), (0, 220, 255), 1)
        cv2.putText(fg, k.label, (k.x + 8, k.y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    mask_u8 = np.any(fg != 0, axis=2).astype(np.uint8) * 255
    _HUD_STATIC_CACHE.clear()
    _HUD_STATIC_CACHE[cache_key] = (fg, mask_u8)
    return fg, mask_u8


def draw_virtual_hud(
    canon_bg: np.ndarray,
    keys,
    observations,
    typed_buffer: str,
    fps: float,
    flash_times: dict,
    now: float,
    output_mode: str,
    offset: tuple = (0.0, 0.0),
    infer_ms: float = None,
    compute_badge: str = "CPU",
) -> np.ndarray:
    if canon_bg is not None:
        hud = canon_bg.copy()
    else:
        hud = np.zeros((CANONICAL_HEIGHT, CANONICAL_WIDTH, 3), dtype=np.uint8)
        cv2.putText(hud, "NO CALIBRATION - press C to calibrate", (170, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2, cv2.LINE_AA)
    overlay = hud.copy()

    hovered_codes = {obs.hovered_key.code for obs in observations if obs.hovered_key is not None}
    # Flash decays over TAP_FLASH_S instead of lasting a single (invisible) frame
    flashing_codes = {code for code, t in flash_times.items() if now - t < TAP_FLASH_S}

    for k in keys:
        if k.code in flashing_codes:
            color = (0, 255, 120)     # Bright green flash on tap
        elif k.code in hovered_codes:
            color = (255, 190, 0)     # Cyan/amber highlight on hover
        else:
            color = (40, 40, 40)
        cv2.rectangle(overlay, (k.x, k.y), (k.x + k.w, k.y + k.h), color, -1)

    fg, mask_u8 = _get_static_key_overlay(keys)
    cv2.copyTo(fg, mask_u8, hud)

    cv2.addWeighted(overlay, 0.45, hud, 0.55, 0, hud)

    # Draw fingertip markers in canonical space (clipped: a hovering fingertip
    # can legitimately project outside the keyboard due to parallax)
    for obs in observations:
        cx, cy = int(obs.canon_xy[0]), int(obs.canon_xy[1])
        inside = 0 <= cx < CANONICAL_WIDTH and 0 <= cy < CANONICAL_HEIGHT
        px = min(max(cx, 0), CANONICAL_WIDTH - 1)
        py = min(max(cy, 0), CANONICAL_HEIGHT - 1)

        if not inside:
            dot_color = (0, 0, 255)          # Red: off-keyboard projection
        elif obs.tapped_key is not None or obs.state_label == TAP:
            dot_color = (0, 255, 0)
        else:
            dot_color = (0, 140, 255)
        cv2.circle(hud, (px, py), 8 if inside else 5, dot_color, -1)

        label = f"{obs.state_label} vy:{obs.vy:.0f}"
        tx = min(px + 12, CANONICAL_WIDTH - 170)
        ty = min(max(py - 12, 44), CANONICAL_HEIGHT - 8)
        cv2.putText(hud, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    # Status Banner
    cv2.rectangle(hud, (0, 0), (CANONICAL_WIDTH, 28), (15, 23, 42), -1)
    off_str = f" | Off:({offset[0]:+.0f},{offset[1]:+.0f})" if (offset[0] or offset[1]) else ""
    inf_str = f" {compute_badge}:{infer_ms:.0f}ms" if infer_ms else f" {compute_badge}"
    status_text = (
        f"FPS:{fps:.1f}{inf_str} | {output_mode}{off_str} | "
        "[A] AutoCal  [C] ManualCal  [M] OS Mode  [IJKL] Nudge  [R] ResetOff  [Q] Quit"
    )
    cv2.putText(hud, status_text, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 230, 255), 1, cv2.LINE_AA)

    # Typed Output Preview Strip
    strip = np.full((52, CANONICAL_WIDTH, 3), 20, dtype=np.uint8)
    display_buf = typed_buffer[-65:]
    cv2.putText(strip, f"Typed: {display_buf}_", (15, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 160), 2, cv2.LINE_AA)

    return np.vstack([hud, strip])


def _lock_camera_focus(cap: cv2.VideoCapture):
    """Lock webcam focus onto the printed A4 page so a nearby laptop bezel or
    moving hands never cause continuous autofocus to blur the keyboard."""
    if CAMERA_FOCUS is None:
        return
    if cap.get(cv2.CAP_PROP_FOCUS) < 0 and cap.get(cv2.CAP_PROP_AUTOFOCUS) < 0:
        return
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    if isinstance(CAMERA_FOCUS, (int, float)):
        cap.set(cv2.CAP_PROP_FOCUS, float(CAMERA_FOCUS))
        return

    # "AUTO_LOCK": find the bright A4 paper ROI, then sweep coarse + fine focus
    frame = None
    for _ in range(5):
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
    if frame is None:
        cap.set(cv2.CAP_PROP_FOCUS, 280)
        return

    h, w = frame.shape[:2]
    gray0 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    thresh = max(75, int(np.percentile(gray0, 72)))
    _, pm = cv2.threshold(gray0, thresh, 255, cv2.THRESH_BINARY)
    nl, _, stats, _ = cv2.connectedComponentsWithStats(pm)
    rx0, ry0, rx1, ry1 = int(w * 0.2), int(h * 0.35), int(w * 0.8), int(h * 0.8)
    if nl > 1:
        best_cc = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[best_cc, cv2.CC_STAT_AREA] > 0.06 * w * h:
            bx, by, bw, bh, _ = stats[best_cc]
            rx0, ry0 = max(0, int(bx)), max(0, int(by))
            rx1, ry1 = min(w, int(bx + bw)), min(h, int(by + bh))

    def measure_foc(fv: int) -> float:
        cap.set(cv2.CAP_PROP_FOCUS, float(fv))
        last = None
        for _ in range(5):
            ok, fr = cap.read()
            if ok and fr is not None:
                last = fr
        if last is None:
            return -1.0
        roi = cv2.cvtColor(last[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size else -1.0

    best_fv, best_lap = 280, -1.0
    for fv in (200, 240, 280, 320, 360):
        lap = measure_foc(fv)
        if lap > best_lap:
            best_lap, best_fv = lap, fv
    for fv in (max(0, best_fv - 20), best_fv + 20):
        lap = measure_foc(fv)
        if lap > best_lap:
            best_lap, best_fv = lap, fv
    cap.set(cv2.CAP_PROP_FOCUS, float(best_fv))
    for _ in range(3):
        cap.read()


def open_camera() -> cv2.VideoCapture:
    # On Windows, DirectShow usually opens a webcam much faster than the
    # default Media Foundation backend, which can stall for a long time while
    # enumerating devices. Fall back to the default backend if DSHOW fails.
    backends = [cv2.CAP_DSHOW, None] if os.name == "nt" else [None]
    cap = None
    for backend in backends:
        cap = (cv2.VideoCapture(CAMERA_INDEX) if backend is None
               else cv2.VideoCapture(CAMERA_INDEX, backend))
        if cap.isOpened():
            break
        cap.release()
        cap = None
    if cap is None:
        raise RuntimeError(f"Could not open webcam at index {CAMERA_INDEX}")

    if CAMERA_USE_MJPG:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if CAMERA_EXPOSURE is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, CAMERA_EXPOSURE)
    if CAMERA_BRIGHTNESS is not None:
        cap.set(cv2.CAP_PROP_BRIGHTNESS, CAMERA_BRIGHTNESS)
    _lock_camera_focus(cap)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera {CAMERA_INDEX} opened at {actual_w}x{actual_h} "
          f"(requested {FRAME_WIDTH}x{FRAME_HEIGHT}, exposure {cap.get(cv2.CAP_PROP_EXPOSURE):.0f}, "
          f"focus {cap.get(cv2.CAP_PROP_FOCUS):.0f})")
    return cap


class ThreadedCamera:
    """Grabs webcam frames on a background thread so capture overlaps inference.

    Each frame is stamped with its capture time so velocity estimates use the
    real inter-frame interval, not "whenever inference happened to finish".
    """

    def __init__(self, cap: cv2.VideoCapture):
        self._cap = cap
        self._cond = threading.Condition()
        self._running = True
        self._seq = 0
        self._ret = False
        self._frame = None
        self._t_cap = 0.0
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while self._running:
            ret, frame = self._cap.read()
            t_cap = time.time()
            with self._cond:
                self._ret = ret
                self._frame = frame
                self._t_cap = t_cap
                self._seq += 1
                self._cond.notify_all()
            if not ret:
                time.sleep(0.01)

    def read_latest(self, last_seq: int, timeout: float = 0.25):
        """Return (seq, ret, frame_copy, capture_time) for the newest frame,
        waiting up to `timeout` if no frame newer than `last_seq` exists."""
        with self._cond:
            if self._seq == last_seq and self._running:
                self._cond.wait(timeout=timeout)
            frame = None if self._frame is None else self._frame.copy()
            return self._seq, self._ret, frame, self._t_cap

    def read(self):
        _, ret, frame, _ = self.read_latest(self._seq, timeout=0.5)
        return ret, frame

    def release(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.0)
        self._cap.release()


class TapPipeline:
    """Camera -> MediaPipe -> tap logic -> audio/keystroke, on a worker thread.

    The UI thread only renders the most recent published result, so window
    drawing, imshow and waitKey never delay tap detection, and the click /
    keystroke fires the moment a tap is confirmed instead of after the HUD
    has been drawn.
    """

    LOST_AFTER_FAILS = 60

    def __init__(self, cam: ThreadedCamera, tracker: RGBHandTracker,
                 calibrator: HomographyCalibrator, on_tap):
        self._cam = cam
        self._tracker = tracker
        self._cal = calibrator
        self._on_tap = on_tap
        self._cond = threading.Condition()
        self._work_lock = threading.Lock()
        self._result = None          # (pub_seq, frame, observations, t_cap)
        self._pub_seq = 0
        self._running = True
        self._paused = False
        self.camera_lost = False
        self.fps = 0.0               # processed frames per second (EMA)
        self.infer_ms = 0.0          # MediaPipe inference time (EMA)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        last_seq, prev_t, fails = -1, None, 0
        while self._running:
            if self._paused:
                time.sleep(0.01)
                continue
            with self._work_lock:
                if self._paused or not self._running:
                    continue
                last_seq, ret, frame, t_cap = self._cam.read_latest(last_seq)
                if not ret or frame is None:
                    fails += 1
                    if fails > self.LOST_AFTER_FAILS:
                        self.camera_lost = True
                    continue
                fails = 0
                self._cal.set_frame_shape(frame.shape)
                observations = self._tracker.process_frame(frame, timestamp=t_cap)
                for obs in observations:
                    if obs.tapped_key is not None:
                        self._on_tap(obs.tapped_key.code, t_cap)

                now = time.time()
                if prev_t is not None:
                    inst = 1.0 / max(now - prev_t, 1e-5)
                    self.fps = inst if self.fps == 0.0 else 0.9 * self.fps + 0.1 * inst
                prev_t = now
                inf = self._tracker.last_infer_ms
                self.infer_ms = inf if self.infer_ms == 0.0 else 0.9 * self.infer_ms + 0.1 * inf

                with self._cond:
                    self._pub_seq += 1
                    self._result = (self._pub_seq, frame, observations, t_cap)
                    self._cond.notify_all()

    def wait_result(self, last_pub_seq: int, timeout: float = 0.05):
        """Newest result if it is newer than last_pub_seq, else None."""
        with self._cond:
            if self._result is None or self._result[0] == last_pub_seq:
                self._cond.wait(timeout=timeout)
            if self._result is None or self._result[0] == last_pub_seq:
                return None
            return self._result

    def pause(self):
        """Block until the worker is idle (e.g. before interactive calibration)."""
        self._paused = True
        with self._work_lock:
            pass

    def resume(self):
        self._paused = False

    def stop(self):
        self._running = False
        self._paused = False
        self._thread.join(timeout=2.0)


class TypingState:
    """Typed text + key flash times, shared between worker and UI threads."""

    def __init__(self):
        self._lock = threading.Lock()
        self.buffer = ""
        self.flash_times = {}

    def apply(self, code: str, t: float):
        with self._lock:
            self.flash_times[code] = t
            if code == "backspace":
                self.buffer = self.buffer[:-1]
            elif code == "space":
                self.buffer += " "
            elif code == "enter":
                self.buffer += " | "
            elif len(code) == 1:
                self.buffer += code

    def clear(self):
        with self._lock:
            self.buffer = ""

    def snapshot(self):
        with self._lock:
            return self.buffer, dict(self.flash_times)


def _screen_size():
    if os.name == "nt":
        try:
            u32 = ctypes.windll.user32
            w, h = int(u32.GetSystemMetrics(0)), int(u32.GetSystemMetrics(1))
            if w > 0 and h > 0:
                return w, h
        except Exception:
            pass
    return 1920, 1080


def _setup_windows(frame_w: int = FRAME_WIDTH, frame_h: int = FRAME_HEIGHT):
    """Create, size, and tile both UI windows cleanly without overlapping.

    The raw window keeps the camera's aspect ratio; the full-resolution frame
    is handed to imshow and scaled by the window (no pre-downscaling).
    """
    sw, _ = _screen_size()
    aspect = frame_h / float(frame_w) if frame_w else 0.75
    cv2.namedWindow(RAW_WIN, cv2.WINDOW_NORMAL)
    cv2.namedWindow(HUD_WIN, cv2.WINDOW_NORMAL)
    if sw >= 1480:
        raw_w = 540
        cv2.resizeWindow(RAW_WIN, raw_w, int(raw_w * aspect))
        cv2.moveWindow(RAW_WIN, 10, 40)
        hud_w = min(1000, sw - raw_w - 40)
        cv2.resizeWindow(HUD_WIN, hud_w, int(hud_w * (CANONICAL_HEIGHT + 52) / CANONICAL_WIDTH))
        cv2.moveWindow(HUD_WIN, raw_w + 20, 40)
    else:
        raw_w = 480
        cv2.resizeWindow(RAW_WIN, raw_w, int(raw_w * aspect))
        cv2.moveWindow(RAW_WIN, 20, 30)
        hud_w = min(1000, sw - 40)
        cv2.resizeWindow(HUD_WIN, hud_w, int(hud_w * (CANONICAL_HEIGHT + 52) / CANONICAL_WIDTH))
        cv2.moveWindow(HUD_WIN, 20, int(raw_w * aspect) + 70)


def _bring_windows_to_front(win_names):
    """Pop OpenCV windows above the terminal/IDE once after slow model startup."""
    for name in win_names:
        try:
            cv2.setWindowProperty(name, cv2.WND_PROP_TOPMOST, 1)
        except Exception:
            pass
    cv2.waitKey(1)
    for name in win_names:
        try:
            cv2.setWindowProperty(name, cv2.WND_PROP_TOPMOST, 0)
        except Exception:
            pass
        if os.name == "nt":
            try:
                u32 = ctypes.windll.user32
                hwnd = u32.FindWindowW(None, name)
                if hwnd:
                    u32.ShowWindow(hwnd, 9)  # SW_RESTORE
                    u32.BringWindowToTop(hwnd)
            except Exception:
                pass


def _first_frame(cam: ThreadedCamera, timeout_s: float = 5.0):
    t_end = time.time() + timeout_s
    seq = -1
    while time.time() < t_end:
        seq, ret, frame, _ = cam.read_latest(seq)
        if ret and frame is not None:
            return frame
    return None


def _set_timer_resolution(enable: bool):
    """Windows' default 15.6 ms timer tick makes cv2.waitKey(1) / sleeps / condition
    waits cost ~10-15 ms each. 1 ms resolution cut waitKey(1) from 10.1 to 1.9 ms."""
    if os.name != "nt":
        return
    try:
        winmm = ctypes.windll.winmm
        (winmm.timeBeginPeriod if enable else winmm.timeEndPeriod)(1)
    except Exception:
        pass


def main():
    _set_timer_resolution(True)
    try:
        _run_app()
    finally:
        _set_timer_resolution(False)


def _run_app():
    raw_cap = open_camera()
    cam = ThreadedCamera(raw_cap)
    keys = build_qwerty_layout()
    calibrator = HomographyCalibrator()
    tracker = RGBHandTracker(calibrator, keys)
    print(tracker.gpu_caps.summary_line())
    audio = ClickAudio()
    hid = HIDDispatcher()
    typing = TypingState()

    first = _first_frame(cam)
    if first is None:
        print("[ERROR] Camera delivered no frames; exiting.")
        cam.release()
        tracker.close()
        return
    frame_h, frame_w = first.shape[:2]

    need_calib = calibrator.matrix is None
    if not need_calib and calibrator.aspect_mismatch(first.shape):
        print(f"[INFO] Saved calibration is for {calibrator.calib_size[0]}x{calibrator.calib_size[1]}; "
              f"camera now delivers {frame_w}x{frame_h}. Recalibration required.")
        need_calib = True
    if need_calib:
        print("[INFO] Launching 4-corner calibration...")
        if not calibrator.run_interactive_calibration(cam):
            print("[EXIT] Calibration cancelled.")
            cam.release()
            tracker.close()
            cv2.destroyAllWindows()
            return
    else:
        print("[INFO] Using saved calibration. Press C in the HUD window to recalibrate.")

    def on_tap(code: str, t: float):
        # Runs on the worker thread: feedback is immediate.
        audio.play_click()
        hid.send_key(code)
        typing.apply(code, t)

    pipeline = TapPipeline(cam, tracker, calibrator, on_tap)
    _setup_windows(frame_w, frame_h)
    windows_raised = False
    health_reported = False
    last_pub = -1

    try:
        while True:
            if pipeline.camera_lost:
                print("[ERROR] Lost camera feed; exiting.")
                break
            result = pipeline.wait_result(last_pub, timeout=0.05)
            if result is not None:
                last_pub, frame, observations, t_cap = result
                if not health_reported:
                    print(calibrator.health_report(frame.shape))
                    health_reported = True

                typed_buffer, flash_times = typing.snapshot()
                warped = calibrator.warp_to_canonical(frame, use_umat=tracker.gpu_caps.use_umat_warp)
                calibrator.draw_quad_overlay(frame)
                for obs in observations:
                    cv2.circle(frame, obs.cam_xy, 6, (0, 255, 255), -1)

                hud_view = draw_virtual_hud(
                    warped, keys, observations, typed_buffer, pipeline.fps, flash_times,
                    time.time(), hid.mode,
                    offset=(calibrator.offset_x, calibrator.offset_y),
                    infer_ms=pipeline.infer_ms,
                    compute_badge=tracker.gpu_caps.hud_badge,
                )
                cv2.imshow(RAW_WIN, frame)
                cv2.imshow(HUD_WIN, hud_view)
                if not windows_raised:
                    _bring_windows_to_front([RAW_WIN, HUD_WIN])
                    windows_raised = True

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if windows_raised and (
                cv2.getWindowProperty(RAW_WIN, cv2.WND_PROP_VISIBLE) < 1
                or cv2.getWindowProperty(HUD_WIN, cv2.WND_PROP_VISIBLE) < 1
            ):
                break
            elif key in (ord("a"), ord("A")):
                pipeline.pause()
                try:
                    _, ok_f, raw_f, _ = cam.read_latest(-1)
                    if ok_f and raw_f is not None and calibrator.auto_calibrate(raw_f):
                        print("[OK] Auto-calibrated sub-pixel template corners.")
                        health_reported = False
                    else:
                        print("[WARN] Auto-calibration needs all 4 red bullseyes unobstructed.")
                finally:
                    pipeline.resume()
            elif key in (ord("c"), ord("C")):
                pipeline.pause()
                try:
                    if calibrator.run_interactive_calibration(cam):
                        health_reported = False
                finally:
                    pipeline.resume()
            elif key in (ord("m"), ord("M")):
                hid.toggle_mode()
            elif key in (ord("i"), ord("I")):
                calibrator.nudge_offset(0.0, -3.0)
            elif key in (ord("k"), ord("K")):
                calibrator.nudge_offset(0.0, 3.0)
            elif key in (ord("j"), ord("J")):
                calibrator.nudge_offset(-3.0, 0.0)
            elif key in (ord("l"), ord("L")):
                calibrator.nudge_offset(3.0, 0.0)
            elif key in (ord("r"), ord("R")):
                calibrator.reset_offset()
            elif key == 8:  # Clear buffer
                typing.clear()
    finally:
        pipeline.stop()
        cam.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()