import math
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from .config import (
    GPU_BACKEND,
    HAND_MODEL_FILE,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    DETECTION_BORDER_PAD,
    FINGERTIP_IDS,
    STALE_AFTER_S,
    MIN_FRAME_DT_S,
    ONE_EURO_MIN_CUTOFF_XY,
    ONE_EURO_BETA_XY,
)
from .gpu_accel import create_hand_landmarker_with_fallback, get_gpu_capabilities
from . import tap_logic
from .tap_logic import FingerState, update_tap_state, HOVER, CONFIRMING, TAP, COOLDOWN
from .calibrator import HomographyCalibrator
from .layout_qwerty import KeyDef, find_key_at


class OneEuroFilter:
    """Adaptive low-pass filter: suppresses jitter at rest without lagging fast strikes."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, x: float, t: float, stale_after: float) -> float:
        if self._t_prev is None or self._x_prev is None or (t - self._t_prev) > stale_after:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x
        dt = t - self._t_prev
        if dt < MIN_FRAME_DT_S:
            return self._x_prev
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = HAND_MODEL_FILE


def ensure_hand_model() -> str:
    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        print("[INFO] Downloading MediaPipe hand_landmarker.task model (~7.5 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[OK] Model downloaded:", MODEL_PATH)
    return MODEL_PATH


@dataclass
class FingerObservation:
    finger_uid: str
    cam_xy: Tuple[int, int]
    canon_xy: Tuple[float, float]    # smoothed, for display
    hovered_key: Optional[KeyDef]
    tapped_key: Optional[KeyDef]
    vy: float
    state_label: str
    vx: float = 0.0                  # canonical px/s (diagnostics)
    z_rate: float = 0.0              # world-landmark z rate, m/s (diagnostics)
    world_z: Optional[float] = None  # raw world landmark z, meters (diagnostics)
    raw_canon_xy: Optional[Tuple[float, float]] = None  # unfiltered (tap logic input)


@dataclass
class HandSample:
    """One detected hand in one frame, independent of MediaPipe types.

    landmarks: 21 (x, y, z) image landmarks, x/y normalized to [0, 1].
    world: 21 (x, y, z) world landmarks in meters (hand-center origin), or None.
    This is exactly what record_session.py stores, so replays feed the
    TapEngine the same data the live tracker does.
    """
    handedness: str
    landmarks: List[Tuple[float, float, float]]
    world: Optional[List[Tuple[float, float, float]]] = None
    score: float = 1.0


def hands_from_results(results) -> List[HandSample]:
    """Convert a MediaPipe HandLandmarkerResult into HandSamples."""
    hands: List[HandSample] = []
    if not results.hand_landmarks:
        return hands
    world = getattr(results, "hand_world_landmarks", None) or []
    for i, lms in enumerate(results.hand_landmarks):
        handedness, score = f"Hand{i}", 1.0
        if results.handedness and i < len(results.handedness) and results.handedness[i]:
            handedness = results.handedness[i][0].category_name
            score = float(results.handedness[i][0].score)
        wl = None
        if i < len(world):
            wl = [(p.x, p.y, p.z) for p in world[i]]
        hands.append(HandSample(handedness, [(p.x, p.y, p.z) for p in lms], wl, score))
    return hands


_MCP_BY_TIP = {4: 2, 8: 5, 12: 9, 16: 13, 20: 17}
_MODIFIER_CODES = {"shift", "ctrl", "alt", "cmd", "fn", "caps_lock", "tab"}


class TapEngine:
    """Per-frame "hand landmarks -> canonical fingertips -> tap logic" step.

    Shared by the live RGBHandTracker and the offline replay tool, so tuning
    results from recordings carry over to live use unchanged.
    """

    def __init__(self, calibrator: HomographyCalibrator, keys: List[KeyDef]):
        self.calibrator = calibrator
        self.keys = keys
        self._key_by_code: Dict[str, KeyDef] = {k.code: k for k in keys}
        self.finger_states: Dict[str, FingerState] = {}
        self._display_filters: Dict[str, Tuple[OneEuroFilter, OneEuroFilter]] = {}
        self._hand_slots: Dict[int, Tuple[float, float, float]] = {}
        self._tip_slots: Dict[int, Dict[int, Tuple[float, float, float]]] = {0: {}, 1: {}}
        self._ps_hist: Dict[int, List[Tuple[float, float]]] = {0: [], 1: []}
        self._pending_burst: Dict[int, List[Tuple[float, float, float, str, str, FingerState]]] = {}
        self._hand_last_tap: Dict[int, float] = {0: float("-inf"), 1: float("-inf")}
        self._last_t: Optional[float] = None
        self._dt_ema = 1.0 / 30.0  # measured frame interval, smoothed
        self.world_landmarks_available = False

    @staticmethod
    def _palm_scale_px(lms: List[Tuple[float, float, float]], w: float, h: float) -> float:
        w_mcp = math.hypot((lms[5][0] - lms[17][0]) * w, (lms[5][1] - lms[17][1]) * h)
        l_palm = math.hypot((lms[0][0] - lms[9][0]) * w, (lms[0][1] - lms[9][1]) * h) * 0.75
        return max(w_mcp, l_palm)

    def _assign_spatial_slots(self, hands: List[HandSample], w: float, h: float,
                              now: float) -> List[Tuple[str, float, HandSample]]:
        """Assign articulated hands to persistent spatial slots (H0, H1) by palm
        center so MediaPipe Left/Right label swaps never teleport or collide hands.
        Synthetic test fixtures (palm_scale == 0) fall back to hand.handedness."""
        real_centers = []
        out: List[Tuple[str, float, HandSample]] = []
        min_ps = tap_logic.MIN_PALM_SCALE_PX * (w / 960.0)
        for hand in hands:
            lms = hand.landmarks
            ps = self._palm_scale_px(lms, w, h)
            if ps <= 1.0:
                # Synthetic test fixture (e.g. test_replay.py parked landmarks)
                out.append((hand.handedness, 0.0, hand))
                continue
            if ps < min_ps or hand.score < tap_logic.MIN_HAND_SCORE:
                continue
            tips = [(lms[i][0] * w, lms[i][1] * h) for i in (8, 12, 16, 20)]
            spread = max(
                math.hypot(a[0] - b[0], a[1] - b[1])
                for i, a in enumerate(tips) for b in tips[i + 1:]
            )
            if spread < tap_logic.MIN_TIP_SPREAD_RATIO * ps:
                continue
            cx = sum(lms[i][0] for i in (0, 5, 9, 13, 17)) / 5.0
            cy = sum(lms[i][1] for i in (0, 5, 9, 13, 17)) / 5.0
            real_centers.append((cx, cy, ps, hand))

        used, pairs, assigned = set(), [], {}
        for idx, (cx, cy, ps, _) in enumerate(real_centers):
            for sid, (px, py, pt) in self._hand_slots.items():
                if (now - pt) <= 0.35:
                    d = math.hypot(cx - px, cy - py)
                    if d < 0.22:
                        pairs.append((d, idx, sid))
        pairs.sort()
        for _, idx, sid in pairs:
            if idx not in assigned and sid not in used:
                assigned[idx] = sid
                used.add(sid)
        for idx, (cx, cy, ps, hand) in enumerate(real_centers):
            if idx not in assigned:
                canon_pt = self.calibrator.camera_to_canonical(cx * w, cy * h)
                if canon_pt is not None:
                    pref = 0 if canon_pt[0] < 500.0 else 1
                else:
                    pref = 0 if cx < 0.5 else 1
                sid = pref if pref not in used else (1 - pref)
                assigned[idx] = sid
                used.add(sid)
            sid = assigned[idx]
            self._hand_slots[sid] = (cx, cy, now)
            out.append((f"H{sid}", ps, hand))
        return out

    def _pop_mature_bursts(self, now: float, force: bool = False) -> List[Tuple[int, str, KeyDef]]:
        """Resolve any 2-frame per-hand tap burst whose consolidation window elapsed."""
        emitted: List[Tuple[int, str, KeyDef]] = []
        hold_s = tap_logic.HAND_CONSOLIDATE_S
        for sid in list(self._pending_burst.keys()):
            evs = self._pending_burst[sid]
            t_start = evs[0][0]
            if force or (now - t_start) >= hold_s:
                if (t_start - self._hand_last_tap.get(sid, float("-inf"))) >= tap_logic.HAND_COOLDOWN_S:
                    max_rch = max(e[2] for e in evs)
                    # Veto retracted thumb/palm digits when an extended finger struck in the same burst
                    filtered = [e for e in evs if e[2] >= max_rch - 0.24]
                    best = max(filtered, key=lambda e: e[1])
                    _, _, _, win_uid, win_code, win_fstate = best
                    kd = self._key_by_code.get(win_code)
                    if kd is not None:
                        self._hand_last_tap[sid] = t_start
                        win_fstate.last_tap_time = t_start
                        emitted.append((sid, win_uid, kd))
                del self._pending_burst[sid]
        return emitted

    def flush(self) -> List[FingerObservation]:
        """Flush any buffered burst taps at end-of-stream (used by offline replay)."""
        now = (self._last_t or 0.0) + 1.0
        out: List[FingerObservation] = []
        for _, win_uid, kd in self._pop_mature_bursts(now, force=True):
            cx, cy = kd.x + kd.w * 0.5, kd.y + kd.h * 0.5
            out.append(FingerObservation(
                finger_uid=win_uid, cam_xy=(0, 0), canon_xy=(cx, cy),
                hovered_key=kd, tapped_key=kd, vy=0.0, state_label=TAP,
                raw_canon_xy=(cx, cy),
            ))
        return out

    def update(self, hands: List[HandSample], frame_w: int, frame_h: int,
               now: float) -> List[FingerObservation]:
        # Adapt the motion-history timeout to the ACTUAL frame rate: a slow
        # camera (e.g. 3 fps) must not look like a tracking dropout every frame.
        if self._last_t is not None:
            inst = now - self._last_t
            if 0.001 < inst < 2.0:
                self._dt_ema = 0.85 * self._dt_ema + 0.15 * inst
        self._last_t = now
        stale_after = min(0.6, max(STALE_AFTER_S, 2.5 * self._dt_ema))

        observations: List[FingerObservation] = []
        pending_taps: Dict[str, List[Tuple[float, int, FingerState]]] = {}
        obs_by_uid: Dict[str, int] = {}

        for slot_tag, ps_raw, hand in self._assign_spatial_slots(hands, float(frame_w), float(frame_h), now):
            if hand.world is not None:
                self.world_landmarks_available = True
            lms = hand.landmarks
            is_real = ps_raw > 1.0
            use_spatial_tips = is_real and hand.world is not None and slot_tag in ("H0", "H1")
            ps = ps_raw
            hover_blocked = False
            pu = pv = 0.0
            med_flen = 0.0

            if is_real:
                flens = [
                    math.hypot((lms[ti][0] - lms[mi][0]) * frame_w,
                               (lms[ti][1] - lms[mi][1]) * frame_h)
                    for ti, mi in ((8, 5), (12, 9), (16, 13), (20, 17))
                ]
                med_flen = sorted(flens)[1]
                pu = sum(lms[i][0] for i in (0, 5, 9, 13, 17)) / 5.0 * frame_w
                pv = sum(lms[i][1] for i in (0, 5, 9, 13, 17)) / 5.0 * frame_h

            if use_spatial_tips:
                sid = int(slot_tag[1])
                hist = [x for x in self._ps_hist[sid] if (now - x[0]) <= 0.35]
                if hist and ps_raw < 0.52 * max(x[1] for x in hist):
                    continue
                hist.append((now, ps_raw))
                self._ps_hist[sid] = hist[-12:]
                ps = max(ps_raw, 0.85 * max(x[1] for x in hist))
                if self.calibrator._cam_cz_mm > 0.0:
                    dx_s = self.calibrator.local_px_per_cpx(pu, pv)
                    if dx_s > 1e-4 and (ps_raw / dx_s) > tap_logic.MAX_SURFACE_PALM_CPX:
                        hover_blocked = True

            hand_in_cd = (
                is_real
                and slot_tag in ("H0", "H1")
                and (now - self._hand_last_tap.get(int(slot_tag[1]), float("-inf"))) < tap_logic.HAND_COOLDOWN_S
            )

            # Extract valid fingertips and assign persistent spatial fingertip IDs when real
            tip_entries = []  # (uid, tip_id, cam_u, cam_v, mv, is_valid)
            raw_valid = []
            for tip_id in FINGERTIP_IDS:
                cam_u = lms[tip_id][0] * frame_w
                cam_v = lms[tip_id][1] * frame_h
                mv = lms[_MCP_BY_TIP[tip_id]][1] * frame_h if is_real else 0.0
                if is_real:
                    mu = lms[_MCP_BY_TIP[tip_id]][0] * frame_w
                    flen = math.hypot(cam_u - mu, cam_v - mv)
                    if tip_id != 4 and (flen > tap_logic.MAX_FINGER_STRETCH_MULT * med_flen
                                        or flen > 1.85 * ps):
                        if not use_spatial_tips:
                            uid_skip = f"{slot_tag}_{tip_id}"
                            if uid_skip in self.finger_states:
                                self.finger_states[uid_skip].armed_for_strike = False
                        continue
                raw_valid.append((tip_id, cam_u, cam_v, mv))

            if use_spatial_tips:
                sid = int(slot_tag[1])
                active = {tid_k: v for tid_k, v in self._tip_slots[sid].items() if (now - v[2]) <= 0.16}
                pairs = []
                for r_idx, (_, cu, cv_px, _) in enumerate(raw_valid):
                    for tr_id, (pu_t, pv_t, _) in active.items():
                        d = math.hypot(cu - pu_t, cv_px - pv_t)
                        if d <= 0.42 * ps:
                            pairs.append((d, r_idx, tr_id))
                pairs.sort()
                r_to_tr, used_tr = {}, set()
                for _, r_idx, tr_id in pairs:
                    if r_idx not in r_to_tr and tr_id not in used_tr:
                        r_to_tr[r_idx] = tr_id
                        used_tr.add(tr_id)
                next_id = max(self._tip_slots[sid].keys(), default=-1) + 1
                for r_idx, (tip_id, cu, cv_px, mv) in enumerate(raw_valid):
                    if r_idx in r_to_tr:
                        tr_id = r_to_tr[r_idx]
                    else:
                        tr_id = next_id
                        next_id += 1
                    self._tip_slots[sid][tr_id] = (cu, cv_px, now)
                    tip_entries.append((f"{slot_tag}_T{tr_id}", tip_id, cu, cv_px, mv))
            else:
                for tip_id, cu, cv_px, mv in raw_valid:
                    tip_entries.append((f"{slot_tag}_{tip_id}", tip_id, cu, cv_px, mv))

            for uid, tip_id, cam_u, cam_v, mv in tip_entries:
                h_mm = tap_logic.FINGER_PAD_HEIGHT_MM if is_real else 0.0
                canon_pt = self.calibrator.camera_to_canonical(cam_u, cam_v, height_mm=h_mm)
                if canon_pt is None:
                    continue
                cx, cy = canon_pt

                palm_kin = None
                if is_real:
                    eff_ps = ps
                    if use_spatial_tips:
                        hk_pre = find_key_at(self.keys, cx, cy)
                        if hk_pre is not None and hk_pre.code in _MODIFIER_CODES:
                            eff_ps = ps * tap_logic.MODIFIER_SENSITIVITY_MULT
                    palm_kin = (cam_u, cam_v, cam_v - mv, eff_ps)

                fstate = self.finger_states.setdefault(uid, FingerState())
                cz = hand.world[tip_id][2] if hand.world is not None else None

                hovered_key, tapped_key, vx, vy, vz_rate = update_tap_state(
                    fstate, cx, cy, cz, now, self.keys,
                    stale_after=stale_after, palm_kinematics=palm_kin,
                )

                # Hover-height, sympathetic-hand cooldown, or thumb-on-letter suppression
                if tapped_key is not None:
                    if (hover_blocked
                            or hand_in_cd
                            or (is_real and tap_logic.THUMB_SPACE_ONLY
                                and tip_id == 4 and tapped_key.code != "space")):
                        tapped_key = None
                        fstate.state_label = COOLDOWN if hand_in_cd else HOVER

                if tapped_key is not None and use_spatial_tips and tap_logic.HAND_CONSOLIDATE_S > 0.0:
                    sid = int(slot_tag[1])
                    rch = (cam_v - pv) / max(ps, 1.0)
                    sc_val = fstate.last_tap_score + 0.15 * rch
                    if tapped_key.code in _MODIFIER_CODES:
                        sc_val *= 0.6
                    self._pending_burst.setdefault(sid, []).append(
                        (now, sc_val, rch, uid, tapped_key.code, fstate)
                    )
                    tapped_key = None
                    fstate.state_label = CONFIRMING

                fx, fy = self._display_filters.setdefault(
                    uid,
                    (
                        OneEuroFilter(ONE_EURO_MIN_CUTOFF_XY, ONE_EURO_BETA_XY),
                        OneEuroFilter(ONE_EURO_MIN_CUTOFF_XY, ONE_EURO_BETA_XY),
                    ),
                )
                disp_x = fx(cx, now, stale_after)
                disp_y = fy(cy, now, stale_after)

                obs_idx = len(observations)
                obs_by_uid[uid] = obs_idx
                observations.append(
                    FingerObservation(
                        finger_uid=uid,
                        cam_xy=(int(cam_u), int(cam_v)),
                        canon_xy=(disp_x, disp_y),
                        hovered_key=hovered_key,
                        tapped_key=tapped_key,
                        vy=vy,
                        state_label=fstate.state_label,
                        vx=vx,
                        z_rate=vz_rate,
                        world_z=cz,
                        raw_canon_xy=(cx, cy),
                    )
                )
                if tapped_key is not None and is_real and not use_spatial_tips and slot_tag in ("H0", "H1"):
                    pending_taps.setdefault(slot_tag, []).append(
                        (fstate.last_tap_score, obs_idx, fstate)
                    )

        # Resolve any 2-frame burst taps that matured on this frame
        for sid, win_uid, kd in self._pop_mature_bursts(now, force=False):
            if win_uid in obs_by_uid:
                idx_o = obs_by_uid[win_uid]
                observations[idx_o].tapped_key = kd
                observations[idx_o].state_label = TAP
            else:
                cx, cy = kd.x + kd.w * 0.5, kd.y + kd.h * 0.5
                observations.append(FingerObservation(
                    finger_uid=win_uid, cam_xy=(0, 0), canon_xy=(cx, cy),
                    hovered_key=kd, tapped_key=kd, vy=0.0, state_label=TAP,
                    raw_canon_xy=(cx, cy),
                ))

        # Immediate single-frame arbitration fallback (synthetic fixtures)
        for slot_tag, cands in pending_taps.items():
            cands.sort(key=lambda c: c[0], reverse=True)
            self._hand_last_tap[int(slot_tag[1])] = now
            for _, obs_idx, fstate in cands[1:]:
                observations[obs_idx].tapped_key = None
                observations[obs_idx].state_label = HOVER
                fstate.state_label = HOVER

        return observations


class RGBHandTracker:
    def __init__(self, calibrator: HomographyCalibrator, keys: List[KeyDef],
                 gpu_backend: Optional[str] = None):
        self.calibrator = calibrator
        self.keys = keys

        req = gpu_backend if gpu_backend is not None else GPU_BACKEND
        caps = get_gpu_capabilities(req)
        model_file = ensure_hand_model()
        self.landmarker, self.gpu_caps = create_hand_landmarker_with_fallback(
            mp_module=mp,
            mp_python_module=mp_python,
            mp_vision_module=mp_vision,
            model_path=model_file,
            num_hands=MAX_NUM_HANDS,
            min_det_conf=MIN_DETECTION_CONFIDENCE,
            min_trk_conf=MIN_TRACKING_CONFIDENCE,
            caps=caps,
            requested_backend=req,
        )
        self.engine = TapEngine(calibrator, keys)
        self._start_time = time.time()
        self._last_timestamp_ms = 0  # warm-up frame inside delegate check used t=0
        self.last_infer_ms = 0.0     # MediaPipe detect_for_video() wall time
        self.last_num_hands = 0
        self.last_hands: List[HandSample] = []  # raw hands of the latest frame (recording)

    @property
    def finger_states(self) -> Dict[str, FingerState]:
        return self.engine.finger_states

    @property
    def world_landmarks_available(self) -> bool:
        return self.engine.world_landmarks_available

    def detect(self, bgr_frame: np.ndarray, now: float) -> List[HandSample]:
        """MediaPipe inference only (no tap logic).

        Pads image borders (DETECTION_BORDER_PAD) before MediaPipe so palms/wrists
        sitting near the frame edge stay inside BlazePalm's anchor boxes, then maps
        landmarks back into exact unpadded [0, 1] frame coordinates.
        """
        h, w = bgr_frame.shape[:2]
        pad = DETECTION_BORDER_PAD
        if pad > 0.0:
            top = bot = int(h * pad)
            left = right = int(w * pad)
            src = cv2.copyMakeBorder(bgr_frame, top, bot, left, right, cv2.BORDER_REPLICATE)
        else:
            top = bot = left = right = 0
            src = bgr_frame
        ph, pw = src.shape[:2]

        rgb_frame = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = int((now - self._start_time) * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        t_inf = time.perf_counter()
        results = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        self.last_infer_ms = (time.perf_counter() - t_inf) * 1000.0
        hands = hands_from_results(results)
        if pad > 0.0 and hands:
            for hs in hands:
                hs.landmarks = [
                    ((x * pw - left) / w, (y * ph - top) / h, z)
                    for (x, y, z) in hs.landmarks
                ]
        self.last_num_hands = len(hands)
        self.last_hands = hands
        return hands

    def process_frame(self, bgr_frame: np.ndarray,
                      timestamp: Optional[float] = None) -> List[FingerObservation]:
        """Run hand tracking + tap logic on one frame.

        timestamp: capture time of the frame (time.time() domain). Defaults to
            "now" for callers that read the camera synchronously.
        """
        now = time.time() if timestamp is None else float(timestamp)
        h, w = bgr_frame.shape[:2]
        hands = self.detect(bgr_frame, now)
        return self.engine.update(hands, w, h, now)

    def close(self):
        try:
            self.landmarker.close()
        except Exception:
            pass