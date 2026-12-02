"""Pure tap-detection state machine (no camera / mediapipe dependencies).

Each fingertip gets a persistent FingerState. On every frame the canonical
(rectified) fingertip position is fed to update_tap_state(), which decides
whether a physical key has been struck.

Why the machine looks like this (two bugs in the previous design):
  * MediaPipe z semantics: smaller z = closer to the camera. A downward desk
    tap moves the fingertip AWAY from the camera, so z INCREASES. Requiring a
    negative z delta (toward the camera) meant strikes never armed.
  * The homography is only exact on the paper plane, so a hovering fingertip
    projects away from its true key (parallax). Requiring the finger to have
    dwelled on the landing key BEFORE the strike disarmed the strike on the
    very frame it landed. Confirmation now happens AFTER impact, at the
    on-plane position where the homography is accurate.

States: HOVER -> STRIKING -> CONFIRMING -> TAP! -> COOLDOWN -> HOVER
All velocities are canonical pixels per second (frame-rate independent).
"""

from dataclasses import dataclass, field
import math
from typing import List, Optional, Tuple

from .config import (
    TAP_VEL_PX_S,
    STOP_VEL_PX_S,
    ARM_DRIFT_PX_S,
    STOP_DRIFT_PX_S,
    RELEASE_VEL_PX_S,
    STRIKE_TIMEOUT_S,
    CONFIRM_FRAMES,
    COOLDOWN_SECONDS,
    STALE_AFTER_S,
    MIN_FRAME_DT_S,
    USE_DEPTH_GATE,
    DEPTH_AWAY_RATE,
    DEPTH_NOISE_MULT,
    DEPTH_NOISE_ALPHA,
    DEPTH_ARM_FRAMES,
    MAX_SPEED_PX_S,
    MAX_DEPTH_RATE,
    USE_PALM_KINEMATICS,
    CAM_STRIKE_PALMS_S,
    REL_STRIKE_PALMS_S,
    MIN_STROKE_DROP_PALMS,
    MIN_REL_DROP_PALMS,
    MIN_REBOUND_PALMS,
    MAX_LATERAL_DROP_RATIO,
    CAM_STOP_PALMS_S,
    CAM_RELEASE_PALMS_S,
    MAX_CAM_SPEED_PALMS_S,
    MIN_PALM_SCALE_PX,
    MIN_HAND_SCORE,
    MIN_TIP_SPREAD_RATIO,
    MAX_FINGER_STRETCH_MULT,
    MAX_SURFACE_PALM_CPX,
    HAND_CONSOLIDATE_S,
    HAND_COOLDOWN_S,
    MODIFIER_SENSITIVITY_MULT,
    THUMB_SPACE_ONLY,
    FINGER_PAD_HEIGHT_MM,
)
from .layout_qwerty import KeyDef, find_key_at

HOVER = "HOVER"
STRIKING = "STRIKING"
CONFIRMING = "CONFIRMING"
TAP = "TAP!"
COOLDOWN = "COOLDOWN"


@dataclass
class FingerState:
    prev_x: Optional[float] = None
    prev_y: Optional[float] = None
    prev_z: Optional[float] = None
    prev_t: Optional[float] = None
    armed_for_strike: bool = False
    strike_time: float = 0.0
    impact_key_code: Optional[str] = None
    confirm_frames: int = 0
    # -inf (not 0.0): a brand-new finger must never start "in cooldown".
    # With 0.0, any clock whose epoch is near zero (e.g. time.monotonic())
    # would suppress all strikes for the first COOLDOWN_SECONDS.
    last_tap_time: float = float("-inf")
    state_label: str = HOVER
    # Resting |z-rate| EMA (m/s). Survives dropouts: it describes how noisy
    # this finger's depth estimate is, not its motion history.
    z_noise_ema: float = 0.0
    depth_streak: int = 0     # consecutive frames moving away from the camera
    glitch_count: int = 0     # tracking jumps rejected (diagnostics)
    # Palm-normalized 2D camera kinematics (used when real 21-landmark hand is available)
    prev_pu: Optional[float] = None
    prev_pv: Optional[float] = None
    prev_pry: Optional[float] = None
    cam_win: List[Tuple[float, float, float, float]] = field(default_factory=list)
    peak_vv_p: float = 0.0
    peak_vry_p: float = 0.0
    last_tap_score: float = 0.0
    in_rebound: bool = False
    apex_t: float = 0.0
    apex_u: float = 0.0
    apex_v: float = 0.0
    apex_ry: float = 0.0
    apex_top_u: float = 0.0
    apex_top_v: float = 0.0
    apex_top_ry: float = 0.0
    apex_dp: float = 0.0
    apex_rdp: float = 0.0
    apex_key: Optional[KeyDef] = None

    def reset_tracking(self):
        """Forget motion history after a dropout (prevents phantom taps).

        last_tap_time is intentionally preserved so the debounce cooldown
        survives brief tracking losses.
        """
        self.prev_x = None
        self.prev_y = None
        self.prev_z = None
        self.prev_t = None
        self.prev_pu = None
        self.prev_pv = None
        self.prev_pry = None
        self.cam_win.clear()
        self.peak_vv_p = 0.0
        self.peak_vry_p = 0.0
        self.armed_for_strike = False
        self.in_rebound = False
        self.apex_key = None
        self.impact_key_code = None
        self.confirm_frames = 0
        self.state_label = HOVER


def _disarm(fstate: FingerState, label: str = HOVER):
    fstate.armed_for_strike = False
    fstate.in_rebound = False
    fstate.apex_key = None
    fstate.impact_key_code = None
    fstate.confirm_frames = 0
    fstate.state_label = label


def update_tap_state(
    fstate: FingerState,
    cx: float,
    cy: float,
    cz: Optional[float],
    now: float,
    keys: List[KeyDef],
    stale_after: float = STALE_AFTER_S,
    palm_kinematics: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[Optional[KeyDef], Optional[KeyDef], float, float, float]:
    """Advance one fingertip by one frame.

    Args:
        fstate: persistent per-finger state (mutated in place).
        cx, cy: canonical (rectified) fingertip position. Pass the RAW
            (unfiltered) position: smoothing before differentiation attenuates
            strike velocity and lags the impact position.
        cz: optional MediaPipe WORLD landmark z in meters (smaller = closer to
            the camera), also raw. Only consulted when USE_DEPTH_GATE is on.
        now: CAPTURE timestamp of this frame (seconds). Using the capture time
            rather than "time after inference" keeps dt accurate even when
            inference time fluctuates (1 vs 2 hands, CPU load).
        keys: keyboard layout in canonical space.
        stale_after: motion-history timeout in seconds. The tracker passes an
            adaptive value (based on the measured frame interval) so slow
            camera pipelines don't reset motion history every frame.

    Returns:
        (hovered_key, tapped_key, vx_px_s, vy_px_s, vz_rate_m_s)
    """
    hovered_key = find_key_at(keys, cx, cy)
    tapped_key: Optional[KeyDef] = None

    # --- Motion history / staleness -----------------------------------------
    have_motion = (
        fstate.prev_x is not None
        and fstate.prev_y is not None
        and fstate.prev_t is not None
        and (now - fstate.prev_t) <= stale_after
    )
    if not have_motion:
        # First observation ever, or the finger re-appeared after a dropout:
        # re-seed instead of computing a phantom velocity from a stale point.
        fstate.reset_tracking()
        fstate.prev_x, fstate.prev_y, fstate.prev_z = cx, cy, cz
        fstate.prev_t = now
        if palm_kinematics is not None:
            cu, cv_px, cry, _ = palm_kinematics
            fstate.prev_pu, fstate.prev_pv, fstate.prev_pry = cu, cv_px, cry
            fstate.cam_win = [(now, cu, cv_px, cry)]
        return hovered_key, None, 0.0, 0.0, 0.0

    dt = now - fstate.prev_t
    if dt < MIN_FRAME_DT_S:
        # Near-simultaneous delivery (buffered frames): keep motion history
        # untouched instead of producing absurd velocities from a tiny dt.
        return hovered_key, None, 0.0, 0.0, 0.0
    dt = min(dt, stale_after)
    vx = (cx - fstate.prev_x) / dt
    vy = (cy - fstate.prev_y) / dt
    vz_rate = 0.0
    have_z = cz is not None and fstate.prev_z is not None
    if have_z:
        vz_rate = (cz - fstate.prev_z) / dt

    # --- Scale-invariant 2D palm-normalized kinematics (real hands) ----------
    if USE_PALM_KINEMATICS and palm_kinematics is not None and fstate.prev_pu is not None:
        cu, cv_px, cry, ps = palm_kinematics
        inv_ps = 1.0 / max(ps, 1.0)
        vu_p = (cu - fstate.prev_pu) * inv_ps / dt
        vv_p = (cv_px - fstate.prev_pv) * inv_ps / dt
        vry_p = (cry - fstate.prev_pry) * inv_ps / dt

        if math.hypot(vu_p, vv_p) > MAX_CAM_SPEED_PALMS_S or (have_z and abs(vz_rate) > MAX_DEPTH_RATE):
            fstate.glitch_count += 1
            fstate.reset_tracking()
            fstate.prev_x, fstate.prev_y, fstate.prev_z = cx, cy, cz
            fstate.prev_pu, fstate.prev_pv, fstate.prev_pry = cu, cv_px, cry
            fstate.cam_win = [(now, cu, cv_px, cry)]
            fstate.prev_t = now
            return hovered_key, None, 0.0, 0.0, 0.0

        win = [w for w in fstate.cam_win if (now - w[0]) <= 0.22]
        if not win:
            win = [(fstate.prev_t, fstate.prev_pu, fstate.prev_pv, fstate.prev_pry)]
        vv2_p = vv_p
        if len(win) >= 2 and 0.015 < (now - win[-2][0]) <= 0.10:
            vv2_p = max(vv_p, (cv_px - win[-2][2]) * inv_ps / (now - win[-2][0]))
        top_idx = min(range(len(win)), key=lambda i: win[i][2])
        top_u, top_v, top_ry = win[top_idx][1], win[top_idx][2], win[top_idx][3]

        if (now - fstate.last_tap_time) < COOLDOWN_SECONDS:
            if fstate.armed_for_strike:
                _disarm(fstate)
            fstate.state_label = COOLDOWN
        elif fstate.armed_for_strike:
            strike_timeout = max(STRIKE_TIMEOUT_S, stale_after)
            if not fstate.in_rebound:
                if cv_px >= fstate.apex_v:
                    fstate.apex_t = now
                    fstate.apex_u, fstate.apex_v, fstate.apex_ry = cu, cv_px, cry
                    fstate.apex_key = hovered_key
                    if top_v < fstate.apex_top_v:
                        fstate.apex_top_u, fstate.apex_top_v, fstate.apex_top_ry = top_u, top_v, top_ry
                if vv_p > fstate.peak_vv_p:
                    fstate.peak_vv_p = vv_p
                if vry_p > fstate.peak_vry_p:
                    fstate.peak_vry_p = vry_p

                if fstate.impact_key_code is None and (now - fstate.strike_time) > strike_timeout:
                    _disarm(fstate)
                elif vv_p <= CAM_STOP_PALMS_S:
                    drop_p = (fstate.apex_v - fstate.apex_top_v) * inv_ps
                    rdrop_p = (fstate.apex_ry - fstate.apex_top_ry) * inv_ps
                    lat_p = abs(fstate.apex_u - fstate.apex_top_u) * inv_ps
                    if (fstate.apex_key is None
                            or drop_p < MIN_STROKE_DROP_PALMS
                            or rdrop_p < MIN_REL_DROP_PALMS
                            or lat_p > MAX_LATERAL_DROP_RATIO * drop_p):
                        _disarm(fstate)
                    elif math.hypot(vu_p, vv_p) <= 0.08 or MIN_REBOUND_PALMS <= 0.0:
                        if fstate.impact_key_code is None:
                            fstate.impact_key_code = fstate.apex_key.code
                            fstate.confirm_frames = 0
                        if hovered_key is None or fstate.impact_key_code != hovered_key.code:
                            _disarm(fstate)
                        else:
                            fstate.confirm_frames += 1
                            fstate.state_label = CONFIRMING
                            if fstate.confirm_frames >= CONFIRM_FRAMES:
                                tapped_key = fstate.apex_key
                                fstate.last_tap_score = drop_p + rdrop_p * 1.4
                                fstate.last_tap_time = now
                                _disarm(fstate)
                                fstate.state_label = TAP
                    else:
                        reb = (fstate.apex_v - cv_px) * inv_ps
                        if reb > 0.45:
                            _disarm(fstate)
                        elif reb >= MIN_REBOUND_PALMS:
                            tapped_key = fstate.apex_key
                            fstate.last_tap_score = math.sqrt(drop_p * reb) + rdrop_p * 0.8
                            fstate.last_tap_time = now
                            _disarm(fstate)
                            fstate.state_label = TAP
                        else:
                            fstate.in_rebound = True
                            fstate.apex_dp = drop_p
                            fstate.apex_rdp = rdrop_p
                            fstate.state_label = CONFIRMING
                else:
                    fstate.state_label = STRIKING
            else:
                # Waiting for upward post-impact rebound (separates taps from resting hand placement)
                if cv_px > fstate.apex_v:
                    fstate.apex_t = now
                    fstate.apex_u, fstate.apex_v, fstate.apex_ry = cu, cv_px, cry
                    fstate.apex_key = hovered_key
                    fstate.apex_dp = (fstate.apex_v - fstate.apex_top_v) * inv_ps
                    fstate.apex_rdp = (fstate.apex_ry - fstate.apex_top_ry) * inv_ps
                elif (now - fstate.apex_t) > 0.14:
                    _disarm(fstate)
                else:
                    reb = (fstate.apex_v - cv_px) * inv_ps
                    if reb > 0.45:
                        _disarm(fstate)
                    elif reb >= MIN_REBOUND_PALMS and fstate.apex_key is not None:
                        tapped_key = fstate.apex_key
                        fstate.last_tap_score = math.sqrt(fstate.apex_dp * reb) + fstate.apex_rdp * 0.8
                        fstate.last_tap_time = now
                        _disarm(fstate)
                        fstate.state_label = TAP
        else:
            if (vv2_p >= CAM_STRIKE_PALMS_S
                    and (vry_p >= REL_STRIKE_PALMS_S or vv_p >= CAM_STRIKE_PALMS_S + 0.40)
                    and abs(vu_p) <= 1.05 * max(vv_p, vv2_p)):
                fstate.armed_for_strike = True
                fstate.in_rebound = False
                fstate.strike_time = now
                fstate.peak_vv_p = max(vv_p, vv2_p)
                fstate.peak_vry_p = vry_p
                fstate.apex_t = now
                fstate.apex_u, fstate.apex_v, fstate.apex_ry = cu, cv_px, cry
                fstate.apex_top_u, fstate.apex_top_v, fstate.apex_top_ry = top_u, top_v, top_ry
                fstate.apex_key = hovered_key
                fstate.impact_key_code = None
                fstate.confirm_frames = 0
                fstate.state_label = STRIKING
            else:
                fstate.state_label = HOVER

        win.append((now, cu, cv_px, cry))
        fstate.cam_win = win[-10:]
        fstate.prev_pu, fstate.prev_pv, fstate.prev_pry = cu, cv_px, cry
        fstate.prev_x, fstate.prev_y, fstate.prev_z = cx, cy, cz
        fstate.prev_t = now
        return hovered_key, tapped_key, vx, vy, vz_rate

    # --- Tracking-glitch guard ------------------------------------------------
    # A fingertip cannot physically cross half the keyboard in one frame. Such
    # jumps are hand-label swaps or landmark failures: treat them like a
    # dropout (re-seed motion history), never as a strike.
    speed_glitch = (vx * vx + vy * vy) > MAX_SPEED_PX_S * MAX_SPEED_PX_S
    depth_glitch = have_z and abs(vz_rate) > MAX_DEPTH_RATE
    if speed_glitch or depth_glitch:
        fstate.glitch_count += 1
        fstate.reset_tracking()
        fstate.depth_streak = 0
        fstate.prev_x, fstate.prev_y, fstate.prev_z = cx, cy, cz
        fstate.prev_t = now
        return hovered_key, None, 0.0, 0.0, 0.0

    # --- Depth signal (raw, unfiltered) -------------------------------------
    # A downward tap moves the fingertip AWAY from the camera -> z increases.
    use_depth = bool(USE_DEPTH_GATE and have_z)
    if use_depth and not fstate.armed_for_strike:
        # Learn this finger's resting depth noise (sample clipped so a genuine
        # strike frame barely moves it).
        sample = min(abs(vz_rate), DEPTH_AWAY_RATE)
        fstate.z_noise_ema += DEPTH_NOISE_ALPHA * (sample - fstate.z_noise_ema)
    depth_thresh = max(DEPTH_AWAY_RATE, DEPTH_NOISE_MULT * fstate.z_noise_ema)
    depth_away = use_depth and vz_rate >= depth_thresh
    # Single-frame jitter spikes are common on a resting finger; a real strike
    # keeps moving away from the camera for several frames.
    fstate.depth_streak = fstate.depth_streak + 1 if depth_away else 0
    depth_strike = depth_away and fstate.depth_streak >= DEPTH_ARM_FRAMES
    # z moving back TOWARD the camera as fast as a strike: lift / jitter reversal
    depth_retreat = use_depth and vz_rate <= -depth_thresh

    # --- Debounce cooldown ---------------------------------------------------
    if (now - fstate.last_tap_time) < COOLDOWN_SECONDS:
        if fstate.armed_for_strike:
            _disarm(fstate)
        fstate.state_label = COOLDOWN

    elif fstate.armed_for_strike:
        # --- Armed: waiting for the impact arrest ---------------------------
        # Scale the strike window with stale_after so slow pipelines don't
        # time out before the next frame can arrive, and never time out once
        # the finger has already landed and entered CONFIRMING.
        strike_timeout = max(STRIKE_TIMEOUT_S, stale_after)
        if fstate.impact_key_code is None and (now - fstate.strike_time) > strike_timeout:
            _disarm(fstate)  # Never landed -> back to hover
        elif abs(vx) <= STOP_DRIFT_PX_S and abs(vy) <= STOP_VEL_PX_S:
            # The finger has stopped. Its position is now (essentially) on the
            # paper plane, so THIS is the accurate place to decide the key.
            if hovered_key is None:
                _disarm(fstate)  # Stopped between keys -> no key
            elif depth_retreat:
                _disarm(fstate)  # "Stopped" while rising toward the camera -> not an impact
            else:
                if fstate.impact_key_code is None:
                    fstate.impact_key_code = hovered_key.code
                    fstate.confirm_frames = 0
                if fstate.impact_key_code != hovered_key.code:
                    _disarm(fstate)  # Slid onto a different key while stopping
                else:
                    fstate.confirm_frames += 1
                    fstate.state_label = CONFIRMING
                    if fstate.confirm_frames >= CONFIRM_FRAMES:
                        tapped_key = hovered_key
                        fstate.last_tap_time = now
                        _disarm(fstate)
                        fstate.state_label = TAP
        elif fstate.impact_key_code is not None:
            _disarm(fstate)  # Moved again before the confirmation completed
        elif vy <= -RELEASE_VEL_PX_S or depth_retreat:
            _disarm(fstate)  # Lifted away fast before impact -> abort
        else:
            # Still descending / moving. Keep armed; refresh the window while
            # the strike is actively progressing downwards.
            fstate.state_label = STRIKING
            if vy > 0 or depth_strike:
                fstate.strike_time = now

    else:
        # --- Not armed: look for a strike ------------------------------------
        downward_strike = vy >= TAP_VEL_PX_S and abs(vx) <= ARM_DRIFT_PX_S
        if downward_strike or depth_strike:
            fstate.armed_for_strike = True
            fstate.strike_time = now
            fstate.impact_key_code = None
            fstate.confirm_frames = 0
            fstate.state_label = STRIKING
        else:
            fstate.state_label = HOVER

    fstate.prev_x, fstate.prev_y, fstate.prev_z = cx, cy, cz
    fstate.prev_t = now
    return hovered_key, tapped_key, vx, vy, vz_rate