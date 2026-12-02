"""Deterministic, camera-free tests for the tap-detection state machine.

Simulates fingertip trajectories in canonical space at 30 fps and checks which
keys (if any) fire. Run: python tests/test_tap_logic.py
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from hologram_keyboard import tap_logic
from hologram_keyboard.tap_logic import (
    FingerState, update_tap_state, HOVER, STRIKING, CONFIRMING, TAP, COOLDOWN,
)
from hologram_keyboard.layout_qwerty import build_qwerty_layout
from hologram_keyboard.config import CANONICAL_WIDTH, CANONICAL_HEIGHT

KEYS = build_qwerty_layout()
DT = 1.0 / 30.0  # simulate a 30 fps webcam


def center(code):
    k = next(k for k in KEYS if k.code == code)
    return k.x + k.w / 2.0, k.y + k.h / 2.0


def run(samples, stale_after=None):
    """samples: list of (t, x, y, z). Returns (state_labels, tapped_codes)."""
    st = FingerState()
    states, taps = [], []
    for (t, x, y, z) in samples:
        if stale_after is None:
            _, tapped, _, _, _ = update_tap_state(st, x, y, z, t, KEYS)
        else:
            _, tapped, _, _, _ = update_tap_state(st, x, y, z, t, KEYS,
                                                 stale_after=stale_after)
        states.append(st.state_label)
        if tapped is not None:
            taps.append(tapped.code)
    return states, taps


def seq(start_t, points, z=None):
    return [(start_t + i * DT, x, y, z) for i, (x, y) in enumerate(points)]


def tap_sequence(t0, code, height=140.0):
    """hover high above the key -> fast strike down -> rest on the key."""
    x, y = center(code)
    pts = [(x, y - height)] * 3 + [(x, y - height / 2), (x, y)] + [(x, y)] * 4
    return seq(t0, pts)


def test_normal_tap_fires_once():
    states, taps = run(tap_sequence(0.0, "q"))
    assert taps == ["q"], taps
    assert STRIKING in states and TAP in states, states


def test_tap_fires_on_first_rest_frame():
    # Frames: 0-2 hover, 3 strike (arms), 4 lands (still moving vs frame 3),
    # 5 = first frame at rest -> with CONFIRM_FRAMES=1 the tap fires HERE
    # (~33 ms after landing at 30 fps).
    states, taps = run(tap_sequence(0.0, "q"))
    assert taps == ["q"], taps
    assert states[3] == STRIKING and states[4] == STRIKING, states
    assert states[5] == TAP, states


def test_quick_peck_with_single_rest_frame_fires():
    # A fast peck: lands, rests for ONE frame, lifts. CONFIRM_FRAMES=2 used to
    # cancel this (it needed a second rest frame); it must now register.
    x, y = center("j")
    pts = [(x, y - 140.0)] * 3 + [(x, y - 70.0), (x, y), (x, y), (x, y - 120.0), (x, y - 140.0)]
    _, taps = run(seq(0.0, pts))
    assert taps == ["j"], taps


def test_two_frame_confirmation_still_supported():
    old = tap_logic.CONFIRM_FRAMES
    try:
        tap_logic.CONFIRM_FRAMES = 2
        states, taps = run(tap_sequence(0.0, "q"))
        assert taps == ["q"], taps
        assert states[5] == CONFIRMING and states[6] == TAP, states
    finally:
        tap_logic.CONFIRM_FRAMES = old


def test_resting_depth_jitter_never_taps():
    """Raw (unfiltered) world-z jitter on a resting finger must not phantom-tap:
    each jitter 'rise' that arms is followed by a fall, which the retreat guard
    rejects, and the adaptive noise floor soon stops the arming entirely."""
    old = tap_logic.USE_DEPTH_GATE
    try:
        tap_logic.USE_DEPTH_GATE = True
        x, y = center("g")
        # +/-5 mm alternating jitter = +/-0.15 m/s at 30 fps (> 0.12 base threshold)
        samples = [(i * DT, x, y, 0.005 if i % 2 else 0.0) for i in range(60)]
        states, taps = run(samples)
        assert taps == [], taps
        assert states[-1] == HOVER, states
    finally:
        tap_logic.USE_DEPTH_GATE = old


def test_depth_retreat_at_stop_is_not_an_impact():
    old = tap_logic.USE_DEPTH_GATE
    try:
        tap_logic.USE_DEPTH_GATE = True
        x, y = center("h")
        samples = [
            (0.0, x, y, 0.0),
            (DT, x, y, 0.02),        # z away 0.6 m/s -> arm
            (2 * DT, x, y, 0.0),     # xy still, but z back toward camera 0.6 m/s
            (3 * DT, x, y, 0.0),
        ]
        _, taps = run(samples)
        assert taps == [], taps
    finally:
        tap_logic.USE_DEPTH_GATE = old


def test_tap_works_without_prior_hover_dwell():
    # The old design required dwelling on the landing key BEFORE the strike,
    # which parallax made impossible. A strike from far above must still fire.
    x, y = center("p")
    samples = seq(0.0, [(x, -300.0)] * 2 + [(x, y - 60.0), (x, y)] + [(x, y)] * 4)
    states, taps = run(samples)
    assert taps == ["p"], taps


def test_slow_drift_no_tap():
    x, y = center("a")
    states, taps = run(seq(0.0, [(x + 2 * i, y) for i in range(25)]))
    assert taps == [], taps


def test_horizontal_sweep_no_tap():
    x, y = center("z")
    pts = [(x + 40 * i, y) for i in range(12)]            # pure horizontal sweep
    pts += [(x + 40 * i, y + 25 * i) for i in range(12)]  # diagonal: lateral drift too high
    states, taps = run(seq(0.0, pts))
    assert taps == [], taps


def test_cooldown_suppresses_rapid_retap():
    x_w, y_w = center("w")
    # Second strike lands entirely inside the 220 ms cooldown -> suppressed.
    rapid = [(0.3 + i * DT, x_w, y_w - (140.0 if i == 0 else 0.0), None) for i in range(5)]
    # Third strike after the cooldown expired -> fires normally.
    samples = tap_sequence(0.0, "q") + rapid + tap_sequence(0.5, "w")
    states, taps = run(samples)
    assert taps == ["q", "w"], taps
    assert COOLDOWN in states


def test_dropout_reentry_no_phantom_tap():
    x, y = center("q")
    samples = seq(0.0, [(x, y - 140.0)] * 3)   # hover
    samples += [(0.6, x, y, None)]              # 0.53 s tracking gap + big jump
    samples += seq(0.6 + DT, [(x, y)] * 4)
    states, taps = run(samples)
    assert taps == [], taps
    assert states[3] == HOVER, states  # re-seeded, no stale velocity

def test_lift_before_impact_cancels():
    x, y = center("e")
    samples = seq(0.0, [(x, y - 140.0)] * 3 + [(x, y - 70.0)])  # arm a strike
    samples += seq(4 * DT, [(x, y - 160.0)] * 2)                 # fast lift -> abort
    samples += seq(6 * DT, [(x, y - 160.0 + 10 * i) for i in range(15)])  # slow settle
    states, taps = run(samples)
    assert taps == [], taps


def test_strike_without_impact_times_out():
    x, y = center("r")
    samples = seq(0.0, [(x, y - 140.0)] * 3 + [(x, y - 70.0)])  # arm
    # Lateral jitter above the stop threshold, never descending: no clean stop,
    # and the strike window is never refreshed -> must time out and disarm.
    # (Starts moving on the very first frame: a single clean stop on a key
    # would legitimately confirm a tap with CONFIRM_FRAMES=1.)
    samples += seq(4 * DT, [(x + 5 * (i + 1), y - 70.0) for i in range(20)])
    states, taps = run(samples)
    assert taps == [], taps
    assert states[-1] == HOVER, states


def test_depth_gate_optional_and_correctly_signed():
    old = tap_logic.USE_DEPTH_GATE
    try:
        tap_logic.USE_DEPTH_GATE = True
        x, y = center("t")
        # xy perfectly stationary, z moves AWAY from the camera (a desk tap)
        away = [(i * DT, x, y, 0.03 if i else 0.0) for i in range(5)]
        _, taps = run(away)
        assert taps == ["t"], taps
        # z moving TOWARD the camera (a lift) must NOT arm a strike
        toward = [(i * DT, x, y, -0.03 if i else 0.0) for i in range(4)]
        _, taps = run(toward)
        assert taps == [], taps
        # Gate explicitly disabled: the same away-motion alone never arms
        tap_logic.USE_DEPTH_GATE = False
        _, taps = run(away)
        assert taps == [], taps
    finally:
        tap_logic.USE_DEPTH_GATE = old


def test_lateral_projection_slide_without_depth_never_arms():
    """Reproduces the user's original failure with a side-mounted camera:
    a downward tap projects as a large canonical-X slide toward the camera
    nadir, so the vy trigger (with its lateral guard) can never arm."""
    old = tap_logic.USE_DEPTH_GATE
    try:
        tap_logic.USE_DEPTH_GATE = False
        x, y = center("k")
        samples = [
            (0.0, x + 250.0, y, None),
            (DT, x + 150.0, y, None),     # vx = -3000 px/s, vy = 0
            (2 * DT, x, y, None),         # vx = -4500 px/s
            (3 * DT, x, y, None),         # impact stop on the key
            (4 * DT, x, y, None),
        ]
        states, taps = run(samples)
        assert taps == [], taps
        assert STRIKING not in states, states
    finally:
        tap_logic.USE_DEPTH_GATE = old


def test_depth_arms_despite_lateral_projection_slide():
    """Same geometry as above, but with world-landmark depth corroboration
    (finger moving away from the camera): the tap must arm and land on the
    key the finger actually stopped on (impact position, not hover position)."""
    old = tap_logic.USE_DEPTH_GATE
    try:
        tap_logic.USE_DEPTH_GATE = True
        x, y = center("k")
        samples = [
            (0.0, x + 250.0, y, 0.0),
            (DT, x + 150.0, y, 0.02),     # vx=-3000, vy=0, z-rate=+0.6 m/s
            (2 * DT, x, y, 0.04),         # still descending, big lateral slide
            (3 * DT, x, y, 0.04),         # impact arrest on the true key
            (4 * DT, x, y, 0.04),         # confirm -> TAP
        ]
        states, taps = run(samples)
        assert taps == ["k"], taps
        assert STRIKING in states and TAP in states, states
    finally:
        tap_logic.USE_DEPTH_GATE = old


def test_layout_sanity():
    for k in KEYS:
        assert 0 <= k.x and 0 <= k.y, k.label
        assert k.x + k.w <= CANONICAL_WIDTH and k.y + k.h <= CANONICAL_HEIGHT, k.label
    for i, a in enumerate(KEYS):
        for b in KEYS[i + 1:]:
            overlap = not (a.x + a.w <= b.x or b.x + b.w <= a.x
                           or a.y + a.h <= b.y or b.y + b.h <= a.y)
            assert not overlap, (a.label, b.label)


def test_near_simultaneous_frame_is_ignored_for_motion():
    st = FingerState()
    x, y = center("k")
    update_tap_state(st, x + 250.0, y, 0.0, 0.0, KEYS)  # seed
    # 1 ms later with a huge jump: must NOT yield a clamped absurd velocity
    _, tapped, vx, vy, vz = update_tap_state(st, x, y, 0.05, 0.001, KEYS)
    assert tapped is None
    assert vx == 0.0 and vy == 0.0 and vz == 0.0, (vx, vy, vz)
    assert st.prev_t == 0.0, st.prev_t  # history kept for a full-interval next dt
    assert st.state_label == HOVER


def test_stale_after_parameter_supports_slow_pipelines():
    old = tap_logic.USE_DEPTH_GATE
    try:
        tap_logic.USE_DEPTH_GATE = True
        x, y = center("k")
        # ~3 fps: 0.3 s between frames. The base 0.15 s timeout would re-seed
        # every frame; the adaptive timeout must allow arming and confirming.
        samples = [
            (0.0, x + 250.0, y, 0.0),
            (0.3, x, y, 0.06),   # z-rate 0.2 m/s -> arm
            (0.6, x, y, 0.06),   # stop -> impact confirm
            (0.9, x, y, 0.06),   # confirm -> TAP
        ]
        _, taps = run(samples, stale_after=0.6)
        assert taps == ["k"], taps
        _, taps = run(samples)  # short base timeout: nothing can arm
        assert taps == [], taps
    finally:
        tap_logic.USE_DEPTH_GATE = old


def test_tracking_jump_is_rejected_not_a_strike():
    """A fingertip teleporting ~half the keyboard in one frame (hand-label swap)
    then sitting still on a key must not tap; the jump re-seeds history."""
    x1, y1 = center("q")
    x2, y2 = center("m")  # far away: ~ 600 px in one frame = 18,000 px/s
    samples = seq(0.0, [(x1, y1)] * 3 + [(x2, y2)] * 5)
    st = FingerState()
    taps = []
    for (t, x, y, z) in samples:
        _, tapped, _, _, _ = update_tap_state(st, x, y, z, t, KEYS)
        if tapped is not None:
            taps.append(tapped.code)
    assert taps == [], taps
    assert st.glitch_count == 1, st.glitch_count


def test_depth_glitch_is_rejected():
    old = tap_logic.USE_DEPTH_GATE
    try:
        tap_logic.USE_DEPTH_GATE = True
        x, y = center("f")
        # z jumps 15 cm in one frame (4.5 m/s): impossible for a fingertip
        samples = [(0.0, x, y, 0.0), (DT, x, y, 0.15), (2 * DT, x, y, 0.15), (3 * DT, x, y, 0.15)]
        _, taps = run(samples)
        assert taps == [], taps
    finally:
        tap_logic.USE_DEPTH_GATE = old


def test_depth_arm_frames_requires_sustained_motion():
    old_gate, old_n = tap_logic.USE_DEPTH_GATE, tap_logic.DEPTH_ARM_FRAMES
    try:
        tap_logic.USE_DEPTH_GATE = True
        tap_logic.DEPTH_ARM_FRAMES = 2
        x, y = center("d")
        # One-frame depth spike then still: a resting-finger jitter -> no tap
        spike = [(0.0, x, y, 0.0), (DT, x, y, 0.01), (2 * DT, x, y, 0.01), (3 * DT, x, y, 0.01)]
        _, taps = run(spike)
        assert taps == [], taps
        # Two consecutive away frames then still: a real strike -> tap
        strike = [(0.0, x, y, 0.0), (DT, x, y, 0.01), (2 * DT, x, y, 0.02),
                  (3 * DT, x, y, 0.02), (4 * DT, x, y, 0.02)]
        _, taps = run(strike)
        assert taps == ["d"], taps
    finally:
        tap_logic.USE_DEPTH_GATE, tap_logic.DEPTH_ARM_FRAMES = old_gate, old_n


def test_palm_kinematics_strike_and_anti_phantom_guards():
    x, y = center("k")

    def run_pk(pk_seq):
        st = FingerState()
        fired = []
        for i, (pu, pv, pry) in enumerate(pk_seq):
            _, tapped, _, _, _ = update_tap_state(
                st, x, y, None, i * DT, KEYS, palm_kinematics=(pu, pv, pry, 1.0)
            )
            if tapped is not None:
                fired.append(tapped.code)
        return fired

    # 1) Real finger flexion strike (0.14 palm drop in 2 frames, knuckle-relative 0.09) -> fires
    real_strike = [
        (1.0, 1.00, 0.50),
        (1.0, 1.08, 0.55),  # vv_p=2.4, vry_p=1.5 -> arms
        (1.0, 1.14, 0.59),  # vv_p=1.8 -> still striking
        (1.0, 1.14, 0.59),  # exact dead-stop arrest, drop=0.14 >= 0.13 -> TAP
    ]
    assert run_pk(real_strike) == ["k"]

    # 1b) Crisp touch-and-rebound peck (bounces upward immediately without dwelling) -> fires at apex!
    rebound_peck = [
        (1.0, 1.00, 0.50),
        (1.0, 1.08, 0.55),
        (1.0, 1.15, 0.60),  # apex on key 'k'
        (1.0, 1.09, 0.56),  # immediate upward rebound (-0.06 >= MIN_REBOUND_PALMS) -> fires 'k'!
    ]
    assert run_pk(rebound_peck) == ["k"]

    # 1c) Settling hand placement (comes down, micro-drifts slightly without rebounding) -> rejected!
    settling_rest = [
        (1.0, 1.00, 0.50),
        (1.0, 1.08, 0.55),
        (1.0, 1.15, 0.60),
        (1.0, 1.145, 0.598),  # tiny -0.005 drift (not dead stop, and < MIN_REBOUND_PALMS)
        (1.0, 1.142, 0.596),
        (1.0, 1.140, 0.595),
        (1.0, 1.140, 0.595),
        (1.0, 1.140, 0.595),  # times out without rebounding -> no tap!
    ]
    assert run_pk(settling_rest) == []

    # 2) Whole-hand lowering (pv increases, but pry relative to knuckle stays flat) -> no tap
    whole_hand = [
        (1.0, 1.00, 0.50),
        (1.0, 1.08, 0.50),  # vry_p = 0, rdrop = 0 -> rejected
        (1.0, 1.15, 0.50),
        (1.0, 1.15, 0.50),
    ]
    assert run_pk(whole_hand) == []

    # 3) Sideways sweep (large pu lateral travel > 0.65 * drop) -> rejected at arrest
    lateral_sweep = [
        (1.00, 1.00, 0.50),
        (1.06, 1.08, 0.55),  # arms
        (1.14, 1.14, 0.59),
        (1.14, 1.14, 0.59),  # lat=0.14 > 0.65 * 0.14 -> disarmed
    ]
    assert run_pk(lateral_sweep) == []

    # 4) Shallow 1-frame resting jitter (< MIN_STROKE_DROP_PALMS) -> rejected
    shallow_jitter = [
        (1.0, 1.00, 0.50),
        (1.0, 1.06, 0.54),  # vv_p=1.8 -> arms, but total drop is only 0.06 < 0.09
        (1.0, 1.06, 0.54),
    ]
    assert run_pk(shallow_jitter) == []


def test_inter_key_gap_snaps_inside_keyboard():
    from hologram_keyboard.layout_qwerty import find_key_at
    q = next(k for k in KEYS if k.code == "q")
    w = next(k for k in KEYS if k.code == "w")
    mid_x = (q.x + q.w + w.x) / 2.0
    mid_y = q.y + q.h / 2.0
    assert find_key_at(KEYS, mid_x, mid_y) in (q, w)
    assert find_key_at(KEYS, -50.0, 200.0) is None


def test_auto_detect_template_corners_180_perspective():
    import cv2
    import numpy as np
    from hologram_keyboard.calibrator import HomographyCalibrator
    from hologram_keyboard.config import TEMPLATE_FILE

    tpl_path = TEMPLATE_FILE
    if not os.path.exists(tpl_path):
        return
    tpl = cv2.imread(tpl_path)
    # Exact template keyboard corners from generate_template.py (a4_w=3508, a4_h=2480, scale=3.07)
    kb_w, kb_h = int(1000 * 3.07), int(400 * 3.07)
    ox, oy = (3508 - kb_w) // 2, (2480 - kb_h) // 2 + 80
    tpl_kb = np.float32([[ox, oy], [ox + kb_w, oy], [ox + kb_w, oy + kb_h], [ox, oy + kb_h]])
    # Project onto a dark 960x720 desk scene in 180-deg facing-user perspective (like clip-on laptop cam)
    gt_quad = np.float32([[692.0, 494.0], [136.0, 531.0], [186.5, 382.5], [647.0, 357.0]])
    hm = cv2.getPerspectiveTransform(tpl_kb, gt_quad)
    scene = np.full((720, 960, 3), 25, dtype=np.uint8)
    warped = cv2.warpPerspective(tpl, hm, (960, 720), borderValue=(25, 25, 25))
    mask = cv2.warpPerspective(np.full(tpl.shape[:2], 255, dtype=np.uint8), hm, (960, 720)) > 0
    scene[mask] = (warped[mask].astype(np.float32) * 0.65).astype(np.uint8)

    detected = HomographyCalibrator.detect_template_corners(scene)
    assert detected is not None, "Expected template corners to be detected"
    err = float(np.linalg.norm(detected - gt_quad, axis=1).max())
    assert err < 2.5, f"Corner max error too large: {err:.2f} px (got {detected.tolist()})"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"[FAIL] {fn.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    raise SystemExit(1 if failed else 0)