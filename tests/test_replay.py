"""Tests for replay_session.py: phrase alignment scoring and an end-to-end
replay of a synthetic recording through the real TapEngine.

Run: python tests/test_replay.py
"""
import json
import os
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts import replay_session as rs
from hologram_keyboard.layout_qwerty import build_qwerty_layout

KEYS = build_qwerty_layout()
DT = 1.0 / 30.0
W, H = 1000, 400  # synthetic frame == canonical space (identity calibration)


def center(code):
    k = next(k for k in KEYS if k.code == code)
    return k.x + k.w / 2.0, k.y + k.h / 2.0


def _hand(index_xy):
    """21 landmarks; index fingertip (8) at index_xy, all other points parked
    off the keyboard (no key under them)."""
    lms = [(-0.5, -0.5, 0.0)] * 21
    lms = list(lms)
    lms[8] = (index_xy[0] / W, index_xy[1] / H, 0.0)
    return {"handedness": "Right", "score": 0.99, "landmarks": lms, "world": None}


def _write_session(path, mode, index_track, phrase=None):
    meta = {
        "type": "meta", "mode": mode, "phrase": phrase, "frame_size": [W, H],
        "calibration": {"norm_matrix": [[W, 0, 0], [0, H, 0], [0, 0, 1]],
                        "calib_size": [W, H], "offset_x": 0.0, "offset_y": 0.0},
    }
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(meta) + "\n")
        for i, xy in enumerate(index_track):
            hands = [_hand(xy)] if xy is not None else []
            f.write(json.dumps({"type": "frame", "i": i, "t": 100.0 + i * DT, "hands": hands}) + "\n")


def _tap_track(code, height=140.0):
    x, y = center(code)
    return [(x, y - height)] * 3 + [(x, y - height / 2), (x, y)] + [(x, y)] * 4 + [(x, y - height)] * 3


def test_align_counts():
    s, _ = rs.align(list("abcd"), list("abcd"))
    assert (s.correct, s.wrong, s.missed, s.phantom) == (4, 0, 0, 0)
    s, _ = rs.align(list("abcd"), list("axcd"))
    assert (s.correct, s.wrong) == (3, 1), s
    s, _ = rs.align(list("abcd"), list("abd"))
    assert (s.correct, s.missed) == (3, 1), s
    s, _ = rs.align(list("abcd"), list("abzcd"))
    assert (s.correct, s.phantom) == (4, 1), s


def test_phrase_to_codes():
    valid = {k.code for k in KEYS}
    assert rs.phrase_to_codes("Hi there", valid) == ["h", "i", "space", "t", "h", "e", "r", "e"]


def test_replay_phrase_session_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s_phrase.jsonl")
        _write_session(p, "phrase", _tap_track("h") + _tap_track("i"), phrase="hi")
        sess = rs.load_session(p)
        res = rs.replay(sess)
        assert [c for _, _, c in res.taps] == ["h", "i"], res.taps
        s, _ = rs.score_session(sess, res)
        assert (s.correct, s.errors) == (2, 0), s


def test_replay_rest_session_counts_taps_as_phantom():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s_rest.jsonl")
        _write_session(p, "rest", _tap_track("g"))
        sess = rs.load_session(p)
        s, _ = rs.score_session(sess, rs.replay(sess))
        assert s.phantom == 1 and s.errors == 1, s


def test_overrides_are_applied_and_restored():
    from hologram_keyboard import tap_logic
    before = tap_logic.CONFIRM_FRAMES
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.jsonl")
        # one rest frame after landing, then lift: fires with 1, not with 3
        x, y = center("j")
        track = [(x, y - 140.0)] * 3 + [(x, y - 70.0), (x, y), (x, y), (x, y - 120.0), (x, y - 140.0)]
        _write_session(p, "phrase", track, phrase="j")
        sess = rs.load_session(p)
        assert [c for _, _, c in rs.replay(sess, {"CONFIRM_FRAMES": 1}).taps] == ["j"]
        assert rs.replay(sess, {"CONFIRM_FRAMES": 3}).taps == []
    assert tap_logic.CONFIRM_FRAMES == before


def test_articulated_hand_sympathetic_suppression_and_thumb_guard():
    """On a full 21-landmark hand, two fingers striking simultaneously on the
    same hand must fire ONLY the stronger finger, and thumb (4) on a letter key
    must be suppressed."""
    from hologram_keyboard.calibrator import HomographyCalibrator
    from hologram_keyboard.tracker_rgb import HandSample, TapEngine

    cal = HomographyCalibrator.from_state({
        "norm_matrix": [[W, 0, 0], [0, H, 0], [0, 0, 1]],
        "calib_size": [W, H], "offset_x": 0.0, "offset_y": 0.0,
    })
    cal.set_frame_shape((H, W, 3))
    eng = TapEngine(cal, KEYS)

    xf, yf = center("f")
    xd, yd = center("d")
    xc, yc = center("c")

    def make_hand(dy8, dy12, dy4):
        lms = [(0.30, 0.20, 0.0)] * 21
        lms = list(lms)
        lms[0] = (0.30, 0.10, 0.0)
        # MCP knuckles: palm width = 120 px (0.12 * 1000)
        lms[2] = (xc / W, (yc - 60) / H, 0.0)
        lms[5] = (xf / W, (yf - 80) / H, 0.0)
        lms[9] = (xd / W, (yd - 80) / H, 0.0)
        lms[13] = ((xd - 40) / W, (yd - 80) / H, 0.0)
        lms[17] = ((xf - 120) / W, (yf - 80) / H, 0.0)
        # Tips:
        lms[4] = (xc / W, (yc - 20 + dy4) / H, 0.0)    # thumb over 'c' (non-space!)
        lms[8] = (xf / W, (yf - 24 + dy8) / H, 0.0)    # index over 'f' (stronger)
        lms[12] = (xd / W, (yd - 18 + dy12) / H, 0.0)  # middle over 'd' (weaker sympathetic)
        lms[16] = ((xd - 45) / W, (yd - 20) / H, 0.0)
        lms[20] = ((xf - 125) / W, (yf - 20) / H, 0.0)
        return HandSample("Left", lms, None, 0.95)

    seq_frames = [
        make_hand(0, 0, 0),
        make_hand(14, 10, 14),  # all 3 strike down on same frame
        make_hand(24, 18, 24),
        make_hand(24, 18, 24),  # all 3 arrest on same frame -> only 'f' wins!
    ]
    fired = []
    for i, hs in enumerate(seq_frames):
        for o in eng.update([hs], W, H, 10.0 + i * DT):
            if o.tapped_key is not None:
                fired.append(o.tapped_key.code)
    assert fired == ["f"], fired


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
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
