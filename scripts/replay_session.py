"""Replay recorded sessions through the tap engine and score accuracy.

    python replay_session.py sessions/*.jsonl              # score current config
    python replay_session.py sessions/*.jsonl -v           # list every tap
    python replay_session.py sessions/*.jsonl --sweep      # rank threshold settings
    python replay_session.py sessions/*.jsonl --set DEPTH_ARM_FRAMES=2 --set DEPTH_AWAY_RATE=0.3

Scoring per session mode (see record_session.py):
    phrase : fired keys are aligned to the phrase (edit distance) ->
             correct / wrong key / missed / phantom (extra) taps
    rest   : every fired tap is a phantom
    air    : every fired tap is a phantom
Errors = wrong + missed + phantom. Lower is better.

Replay uses the same TapEngine and tap_logic code as the live app, with the
calibration that was active when the session was recorded.
"""
import argparse
import glob
import itertools
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from hologram_keyboard import tap_logic, layout_qwerty
from hologram_keyboard.calibrator import HomographyCalibrator
from hologram_keyboard.tracker_rgb import HandSample, TapEngine

# Parameter grid for --sweep. Each entry is a full combination of overrides.
SWEEP_GRID = {
    "CAM_STRIKE_PALMS_S": [0.70, 0.90],
    "MIN_STROKE_DROP_PALMS": [0.115, 0.130],
    "MIN_REBOUND_PALMS": [0.035, 0.045, 0.055],
    "MAX_SURFACE_PALM_CPX": [349.0, 353.0],
    "FINGER_PAD_HEIGHT_MM": [9.5, 10.5, 12.0],
}
# Extra combos testing the legacy depth/canonical gate for comparison.
SWEEP_NO_DEPTH = {
    "USE_PALM_KINEMATICS": [False],
    "DEPTH_AWAY_RATE": [0.2, 0.35],
    "DEPTH_ARM_FRAMES": [1, 2],
    "CONFIRM_FRAMES": [1, 2],
}


@dataclass
class Session:
    path: str
    meta: dict
    frames: List[dict]

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    @property
    def mode(self) -> str:
        return self.meta.get("mode", "?")


@dataclass
class ReplayResult:
    taps: List[Tuple[float, str, str]] = field(default_factory=list)  # (t_rel, uid, code)
    strikes: int = 0
    glitches: int = 0


@dataclass
class Score:
    correct: int = 0
    wrong: int = 0
    missed: int = 0
    phantom: int = 0
    target: int = 0

    @property
    def errors(self) -> int:
        return self.wrong + self.missed + self.phantom

    def __iadd__(self, o: "Score"):
        self.correct += o.correct
        self.wrong += o.wrong
        self.missed += o.missed
        self.phantom += o.phantom
        self.target += o.target
        return self


def load_session(path: str) -> Session:
    meta, frames = None, []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("type") == "meta":
                meta = rec
            elif rec.get("type") == "frame":
                frames.append(rec)
    if meta is None:
        raise ValueError(f"{path}: no meta record")
    return Session(path, meta, frames)


class _CachedCalibrator(HomographyCalibrator):
    """Memoizes camera->canonical so parameter sweeps don't redo the homography."""

    def __init__(self, base: HomographyCalibrator):
        super().__init__(load_saved=False)
        self.__dict__.update(base.__dict__)
        self._cache: Dict[Tuple[float, float, float], Optional[Tuple[float, float]]] = {}
        self._scale_cache: Dict[Tuple[int, int], float] = {}

    def camera_to_canonical(self, u, v, height_mm: float = 0.0):
        k = (u, v, height_mm)
        r = self._cache.get(k)
        if r is None and k not in self._cache:
            r = super().camera_to_canonical(u, v, height_mm=height_mm)
            self._cache[k] = r
        return r

    def local_px_per_cpx(self, u: float, v: float) -> float:
        k = (int(round(u)), int(round(v)))
        r = self._scale_cache.get(k)
        if r is None:
            r = super().local_px_per_cpx(u, v)
            self._scale_cache[k] = r
        return r


_CAL_CACHE: Dict[str, _CachedCalibrator] = {}


def _calibrator_for(session: Session) -> _CachedCalibrator:
    cal = _CAL_CACHE.get(session.path)
    if cal is None:
        base = HomographyCalibrator.from_state(session.meta["calibration"])
        w, h = session.meta["frame_size"]
        base.set_frame_shape((h, w, 3))
        cal = _CachedCalibrator(base)
        _CAL_CACHE[session.path] = cal
    return cal


def _apply_overrides(overrides: Dict[str, object]) -> Dict[str, object]:
    old = {}
    for k, v in overrides.items():
        if not hasattr(tap_logic, k):
            raise KeyError(f"tap_logic has no parameter {k}")
        old[k] = getattr(tap_logic, k)
        setattr(tap_logic, k, v)
    return old


def replay(session: Session, overrides: Optional[Dict[str, object]] = None) -> ReplayResult:
    overrides = overrides or {}
    old = _apply_overrides(overrides)
    try:
        keys = layout_qwerty.build_qwerty_layout()
        engine = TapEngine(_calibrator_for(session), keys)
        w, h = session.meta["frame_size"]
        res = ReplayResult()
        prev_label: Dict[str, str] = {}
        t0 = session.frames[0]["t"] if session.frames else 0.0
        for fr in session.frames:
            hands = [
                HandSample(
                    hd["handedness"],
                    [tuple(p) for p in hd["landmarks"]],
                    [tuple(p) for p in hd["world"]] if hd.get("world") else None,
                    hd.get("score", 1.0),
                )
                for hd in fr["hands"]
            ]
            for o in engine.update(hands, w, h, fr["t"]):
                if o.state_label == tap_logic.STRIKING and prev_label.get(o.finger_uid) != tap_logic.STRIKING:
                    res.strikes += 1
                prev_label[o.finger_uid] = o.state_label
                if o.tapped_key is not None:
                    res.taps.append((fr["t"] - t0, o.finger_uid, o.tapped_key.code))
        t_last = (session.frames[-1]["t"] - t0) if session.frames else 0.0
        for o in engine.flush():
            if o.tapped_key is not None:
                res.taps.append((t_last, o.finger_uid, o.tapped_key.code))
        res.glitches = sum(fs.glitch_count for fs in engine.finger_states.values())
        return res
    finally:
        _apply_overrides(old)


def phrase_to_codes(phrase: str, valid_codes) -> List[str]:
    codes = []
    for ch in phrase:
        code = "space" if ch == " " else ch.lower()
        if code in valid_codes:
            codes.append(code)
    return codes


def align(target: List[str], fired: List[str]):
    """Edit-distance alignment. Returns (Score, ops) where ops is a list of
    (op, expected, fired) with op in {'ok','wrong','missed','phantom'}."""
    n, m = len(target), len(fired)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = d[i - 1][j - 1] + (0 if target[i - 1] == fired[j - 1] else 1)
            d[i][j] = min(sub, d[i - 1][j] + 1, d[i][j - 1] + 1)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if target[i - 1] == fired[j - 1] else 1):
            ops.append(("ok" if target[i - 1] == fired[j - 1] else "wrong", target[i - 1], fired[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("missed", target[i - 1], None))
            i -= 1
        else:
            ops.append(("phantom", None, fired[j - 1]))
            j -= 1
    ops.reverse()
    s = Score(target=n)
    for op, _, _ in ops:
        if op == "ok":
            s.correct += 1
        elif op == "wrong":
            s.wrong += 1
        elif op == "missed":
            s.missed += 1
        else:
            s.phantom += 1
    return s, ops


def score_session(session: Session, res: ReplayResult):
    fired = [code for _, _, code in res.taps]
    if session.mode == "phrase" and session.meta.get("phrase"):
        valid = {k.code for k in layout_qwerty.build_qwerty_layout()}
        return align(phrase_to_codes(session.meta["phrase"], valid), fired)
    s = Score(phantom=len(fired))
    return s, [("phantom", None, c) for c in fired]


def _fmt_score(s: Score) -> str:
    tgt = f"/{s.target}" if s.target else ""
    return (f"correct {s.correct:3d}{tgt}  wrong {s.wrong:3d}  missed {s.missed:3d}  "
            f"phantom {s.phantom:3d}  | errors {s.errors:3d}")


def evaluate(sessions: List[Session], overrides=None, verbose=False) -> Score:
    total = Score()
    for sess in sessions:
        res = replay(sess, overrides)
        s, ops = score_session(sess, res)
        total += s
        if verbose is not None:
            print(f"  {sess.name:38s} [{sess.mode:6s}] {_fmt_score(s)}  "
                  f"(strikes {res.strikes}, glitches {res.glitches})")
        if verbose:
            op_iter = iter([o for o in ops if o[0] != "missed"])
            for t, uid, code in res.taps:
                op = next(op_iter, ("?", None, code))
                tag = {"ok": "OK", "wrong": f"WRONG (expected {op[1]})", "phantom": "PHANTOM"}.get(op[0], op[0])
                print(f"      t={t:6.2f}s  {uid:10s} -> {code:10s} {tag}")
            missed = [o[1] for o in ops if o[0] == "missed"]
            if missed:
                print(f"      missed: {' '.join(missed)}")
    return total


def _grid(spec: Dict[str, list]):
    names = list(spec)
    for values in itertools.product(*(spec[n] for n in names)):
        yield dict(zip(names, values))


def sweep(sessions: List[Session], top: int = 12):
    combos = list(_grid(SWEEP_GRID)) + list(_grid(SWEEP_NO_DEPTH))
    print(f"Sweeping {len(combos)} settings over {len(sessions)} session(s)...")
    baseline = evaluate(sessions, None, verbose=None)
    t0 = time.time()
    rows = []
    for i, combo in enumerate(combos, 1):
        rows.append((evaluate(sessions, combo, verbose=None), combo))
        if i % 25 == 0:
            print(f"  {i}/{len(combos)} ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r[0].errors, r[0].phantom, -r[0].correct))
    print(f"\nCurrent config: {_fmt_score(baseline)}")
    print(f"\nTop {top} settings (fewest errors first):")
    for s, combo in rows[:top]:
        params = ", ".join(f"{k}={v}" for k, v in combo.items())
        print(f"  {_fmt_score(s)}  <- {params}")
    return rows


def _parse_value(text: str):
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    try:
        return int(text)
    except ValueError:
        return float(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="session .jsonl files (globs allowed)")
    ap.add_argument("-v", "--verbose", action="store_true", help="list every fired tap")
    ap.add_argument("--sweep", action="store_true", help="grid-search tap thresholds")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="override a tap_logic parameter for this replay")
    args = ap.parse_args()

    paths = []
    for pat in args.files:
        paths.extend(sorted(glob.glob(pat)) or [pat])
    sessions = [load_session(p) for p in paths if p.endswith(".jsonl")]
    if not sessions:
        print("No sessions found.")
        return 1

    overrides = {}
    for item in args.set:
        k, _, v = item.partition("=")
        overrides[k.strip()] = _parse_value(v.strip())

    if args.sweep:
        sweep(sessions)
    else:
        label = ", ".join(f"{k}={v}" for k, v in overrides.items()) or "current config"
        print(f"Replaying {len(sessions)} session(s) with {label}:")
        total = evaluate(sessions, overrides, verbose=args.verbose)
        print(f"\nTOTAL: {_fmt_score(total)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
