# Hologram Keyboard

A real-time, camera-tracked virtual QWERTY keyboard that turns a printed A4 template ([`assets/A4_Printable_QWERTY_Template.png`](assets/A4_Printable_QWERTY_Template.png)) and a standard RGB webcam into an interactive desk surface with synthesized click audio and optional OS keystroke injection (`pynput`).

Built as the computer-vision input prototype toward a Jarvis-style projected desk interface.

---

## Key Features

- **30 FPS Sharp Capture & Focus Lock:** Unlocks full `960×720` MJPG at `30.0 fps` on DirectShow webcams and runs an automatic Laplacian sharpness sweep (`CAMERA_FOCUS = "AUTO_LOCK"`) on the printed A4 page at startup so nearby laptop bezels or moving hands never blur the keys.
- **One-Key `[A]` Sub-Pixel Auto-Calibration:** Locates the 4 red corner bullseyes, fits 4 sub-pixel Huber lines along the outer black border, and automatically orients `1:TL -> 2:TR -> 3:BR -> 4:BL` across all 61 keys in `< 10 ms` (with a 4× zoom-loupe manual `[C]` mode as fallback).
- **3D Camera-Pose Parallax Compensation:** Recovers the 3D camera position from the 4-corner homography via SVD to pull elevated fingertip landmarks radially back onto the paper plane (`FINGER_PAD_HEIGHT_MM`), achieving **90.7% exact key localization** at the striking fingertip.
- **Scale-Invariant Strike-Apex-Rebound Engine:** Combines palm-width-normalized downward kinematics, exact bottom-out apex key capture, post-impact upward rebound confirmation (rejecting resting hand placements), chirality-proof spatial fingertip tracking (`0` label-flip glitches), and homography-scale air-hover suppression (`0` air-tap phantoms).
- **Adaptive Multi-Vendor GPU / CPU Acceleration:** Automatically detects **NVIDIA**, **AMD**, **Intel**, **Apple Silicon**, or **CPU-only** hosts, tests MediaPipe's `Delegate.GPU` with seamless fallback to XNNPACK SIMD `Delegate.CPU`, and micro-benchmarks OpenCV OpenCL `UMat` warps before enabling them.
- **Deterministic Offline Recording & Parameter Sweep:** Record labelled `phrase`, `rest`, and `air` landmark/video sessions once with [`scripts/record_session.py`](scripts/record_session.py) and evaluate or grid-sweep thresholds offline in seconds with [`scripts/replay_session.py`](scripts/replay_session.py).

---

## Repository Structure

```text
HoloGramKeyboard/
├── assets/
│   └── A4_Printable_QWERTY_Template.png   # 300-DPI printable A4 calibration template
├── data/                                   # Saved homography & offset state (git-ignored)
├── docs/
│   ├── BluePrint.pdf                       # Initial system architecture blueprint
│   ├── plan.md                             # Engineering log, phase benchmarks & v2 notes
│   └── future_enhancements/                # Next-gen hardware/sensor design drafts
├── hologram_keyboard/                      # Core Python package
│   ├── __init__.py
│   ├── __main__.py                         # `python -m hologram_keyboard` entrypoint
│   ├── app.py                              # Threaded capture, inference pipeline & HUD UI
│   ├── audio_feedback.py                   # Low-latency 18 ms synthesized click audio
│   ├── calibrator.py                       # Auto/manual homography & 3D pose parallax
│   ├── config.py                           # Camera, GPU, MediaPipe & tap-tuning settings
│   ├── gpu_accel.py                        # Multi-vendor GPU discovery & delegate routing
│   ├── hid_output.py                       # DRY_RUN / LOCAL_OS keyboard dispatcher
│   ├── layout_qwerty.py                    # Canonical 1000×400 61-key ANSI QWERTY layout
│   ├── tap_logic.py                        # Strike-apex-rebound tap state machine
│   └── tracker_rgb.py                      # MediaPipe HandLandmarker & spatial TapEngine
├── models/                                 # Auto-downloaded hand_landmarker.task (git-ignored)
├── scripts/                                # Developer, calibration, profiling & tuning CLIs
│   ├── diagnose_tap.py                     # Headless live tap & latency diagnostic summary
│   ├── generate_template.py                # Regenerates A4_Printable_QWERTY_Template.png
│   ├── profile_camera.py                   # Webcam resolution/FOURCC FPS benchmark
│   ├── profile_pipeline.py                 # Camera vs MediaPipe inference profiler
│   ├── record_session.py                   # Records labelled phrase / rest / air sessions
│   ├── replay_session.py                   # Offline accuracy scorer & --sweep optimizer
│   └── validate_setup.py                   # Headless environment & pipeline validator
├── sessions/                               # Recorded .jsonl + .mp4 sessions (git-ignored)
├── tests/                                  # Automated unit test suite (35 tests)
│   ├── run_all.py                          # Zero-dependency test runner
│   ├── test_gpu_accel.py                   # GPU vendor, delegate fallback & UMat parity tests
│   ├── test_replay.py                      # Session alignment & articulated-hand guard tests
│   └── test_tap_logic.py                   # State-machine, kinematics & auto-calibration tests
├── main.py                                 # Root launcher (`python main.py`)
├── pyproject.toml                          # PEP 621 package metadata & tool config
├── requirements.txt                        # Pinned Python dependencies
└── LICENSE                                 # MIT License
```

---

## Physical Setup Guide

1. **Print the Template:** Print [`assets/A4_Printable_QWERTY_Template.png`](assets/A4_Printable_QWERTY_Template.png) on A4 landscape paper at **100% scale** and tape the 4 corners flat to your desk.
2. **Position the Webcam:**
   - Mount an external or clip-on webcam **front-center** behind the top (number-row) edge of the printout facing back toward you (right-side-up), **`28–40 cm` above the desk**, angled **`45–60°` downward**.
   - Place the full printed keyboard (all 4 red corner bullseyes visible) in the **lower ~55–65%** of the camera frame, leaving the **upper ~35–45%** clear for your knuckles and wrists.
   - Use good overhead or desk lighting on your hands.

---

## Installation & Quickstart

```bash
# 1. Install pinned dependencies (Python 3.10 - 3.14 supported)
pip install -r requirements.txt

# 2. Run headless setup & hardware check (auto-downloads hand_landmarker.task on first run)
python scripts/validate_setup.py

# 3. Launch the Hologram Keyboard (either command works)
python main.py
python -m hologram_keyboard
```

*(Optional editable install: `pip install -e .` provides the `hologram-keyboard` CLI command.)*

### Runtime Controls (Focus either OpenCV window)

| Key | Action |
| :--- | :--- |
| **`A`** | **Auto-Calibrate** sub-pixel corners from the 4 red bullseyes (keep hands clear) |
| **`C`** | **Manual 4-Corner Calibration** (`1:TL -> 2:TR -> 3:BR -> 4:BL`, with 4× zoom loupe) |
| **`M`** | Toggle output mode between `DRY_RUN` (HUD preview only) and `LOCAL_OS` (OS keystrokes) |
| **`I` / `J` / `K` / `L`** | Fine-nudge canonical fingertip projection Up / Left / Down / Right (`±3 px`) |
| **`R`** | Reset manual `[IJKL]` projection offset to `(0, 0)` |
| **`Backspace`** | Clear the on-screen HUD typed preview strip |
| **`Q` / `ESC`** | Quit cleanly |

---

## GPU & Hardware Acceleration

Configured via `GPU_BACKEND` in [`hologram_keyboard/config.py`](hologram_keyboard/config.py):

- `"AUTO"` *(default)* — Probes **NVIDIA**, **AMD**, **Intel**, **Apple Silicon**, or **CPU-only** hardware; attempts MediaPipe's native `Delegate.GPU` (active on Linux OpenGL ES / macOS Metal) with automatic fallback to multi-threaded XNNPACK `Delegate.CPU` (e.g. on Windows wheels compiled without LiteRT GPU support); enables OpenCV OpenCL `UMat` warps only when startup micro-benchmarking beats CPU.
- `"CPU"` — Forces pure CPU execution everywhere (disables GPU delegate and OpenCL).
- `"GPU"` — Prefers GPU delegate + benchmark-gated OpenCL.
- `"OPENCL"` — Forces OpenCV OpenCL `UMat` perspective warps when OpenCL is available.

---

## Testing & Offline Evaluation

```bash
# Run the full 35-test automated suite (no webcam required)
python tests/run_all.py

# Record labelled ground-truth sessions for accuracy tuning
python scripts/record_session.py phrase 60
python scripts/record_session.py rest 20
python scripts/record_session.py air 20

# Score recorded sessions or run a multi-parameter threshold sweep
python scripts/replay_session.py sessions/*.jsonl
python scripts/replay_session.py sessions/*.jsonl --sweep
```

---

## Prototype Capabilities & Roadmap (v2)

- **What v1 Delivers:** `30 fps` low-latency (`~48 ms`) tracking, `90.7%` key-coordinate accuracy at the active finger, `0` air-hover phantom taps (`2–5 cm` above paper), and `0` chirality-swap glitches. For highest typing accuracy with a single RGB camera, type primarily with your index/middle fingers while keeping unused fingers slightly curled.
- **Physical Limit of Single-Camera RGB:** When all 8 fingers hover `~5 mm` over a flat sheet of paper and move downward together with the wrist, a single overhead RGB camera without a surface sensor cannot observe the final `3–5 mm` contact gap across co-moving fingers.
- **v2 Upgrade Path:** Pair this calibrated camera + spatial finger tracker with an **infrared grazing surface laser (`SENSOR_MODE = "IR_LASER"`)** or **desk piezo/acoustic contact trigger** for deterministic 10-finger touch-typing at `60+ WPM` (see [`docs/plan.md`](docs/plan.md)).
