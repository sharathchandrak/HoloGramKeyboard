# Hologram Keyboard — Completed Engineering Plan & Results

## 1. System Overview & Architecture
The **Hologram Keyboard** turns a printed A4 QWERTY sheet ([`assets/A4_Printable_QWERTY_Template.png`](../assets/A4_Printable_QWERTY_Template.png)) and an adjustable RGB webcam into a real-time (`~30 fps`) virtual keyboard with audio click feedback and optional OS keystroke injection (`pynput`).

### Core Modules
- [`hologram_keyboard/config.py`](../hologram_keyboard/config.py) — Centralized paths, camera capture, manual focus lock, `GPU_BACKEND`, and data-tuned strike/rebound/hover-height parameters.
- [`hologram_keyboard/gpu_accel.py`](../hologram_keyboard/gpu_accel.py) — Multi-vendor GPU discovery (`NVIDIA`, `AMD`, `INTEL`, `APPLE`, or CPU-only), MediaPipe `Delegate.GPU` -> `Delegate.CPU` (XNNPACK) automatic fallback, and startup micro-benchmark gating for OpenCV OpenCL `UMat` perspective warps.
- [`hologram_keyboard/calibrator.py`](../hologram_keyboard/calibrator.py) — Resolution-invariant homography, one-key `[A]` sub-pixel auto-calibration (4 red bullseyes + 1D Huber border-line intersections + spacebar orientation), 4× zoom loupe manual `[C]` calibration, SVD 3D camera-pose recovery (`_update_camera_pose`) for radial finger-pad parallax pullback (`FINGER_PAD_HEIGHT_MM`), and `local_px_per_cpx()` perspective scale estimation.
- [`hologram_keyboard/tracker_rgb.py`](../hologram_keyboard/tracker_rgb.py) — Symmetric 4-side replicated border padding (`DETECTION_BORDER_PAD = 0.12`), persistent spatial hand slots (`H0`, `H1`), persistent spatial nearest-neighbor fingertip tracks (`H{sid}_T{k}`), perspective palm-scale air-hover gate (`MAX_SURFACE_PALM_CPX`), 2-frame burst consolidation (`HAND_CONSOLIDATE_S`) with retracted-thumb veto, and display-only `OneEuroFilter`.
- [`hologram_keyboard/tap_logic.py`](../hologram_keyboard/tap_logic.py) — Scale-invariant palm-normalized 2D strike kinematics (`CAM_STRIKE_PALMS_S`, `REL_STRIKE_PALMS_S`), bottom-out apex key capture, post-impact upward rebound confirmation (`MIN_REBOUND_PALMS`), and tracking-glitch rejection.
- [`hologram_keyboard/app.py`](../hologram_keyboard/app.py) — Multi-threaded `ThreadedCamera` + `TapPipeline` worker (decoupling camera & inference from GUI), 1 ms Windows multimedia timer (`timeBeginPeriod(1)`), startup focus-sharpness sweep (`_lock_camera_focus`), cached static HUD overlay, live green calibration quad monitor, and HUD compute badge (`CPU` / `GPU:<VENDOR>` / `OCL:<VENDOR>+CPU`).
- [`scripts/record_session.py`](../scripts/record_session.py) & [`scripts/replay_session.py`](../scripts/replay_session.py) — Labelled ground-truth session recorder (`phrase`, `rest`, `air`) and deterministic offline replay + `--sweep` grid optimizer sharing the exact `TapEngine`.

---

## 2. Completed Enhancements by Phase

### Phase 1 — Sharp `960×720` @ 30 fps Capture, Focus Lock & Async Pipeline
1. **DirectShow MJPG 30 fps Unlock (`FRAME_WIDTH = 960, FRAME_HEIGHT = 540`, `CAMERA_EXPOSURE = -5`):**
   - Requesting `1280x720` or `960x720` directly caused the USB2 webcam driver to select uncompressed YUY2 at `3.3 fps`; requesting `960x540` with MJPG makes the driver deliver full **`960x720` MJPG at `30.0 fps`** (3× the pixels of `640x360`).
2. **500× Sharpness Fix (`CAMERA_FOCUS = "AUTO_LOCK"`):**
   - Continuous autofocus (`AUTOFOCUS = 1`) was locking onto the nearby laptop palmrest (~12 cm, `focus = 475`), blurring the A4 template and fingertips 500× (Laplacian variance `5.1` vs `2607.2` at `focus = 280`).
   - Added `_lock_camera_focus()` in [`hologram_keyboard/app.py`](../hologram_keyboard/app.py) to locate the bright A4 page ROI at startup, sweep manual focus to peak Laplacian sharpness, and lock `AUTOFOCUS = 0` at 30.0 fps (`99.7%` MediaPipe hand confidence).
3. **Low-Latency Threaded Pipeline & Raw Signal Differentiation:**
   - Decoupled capture (`ThreadedCamera`), inference + audio/HID (`TapPipeline`), and OpenCV rendering, cutting capture-to-display latency from `145 ms` to **`48 ms`** and `cv2.waitKey(1)` from `10.1 ms` to **`1.9 ms`**.
   - Moved `OneEuroFilter` to HUD display dots only so raw coordinates feed `update_tap_state()` without attenuating frame-1 strike velocity.

| Phase 1 Metric | Initial Baseline | After Phase 1 |
|---|---|---|
| Camera stream | `3.3 fps` (YUY2 fallback, blurry AF `lap_var=5.1`) | **`30.0 fps`** (`960x720` MJPG, locked focus `lap_var=2607`) |
| Pipeline throughput | `5.2 fps` | **`~27–30 fps`** |
| Capture -> display latency | avg `145 ms`, p90 `320 ms` | **avg `48 ms`, p90 `78 ms`** |
| `cv2.waitKey(1)` overhead | `10–15 ms` | **`1.9 ms`** |

---

### Phase 1b & Phase 2 — Sub-Pixel Auto-Calibration & Data-Driven Tap Accuracy
1. **One-Key `[A]` Sub-Pixel Auto-Calibration ([`hologram_keyboard/calibrator.py`](../hologram_keyboard/calibrator.py)):**
   - Finds the 4 red bullseyes inside the A4 page hull, fits 4 sub-pixel Huber lines along the 10 px black outer border, and auto-orients `1:TL -> 2:TR -> 3:BR -> 4:BL` via the number-row vs spacebar edge signature (`< 0.3 px` alignment across all 61 keys).
   - Recovers 3D camera pose (`cx=461, cy=-938, cz=300 mm`, `46.7°` front-center elevation) to apply radial finger-thickness parallax pullback (`FINGER_PAD_HEIGHT_MM = 10.5`), yielding **90.7% (`39/43`)** exact key mapping at the true striking fingertip.
2. **Symmetric Border Padding & Chirality-Proof Spatial Tracking ([`hologram_keyboard/tracker_rgb.py`](../hologram_keyboard/tracker_rgb.py)):**
   - `DETECTION_BORDER_PAD = 0.12` keeps edge-entering palms inside BlazePalm's anchor boxes (**99.8–100%** hand lock across front-center sessions).
   - On top-entering hands, MediaPipe flipped `Left`/`Right` handedness 93 times across two phrase sessions (`8 <-> 20`, `12 <-> 16`). Replacing landmark-ID state keys with spatial nearest-neighbor fingertip tracks (`H{sid}_T{k}`) + palm-scale continuity smoothing reduced **tracking glitches from `193 -> 0`**.
3. **Perspective Air-Hover Gate & Strike-Apex-Rebound Engine ([`hologram_keyboard/tap_logic.py`](../hologram_keyboard/tap_logic.py)):**
   - `MAX_SURFACE_PALM_CPX = 351.0` compares apparent palm size against local paper homography scale (`local_px_per_cpx`), eliminating **`22 -> 0` (-100%)** air-tap phantoms when hovering 2–5 cm above the paper.
   - Captures `apex_key` at exact bottom-out and requires post-impact upward rebound (`MIN_REBOUND_PALMS = 0.045` within `0.14 s`) so resting hand placements don't trigger keys, paired with 2-frame burst consolidation (`HAND_CONSOLIDATE_S = 0.075`), retracted-thumb veto, and outer modifier guard (`MODIFIER_SENSITIVITY_MULT = 1.45`).

| Front-Center Replay Metric (`scripts/replay_session.py`) | Front-Center Baseline | After Phase 2 |
|---|---|---|
| Hand tracking @ ~29.5 fps | 99.8–100% (`193` glitches) | **99.8–100% (`0` glitches)** |
| `air` session (20 s, 0 expected) | 22 phantom taps | **0 phantom taps (-100%)** |
| `rest` session (20 s, 0 expected) | 1 phantom tap | **2 phantom taps** |
| `phrase` correct keys (86 total) | 13 / 86 | **27 / 86 (+108%)** |
| `phrase` missed keys | 45 | **21 (-53%)** |
| Total errors across all 4 sessions | 96 | **62 (-35%)** |

---

### Phase 3 — Multi-Vendor GPU Detection & Adaptive Fallback ([`hologram_keyboard/gpu_accel.py`](../hologram_keyboard/gpu_accel.py))
1. **Cross-Vendor Hardware Probe (`probe_gpu_environment`):**
   - Automatically detects **NVIDIA** (`nvidia-smi` name, driver, VRAM + OpenCL), **AMD Radeon** (OpenCL / Windows CIM), **Intel Arc & Iris** (OpenCL / Windows CIM), **Apple Silicon** (macOS `arm64` Metal), optional **ONNX Runtime** providers (`CUDA`, `DirectML`, `ROCm`, `CoreML`, `OpenVINO`), or **CPU-only** environments without external required packages.
2. **MediaPipe GPU Delegate with Safe CPU Fallback (`create_hand_landmarker_with_fallback`):**
   - Attempts `BaseOptions.Delegate.GPU` + 1-frame warm-up inference whenever `GPU_BACKEND` is `"AUTO"` / `"GPU"` (succeeding natively on Linux OpenGL ES and macOS Metal).
   - Cleanly catches `NotImplementedError` on Windows `mediapipe` wheels compiled without LiteRT GPU support and falls back to multi-threaded XNNPACK SIMD CPU (`~24–26 ms` 2-hand inference, fitting inside the `33.3 ms` 30 fps camera budget).
3. **Benchmark-Gated OpenCV OpenCL `UMat` Warps:**
   - Benchmarks `cv2.UMat` vs CPU `warpPerspective` at startup (`1.19 ms` CPU vs `3.00 ms` PCIe `UMat` on GTX 1060 at `960x720`) so `AUTO` mode only enables `UMat` on devices (such as unified-memory iGPUs or high-res streams) where it actually beats CPU, while `GPU_BACKEND = "OPENCL"` or `"CPU"` allows explicit override.
   - Measured startup log on target host:
     `[GPU] Hardware: NVIDIA (NVIDIA GeForce GTX 1060, 6144 MiB, drv 582.78, OpenCL=True) | Inference: XNNPACK-CPU (MediaPipe wheel built without GPU delegate) | Warp: CPU (1.19ms vs OpenCL-UMat 3.00ms)`

---

## 3. Verification Suite & Known Physical Ceiling (v2 Roadmap)
- **Automated Tests (35/35 passing via `python tests/run_all.py`):**
  - [`tests/test_tap_logic.py`](../tests/test_tap_logic.py) — **25/25 passed** (state machine, depth guards, palm kinematics, rebound vs settling rest, inter-key snapping, 180° perspective auto-calibration).
  - [`tests/test_replay.py`](../tests/test_replay.py) — **6/6 passed** (alignment scoring, parameter overrides, articulated-hand sympathetic suppression & thumb guard).
  - [`tests/test_gpu_accel.py`](../tests/test_gpu_accel.py) — **4/4 passed** (NVIDIA/AMD/Intel/Apple/no-GPU vendor detection, GPU delegate selection & LiteRT CPU fallback, OpenCL `UMat` vs CPU pixel parity, live tracker modes).
- **Single-RGB-Camera Physical Limit & v2 Recommendation:**
  - While **2D key-coordinate accuracy is 90.7% (`39/43`)**, a single overhead RGB camera without a surface sensor cannot see the last 3–5 mm of vertical air gap when all 8 fingers hover low over the paper and dip down together with the wrist (~58% single-finger disambiguation among co-moving fingers).
  - **Best v1 usage:** type with index/middle fingers while keeping unused fingers slightly curled, with good desk lighting on the hands.
  - **v2 hardware upgrade:** pair the existing 90.7%-accurate camera homography + spatial tracker with a **grazing IR line laser (`SENSOR_MODE = "IR_LASER"`)** or **desk piezo/acoustic contact trigger** for deterministic 10-finger surface contact timing.
