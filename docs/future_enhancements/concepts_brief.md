# Hologram Keyboard — Phase 2: Jarvis Desk Interface & Sensor-Fusion Build

* **Author:** Sharath Chandra Rushi Kudikala
* **Date:** 2026-12-02

## Overview

Phase 2 evolves the Phase 1 A4 printed QWERTY sheet and 30 fps webcam prototype into a **Jarvis-style AI desk command interface and sensor-fusion build** with reliable `LOCAL_OS` typing, within a **$\le \$100$ extra hardware budget** (targeting **~\$63–\$70** for the sensing core).

Rather than trying to replace a daily-driver mechanical keyboard for sustained 60+ WPM prose, Phase 2 targets **reliable short-to-medium typing bursts (25–45+ WPM), rapid 1–2 finger command input, and near-zero phantom taps** (`<0.5%`). It achieves this by decoupling physical contact timing (AC-coupled piezo desk sensors on an RP2040) from key localization (a rigid overhead 120 fps camera), while keeping the visual surface pluggable so a flat desk display or short-throw projector can be added later without changing tap detection.

## Analysis

### 1. Why Phase 1 Struggles & What Changes in Phase 2
* **Phase 1 baseline (`sessions/*.jsonl`):** `5/86` correct (`8` wrong, `73` missed, `2` phantom) at 30 fps (`960x720` MJPG, `CAMERA_EXPOSURE = -5`), with ~39.4% 2-hand detection near frame borders.
* **Codebase throughput limits:** [`config.py`](../../hologram_keyboard/config.py) currently enforces `COOLDOWN_SECONDS = 0.22` and `HAND_COOLDOWN_S = 0.15` (capping each hand at 6.67 Hz), [`tracker_rgb.py`](../../hologram_keyboard/tracker_rgb.py) limits output to one tap per hand per frame with `THUMB_SPACE_ONLY = True`, and [`hid_output.py`](../../hologram_keyboard/hid_output.py) lacks `key_down`/`key_up` state for chorded or one-shot modifiers.
* **Impact-driven fusion:** An AC-coupled piezo sensor (`dF/dt`) ignores static resting hands (`ASDF JKL;`) and fires a `<1 ms` USB serial timestamp on real percussive taps. A 120 fps RAM ring buffer pairs with 40–60 fps MediaPipe tracking (plus interpolation/ROI lookup at `t_impact`) to resolve which fingertip struck which key.

### 2. Hardware Stack (~$63–$70 of $100 Budget)
* **120 fps Global-Shutter USB Camera (color preferred, or verified monochrome OV9281):** ~$38–$45 (eliminates 30 fps shutter smear; color avoids MediaPipe RGB skin-tone degradation, or IR-filtered monochrome if paired with 850 nm LED illumination later).
* **Rigid Overhead / Steep-Angle Desk Boom (~65°–75°):** ~$12 (locks homography calibration, cuts finger occlusion, removes border clipping, and shrinks perspective parallax).
* **2x 27 mm Brass Piezo Discs + 1 M$\Omega$ bleed resistors + thin typing mat:** ~$5 (Left/Right acoustic zones, immune to projected light).
* **RP2040 / Raspberry Pi Pico + hardware mute button:** ~$8 (10 kHz dual ADC, envelope/dead-time filtering, `<1 ms` USB CDC event packets, and a physical `DRY_RUN` / `LOCAL_OS` kill-switch).

### 3. `LOCAL_OS` Safety Interlocks & Modifier Ergonomics
1. **Active hand-in-zone gate:** Ignore piezo spikes unless at least one valid hand skeleton is over the calibrated keyboard quad.
2. **Piezo + vision coincidence window:** Require a piezo transient to match a downward-moving fingertip inside a key within a $\pm 20\text{ ms}$ clock-aligned window.
3. **Thump & cross-talk rejection:** Filter out long-duration (>20 ms) desk/palm bumps and apply short envelope dead-time between Left/Right channels.
4. **Hardware mute + gesture pause:** Physical RP2040 button plus a flat-palm or `FN+ESC` toggle between `DRY_RUN` and `LOCAL_OS`.
5. **Runaway burst limiter:** Auto-trip back to `DRY_RUN` if an impossible burst (>15 keys/s or repeated stuck key) occurs.
6. **Dual-semantics modifiers:** Holding a modifier while tapping another key sends a chord (`key_down`/`key_up`); tapping and lifting a modifier arms a one-shot modifier for 1–2 finger input.

### 4. Pluggable Surface Path (A4 Sheet -> Jarvis Display/Projector)
Keep the sensing pipeline independent of the visual surface:
* **Now:** Printed A4 QWERTY sheet ([`A4_Printable_QWERTY_Template.png`](../../assets/A4_Printable_QWERTY_Template.png)).
* **Later (outside the $100 sensing budget):** Swap in a flat desk tablet/portable USB-C monitor (zero keystone distortion, daylight-bright dynamic Jarvis HUD) or a short-throw DLP projector with `Canonical -> Projector` calibration.

## Goals vs. Non-Goals

* **In-Scope Goals:**
  * Evolve the Phase 1 codebase (`config.py`, `calibrator.py`, `tracker_rgb.py`, `tap_logic.py`, `hid_output.py`, `replay_session.py`) into a sensor-fused Jarvis desk keyboard.
  * Support 25–45+ WPM command/burst typing and rapid 1–2 finger input in `LOCAL_OS` mode with `<0.5%` phantom taps.
  * Stay under $100 for the sensing hardware stack (~$63–$70 target).
  * Extend `sessions/*.jsonl` and `replay_session.py` to log and replay `piezo_events` deterministically.
  * Implement `key_down`/`key_up` chords, one-shot modifiers, and 5-layer `LOCAL_OS` safety interlocks.
* **Out-of-Scope Non-Goals:**
  * Replacing a physical mechanical keyboard for sustained 60+ WPM long-form prose.
  * Buying a sub-$40 toy LCD projector or a $120–$250+ DLP projector inside the $100 Phase 2 budget.
  * Building the Jarvis LLM/voice assistant itself in this phase.

## Alternatives Weighed

* **Daily-Driver 60+ WPM Keyboard Replacement:** Rejected because a hard, flat desk with zero key travel and no tactile `F`/`J` bumps causes finger fatigue and forces visual focus regardless of tracking accuracy.
* **Dynamic Mini-Projector Inside $100 Budget:** Rejected because ~$65 is needed for the camera + boom + RP2040 piezo core, leaving ~$35—only enough for dim, long-throw toy LCD projectors that cannot focus on a desk in room light.
* **Static $20 Laser DOE QWERTY Emitter:** Deferred/rejected for Phase 2 because it only draws a fixed non-interactive grid and cannot display tap flashes, modifier states, or Jarvis UI overlays.
* **850 nm IR Laser Plane + IR Camera (~$63):** Rejected because resting hands on home row continuously break and shadow the laser sheet.
* **120 fps Camera Only (~$50):** Rejected because vision-only velocity arrest still confuses hovering/twitching fingers with real taps.

## Key Decisions & Staging for Next Steps

* **Selected Architecture:** Rigid overhead 120 fps camera + dual-zone RP2040 piezo contact sensor (~$63–$70) on the A4 sheet, with a pluggable surface layer for a future flat desk display or short-throw projector.
* **Open Technical Checks for `/egm-draft`:**
  1. Verify color vs. monochrome MediaPipe `hand_landmarker.task` accuracy before ordering the 120 fps camera SKU.
  2. Measure Left/Right piezo cross-talk and bounce decay on the target desk mat.
  3. Define `piezo_events` schema in `sessions/*.jsonl` and clock-offset calibration between USB serial and DirectShow.
* **Milestones:**
  1. **M1:** Overhead rigid mount + high-FPS camera verified in `sessions/*.jsonl` (>98% 2-hand detection).
  2. **M2:** RP2040 piezo bridge + `piezo_events` logging and replay in `replay_session.py`.
  3. **M3:** Per-finger impact-fusion state machine in `tap_logic.py` (removing `HAND_COOLDOWN_S` bottleneck).
  4. **M4:** `hid_output.py` chorded/one-shot modifiers + 5-layer `LOCAL_OS` safety interlock.
