# Hologram Keyboard — Phase 2: Jarvis Desk Interface & Sensor-Fusion Build

*   **Author:** Sharath Chandra Rushi Kudikala
*   **Status:** Draft
*   **Date:** 2026-12-02

--------------------------------------------------------------------------------

## Overview

Phase 2 evolves the Phase 1 A4 printed QWERTY sheet and 30 fps webcam prototype into a **Jarvis-style AI desk command interface and sensor-fusion build** capable of reliable `LOCAL_OS` typing, within a **$\le \$100$ extra hardware budget** (targeting **~\$63–\$70** for the sensing core).

Instead of guessing when a finger hits the surface from noisy 30 fps velocity drops, Phase 2 separates **when** a tap happens from **where** it happens: an AC-coupled piezo contact sensor on the typing surface detects the exact millisecond of physical impact, while a rigid overhead 120 fps camera tracks which fingertip landed on which key. The visual surface remains pluggable so development continues on the printed A4 sheet now and can swap to a flat desk display or short-throw projector later without changing tap detection.

## The Problem

Phase 1 proved the end-to-end capture, homography calibration, HUD, and offline replay pipeline, but offline scoring on `sessions/*.jsonl` shows **`5/86` correct (`8` wrong, `73` missed, `2` phantom)**. Three root causes block reliable `LOCAL_OS` typing:

1. **Single-RGB contact ambiguity:** A single RGB camera cannot directly sense whether a fingertip touched the desk or stopped 3 mm above it. Tuning for light taps causes phantom keystrokes when fingers hover or shift on home row; tuning to reject resting/air motion drops real fast strikes.
2. **30 fps motion blur & hardcoded throughput caps:** At `TARGET_FPS = 30` and `CAMERA_EXPOSURE = -5` (~31 ms shutter), fast strikes smear across 1–2 frames. On top of that, `config.py` caps each hand at `HAND_COOLDOWN_S = 0.15` (6.67 Hz max), `tracker_rgb.py` allows at most one tap per hand per frame (`THUMB_SPACE_ONLY = True`), and border clipping drops 2-hand detection to ~39.4%.
3. **Unsafe and incomplete `LOCAL_OS` output:** `hid_output.py` only emits instantaneous press-and-release calls (no `key_down`/`key_up` chords or one-shot modifiers), and there are no safety interlocks to prevent accidental keystrokes from desk bumps, resting palms, or runaway bursts when `OUTPUT_MODE = "LOCAL_OS"`.

## Goals

*   **Reliable `LOCAL_OS` burst & command typing:** Support sustained 25–45+ WPM command/burst typing and rapid 1–2 finger input with `<0.5%` phantom taps and `<25 ms` end-to-end feedback latency.
*   **Stay within the \$100 hardware budget:** Keep the sensing core (120 fps camera, rigid overhead mount, 2x piezo discs, typing mat, RP2040, physical mute button) at ~\$63–\$70.
*   **Zero home-row false triggers:** Allow fingers to rest naturally on `ASDF JKL;` between bursts without generating phantom taps.
*   **Full modifier & chord support:** Support both held chords (`Shift+A`, `Ctrl+C`, `Alt+Tab`) for two-handed typing and one-shot sticky modifiers for 1–2 finger input.
*   **Multi-layer `LOCAL_OS` safety:** Prevent accidental OS keystrokes from desk bumps, wrist thumps, or off-sheet hand movement, with a hardware mute switch.
*   **Deterministic offline replay:** Extend `sessions/*.jsonl` and `replay_session.py` to record and score piezo impact events alongside camera frames.
*   **Pluggable visual surface:** Keep tap detection independent of the A4 sheet so a flat desk display or short-throw projector can be plugged in later.

## Non-Goals

*   Replacing a physical mechanical keyboard for sustained 60+ WPM long-form prose.
*   Buying a sub-\$40 toy LCD projector or a \$120–\$250+ short-throw DLP projector inside the \$100 Phase 2 budget.
*   Building the Jarvis LLM/voice assistant itself in this phase.
*   Supporting multi-surface or moving-camera auto-recalibration during active typing (camera pose is locked by a rigid mount).

## Open Questions

*   **Question 1 (Camera SKU: Color vs. Monochrome):** Many budget OV9281 120 fps USB modules are monochrome (Y8), whereas MediaPipe `hand_landmarker.task` is trained on RGB. Does MediaPipe maintain >98% 2-hand landmark accuracy on monochrome Y8 frames, or should we select a color 60–120 fps global/fast-shutter module (or test both before finalizing the BOM)?
*   **Question 2 (Piezo Cross-Talk & Mat Isolation):** On a shared desk mat, how much mechanical ringing leaks between the Left and Right piezo discs on firm strikes, and what dead-time / mat material prevents double-bounce without masking 80 ms same-hand rolls?
*   **Question 3 (USB Clock Alignment):** What is the measured latency jitter between RP2040 USB CDC serial packets and DirectShow camera frame timestamps (`t_cap`), and is a $\pm 20\text{ ms}$ sliding fusion window tight enough to separate rapid sequential taps?

## Critical User Journeys (CUJs)

### CUJ 1: Two-Handed Burst Typing & Home-Row Rest in `LOCAL_OS`
*   **Given**: The overhead camera is calibrated to the A4 sheet, the RP2040 piezo bridge is connected, `OUTPUT_MODE = "LOCAL_OS"`, and the hardware mute switch is armed.
*   **When**: The user rests all fingers on `ASDF JKL;`, pauses for 5 seconds, then types a 35 WPM command with `Shift+A` and `Ctrl+C`, and rests again.
*   **Then**: Resting produces zero keystrokes; each strike produces a `<25 ms` audio click and green HUD flash; `Shift+A` and `Ctrl+C` dispatch as proper `key_down`/`key_up` chords to the focused OS window; and returning to rest produces zero phantom taps.

### CUJ 2: Rapid 1–2 Finger Jarvis Input with One-Shot Modifiers
*   **Given**: The user is standing or leaning over the desk using 1–2 fingers without anchoring on home row.
*   **When**: The user taps `Shift` and lifts, then taps `j`, followed by rapid single-finger taps for a short command.
*   **Then**: The `Shift` tap arms a one-shot modifier (highlighted on the HUD) and applies `Shift` to `j` (`J`), then clears automatically; rapid 1–2 finger taps register without `HAND_COOLDOWN_S` dropping consecutive strikes.

### CUJ 3: Accidental Input & Desk-Bump Protection
*   **Given**: `OUTPUT_MODE = "LOCAL_OS"` is active.
*   **When**: The user bumps the desk with an elbow, drops a mug near the mat, or taps in the air 2 cm above the paper without touching it.
*   **Then**: Desk bumps without a matching downward fingertip in the calibrated quad are rejected; air taps without a piezo transient are rejected; and pressing the physical RP2040 mute button immediately drops output to `DRY_RUN`.
