import os

# Camera Settings
# Measured on the target machine (DirectShow, MJPG requested):
#   request 960x720  -> driver picks uncompressed YUY2 960x720 -> 3-4 fps (USB2-bound)
#   request 960x540  -> driver delivers 960x720 MJPG           -> 30 fps   <- use this
#   request 1280x720 -> 3.3 fps (any format)
#   request 640x480  -> 30 fps
# So we REQUEST 960x540 and receive 960x720 frames (full 4:3 FOV, 3x the pixels
# of 640x360) at the camera's 30 fps ceiling. Everything downstream uses the
# actual frame size, never these numbers.
# MediaPipe resizes internally (192/224 px model inputs), so inference cost is
# almost independent of capture resolution.
CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540
CAMERA_USE_MJPG = True
TARGET_FPS = 30
# Exposure (DirectShow log2 seconds: -5 = 1/32 s, -6 = 1/64 s). Measured at
# 960x720 MJPG: -5 -> 30 fps, mean brightness 79/255; -6 -> 28-30 fps but only
# 46/255 (dark, noisy: hurts clarity and hand detection). Auto exposure drops
# the camera to ~16 fps indoors. Set None to leave the driver on auto.
CAMERA_EXPOSURE = -5
# Optional digital brightness offset (driver range here: up to 64). It only
# lifts the image digitally (less contrast); prefer more room light. None = default.
CAMERA_BRIGHTNESS = None
# Webcam focus control: continuous autofocus (None) tends to lock onto a nearby
# laptop palmrest/bezel (~12 cm, focus=475), blurring the keyboard paper 500x
# (Laplacian var 5 vs 2600 at focus=280). "AUTO_LOCK" sweeps manual focus once on
# startup to peak sharpness on the bright A4 page and locks AUTOFOCUS=0 at 30 fps;
# an int (e.g. 280) sets manual focus directly.
CAMERA_FOCUS = "AUTO_LOCK"

# Canonical Top-Down Keyboard Coordinate Space (Pixels)
CANONICAL_WIDTH = 1000
CANONICAL_HEIGHT = 400

# Repository Paths & Persistence
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(PROJECT_ROOT, "assets")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
SESSIONS_DIR = os.path.join(PROJECT_ROOT, "sessions")

TEMPLATE_FILE = os.path.join(ASSETS_DIR, "A4_Printable_QWERTY_Template.png")
HAND_MODEL_FILE = os.path.join(MODELS_DIR, "hand_landmarker.task")
CALIBRATION_FILE = os.path.join(DATA_DIR, "calibration_matrix.npy")
CALIBRATION_META_FILE = os.path.join(DATA_DIR, "calibration_meta.json")

# Operating Modes
SENSOR_MODE = "RGB_WEBCAM"   # Future: "IR_LASER"
OUTPUT_MODE = "DRY_RUN"      # "DRY_RUN" (HUD/Console only) or "LOCAL_OS" (pynput typing)
# Hardware / GPU Acceleration Mode:
#   "AUTO"   -> detect GPU vendor (NVIDIA / AMD / Intel / Apple), try MediaPipe GPU
#               delegate with automatic XNNPACK-CPU fallback, and enable OpenCV
#               OpenCL UMat warps only if startup micro-benchmark beats CPU.
#   "CPU"    -> force pure CPU everywhere (disables GPU delegate & OpenCL).
#   "GPU"    -> prefer MediaPipe GPU delegate + benchmark-gated OpenCL.
#   "OPENCL" -> force OpenCV OpenCL UMat perspective warps when OpenCL is available.
GPU_BACKEND = "AUTO"

# MediaPipe Hands Configuration
MAX_NUM_HANDS = 2
MODEL_COMPLEXITY = 1
# Measured on real session videos: palms/wrists entering near any frame border
# drop BlazePalm confidence to ~0.25-0.40. Symmetric replicated border padding
# (12% on all 4 sides) + 0.25 confidence increased 2-hand detection >5x and cut
# CPU inference time by 27% by keeping MediaPipe locked in ROI tracking regardless
# of whether the webcam sits front-center, overhead, or to the side.
MIN_DETECTION_CONFIDENCE = 0.25
MIN_TRACKING_CONFIDENCE = 0.25
DETECTION_BORDER_PAD = 0.12

# Fingertip Landmark Indices (Thumb, Index, Middle, Ring, Pinky)
FINGERTIP_IDS = [4, 8, 12, 16, 20]

# ---------------------------------------------------------------------------
# Tap Detection Heuristic Tuning (RGB Impact-Arrest State Machine)
#
# Geometry note: the homography is only accurate ON the paper plane. A finger
# hovering above the paper projects to a different canonical point (parallax),
# so a tap is confirmed at the IMPACT position (finger at rest on the plane),
# never at its pre-strike hover position.
#
# All velocities are canonical pixels per SECOND, computed from the real time
# delta between frames, so thresholds are frame-rate independent.
# Reference: at 30 fps, 600 px/s == 20 px/frame.
# ---------------------------------------------------------------------------
TAP_VEL_PX_S = 600.0        # Downward canonical speed that arms a strike
STOP_VEL_PX_S = 135.0       # Speed that counts as "impact arrest" (finger resting)
ARM_DRIFT_PX_S = 300.0      # Max lateral speed allowed while striking
STOP_DRIFT_PX_S = 135.0     # Max lateral speed allowed while confirming
RELEASE_VEL_PX_S = 450.0    # Upward (lift) speed that cancels an armed strike
STRIKE_TIMEOUT_S = 0.35     # Max time between arming and the required impact stop
CONFIRM_FRAMES = 1          # Resting frames inside the impact key to confirm the tap.
                            # 1 = fire on the FIRST rest frame after landing (~33 ms
                            # at 30 fps). 2 doubled latency and cancelled quick pecks
                            # that lift before the third post-landing frame.
COOLDOWN_SECONDS = 0.22     # Per-finger debounce cooldown (220 ms)
STALE_AFTER_S = 0.15        # Base motion-history timeout; the tracker raises this
                            # adaptively (2.5x measured frame interval, capped at
                            # 0.6 s) so slow camera pipelines still work.
MIN_FRAME_DT_S = 0.008      # Ignore near-simultaneous frames for motion purposes:
                            # buffered delivery can produce two frames ~1 ms apart,
                            # whose dt clamp would otherwise yield absurd velocities.

# One-Euro adaptive smoothing for fingertip coordinates. DISPLAY ONLY (the HUD
# dots). Tap detection uses the raw signals: filtering before differentiation
# attenuated the first strike frame by >50% (missed taps) and dragged the impact
# position back toward the parallax-shifted hover point (taps landing "off").
ONE_EURO_MIN_CUTOFF_XY = 3.0
ONE_EURO_BETA_XY = 0.015

# MediaPipe WORLD-landmark depth corroboration for arming taps (ON by default).
# This is the geometry-invariant strike signal: a downward desk tap always
# moves the fingertip AWAY from the camera, regardless of camera placement.
# World landmarks are in meters (hand-center origin); smaller z = closer to
# the camera, so a downward tap INCREASES z.
#
# Why this matters: the projected (canonical) motion of a downward tap points
# toward the camera's nadir. With a side-mounted camera low over the desk, that
# is mostly canonical +/-X with a huge lateral slide, so the vy-based trigger
# (which also enforces the anti-sweep lateral guard) can never arm. Depth has
# no such coupling, so it is the reliable primary trigger; the vy path remains
# as an OR-alternative for front-facing cameras.
USE_DEPTH_GATE = True
DEPTH_AWAY_RATE = 0.12      # meters/second away from camera (minimum arming rate)
# Phantom-tap guards for the raw (unfiltered) depth signal:
#  * Per-finger adaptive noise floor: the arming threshold rises to
#    DEPTH_NOISE_MULT x the resting |z-rate| EMA if a finger's depth is jittery.
#  * Retreat guard: a "stop" while z is moving back TOWARD the camera at least
#    as fast as the arming threshold is a lift/jitter reversal, not an impact.
DEPTH_NOISE_MULT = 2.5
DEPTH_NOISE_ALPHA = 0.1
DEPTH_ARM_FRAMES = 1        # consecutive away-from-camera frames needed to arm
                            # (1 = arm on a single frame). Tuned via replay_session.py.

# Tracking-glitch guards: per-frame motion beyond these limits is a tracking
# failure (hand-label swap, landmark jump), not a finger. The first real
# diagnostic saw 13,000-20,000 px/s jumps (~half the keyboard in one frame).
MAX_SPEED_PX_S = 8000.0     # canonical px/s (= ~270 px/frame at 30 fps)
MAX_DEPTH_RATE = 3.0        # m/s world-z rate

# ---------------------------------------------------------------------------
# Scale-Invariant Hand & Finger Tap Guards (Phase 2, tuned on front-center sessions)
#
# Why camera-Y in palm-widths + rebound + perspective palm scale works:
#  * Monocular world-z jitters +/-0.22 m/s on a motionless hand (causing resting
#    phantom taps), whereas 2D image-Y jitters < 1 px.
#  * Dividing image-Y motion by apparent palm width makes thresholds invariant
#    to hand distance across rows.
#  * Requiring post-apex upward rebound (MIN_REBOUND_PALMS) separates crisp
#    keystrokes from resting hand placements (where fingers come down and stay).
#  * Comparing palm width against local paper homography scale (MAX_SURFACE_PALM_CPX)
#    rejects hands hovering 2-5 cm in the air above the desk.
# ---------------------------------------------------------------------------
USE_PALM_KINEMATICS = True
CAM_STRIKE_PALMS_S = 0.70       # 1-or-2-frame downward speed (palm-widths/s) to arm
REL_STRIKE_PALMS_S = 0.15       # Knuckle-relative downward speed (palm-widths/s)
MIN_STROKE_DROP_PALMS = 0.130   # Net downward drop (palm-widths) over 0.22s window
MIN_REL_DROP_PALMS = 0.020      # Minimum knuckle-relative flexion drop (palm-widths)
MIN_REBOUND_PALMS = 0.045       # Post-impact upward rebound (palm-widths) within 0.14s
MAX_LATERAL_DROP_RATIO = 0.65   # Reject sideways sweeps where |dx| > ratio * drop
CAM_STOP_PALMS_S = 0.22         # Turnaround / bottom-out threshold in palm-widths/s
CAM_RELEASE_PALMS_S = 1.20      # Legacy upward cancel threshold when rebound disabled
MAX_CAM_SPEED_PALMS_S = 20.0    # Tracking-glitch ceiling in palm-widths/s

# Hand-level anatomical, hover-height & sympathetic-motion guards
MIN_PALM_SCALE_PX = 38.0        # Reject tiny collapsed false-positive hand detections
MIN_HAND_SCORE = 0.45           # Minimum handedness/presence score for a valid hand
MIN_TIP_SPREAD_RATIO = 0.35     # Reject bunched/collapsed skeletons (spread / palm)
MAX_FINGER_STRETCH_MULT = 1.55  # Reject cross-hand stretched fingers (len / median)
MAX_SURFACE_PALM_CPX = 351.0    # Max perspective-rectified palm size on desk (blocks air taps)
HAND_CONSOLIDATE_S = 0.075      # 2-frame burst window so extended finger beats thumb/siblings
HAND_COOLDOWN_S = 0.18          # Per-hand mutual exclusion (blocks multi-finger bursts)
MODIFIER_SENSITIVITY_MULT = 1.45 # Extra threshold multiplier on outer modifier keys
THUMB_SPACE_ONLY = True         # Thumb (id=4) only triggers spacebar

# 3D perspective parallax correction for fingertip landmark thickness above paper
# (derived automatically from the 4-corner homography camera pose; 0 disables)
FINGER_PAD_HEIGHT_MM = 10.5
KEY_SNAP_PAD_PX = 4.0           # Snap taps landing inside the 6px inter-key border gap

# Calibration robustness
MIN_QUAD_AREA_RATIO = 0.02      # Clicked quad must cover at least 2% of the frame
HEALTH_QUAD_AREA_RATIO = 0.12   # Warn if the keyboard covers less than this

# Visualization
TAP_FLASH_S = 0.30          # HUD green flash duration after a fired tap