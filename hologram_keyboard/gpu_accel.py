"""Hardware GPU discovery, benchmark-gated OpenCL routing, and MediaPipe delegate fallback.

Ensures the Hologram Keyboard runs out-of-the-box whether the host has:
  * An NVIDIA discrete GPU (CUDA / DirectML / OpenCL)
  * An AMD discrete or APU GPU (ROCm / DirectML / OpenCL)
  * An Intel Arc / Iris GPU (OpenVINO / DirectML / OpenCL)
  * Apple Silicon unified GPU (Metal / CoreML)
  * No GPU at all (pure CPU with XNNPACK SIMD)

Design principles:
  1. Never crash when a GPU, driver, CLI tool (nvidia-smi), or delegate is absent.
  2. Try MediaPipe's native GPU delegate first when allowed (works on macOS Metal
     and Linux OpenGL ES; catches LiteRT's NotImplementedError on Windows wheels
     and falls back cleanly to XNNPACK CPU).
  3. Benchmark OpenCV OpenCL (UMat) against CPU at startup before enabling UMat
     warps in AUTO mode, because discrete GPUs over PCIe can be slower than L3
     cache on single 960x720 frames whereas unified-memory GPUs can be faster.
"""

from dataclasses import dataclass, field
import importlib.util
import os
import platform
import subprocess
import sys
import time
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class GPUCapabilities:
    vendor: str = "NONE"                # "NVIDIA", "AMD", "INTEL", "APPLE", "OTHER", or "NONE"
    device_name: str = "CPU Only"
    vram_mb: Optional[int] = None
    driver_version: Optional[str] = None
    opencl_available: bool = False
    opencl_device: str = ""
    ort_providers: List[str] = field(default_factory=list)
    requested_backend: str = "AUTO"
    landmarker_backend: str = "CPU"     # "GPU" or "CPU"
    landmarker_detail: str = "XNNPACK-CPU"
    use_umat_warp: bool = False
    warp_cpu_ms: float = 0.0
    warp_umat_ms: float = 0.0

    @property
    def has_gpu(self) -> bool:
        return self.vendor != "NONE"

    @property
    def hud_badge(self) -> str:
        if self.landmarker_backend == "GPU":
            return f"GPU:{self.vendor}"
        if self.use_umat_warp:
            return f"OCL:{self.vendor}+CPU"
        return "CPU"

    def summary_line(self) -> str:
        if self.has_gpu:
            vram = f", {self.vram_mb} MiB" if self.vram_mb else ""
            drv = f", drv {self.driver_version}" if self.driver_version else ""
            hw = f"{self.vendor} ({self.device_name}{vram}{drv}, OpenCL={self.opencl_available})"
        else:
            hw = "No GPU detected"
        if self.use_umat_warp:
            warp_str = f"OpenCL-UMat ({self.warp_umat_ms:.2f}ms vs CPU {self.warp_cpu_ms:.2f}ms)"
        elif self.warp_umat_ms > 0.0:
            warp_str = f"CPU ({self.warp_cpu_ms:.2f}ms vs OpenCL-UMat {self.warp_umat_ms:.2f}ms)"
        else:
            warp_str = "CPU"
        ort_str = f" | ORT={','.join(self.ort_providers)}" if self.ort_providers else ""
        return (f"[GPU] Hardware: {hw}{ort_str} | "
                f"Inference: {self.landmarker_detail} | Warp: {warp_str}")


def _classify_vendor(text: str) -> str:
    u = (text or "").upper()
    if any(k in u for k in ("NVIDIA", "GEFORCE", "QUADRO", "RTX", "GTX", "TESLA")):
        return "NVIDIA"
    if any(k in u for k in ("AMD", "RADEON", "ADVANCED MICRO DEVICES", "GFX")):
        return "AMD"
    if any(k in u for k in ("INTEL", "IRIS", "UHD", "ARC")):
        return "INTEL"
    if any(k in u for k in ("APPLE", "M1", "M2", "M3", "M4", "METAL")):
        return "APPLE"
    return "OTHER" if u.strip() else "NONE"


def _probe_nvidia_smi() -> Optional[Tuple[str, str, Optional[int]]]:
    """Return (device_name, driver_version, vram_mb) if nvidia-smi succeeds."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        name = parts[0] if parts else "NVIDIA GPU"
        drv = parts[1] if len(parts) > 1 else ""
        vram = None
        if len(parts) > 2:
            try:
                vram = int(float(parts[2]))
            except ValueError:
                vram = None
        return name, drv, vram
    except Exception:
        return None


def _probe_windows_display_adapter() -> Optional[str]:
    """Fallback adapter query on Windows for AMD/Intel GPUs when OpenCL is disabled."""
    if os.name != "nt":
        return None
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '|'"],
            capture_output=True,
            text=True,
            timeout=2.5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        names = [n.strip() for n in proc.stdout.strip().split("|") if n.strip()]
        # Prefer discrete NVIDIA/AMD over integrated Microsoft Basic / virtual display adapters
        filtered = [n for n in names if "BASIC DISPLAY" not in n.upper() and "VIRTUAL" not in n.upper()]
        if not filtered:
            return None
        for pref in ("NVIDIA", "AMD", "RADEON", "ARC", "INTEL"):
            for n in filtered:
                if pref in n.upper():
                    return n
        return filtered[0]
    except Exception:
        return None


def _probe_ort_providers() -> List[str]:
    if importlib.util.find_spec("onnxruntime") is None:
        return []
    try:
        import onnxruntime as ort  # type: ignore
        return [p for p in ort.get_available_providers() if p != "CPUExecutionProvider"]
    except Exception:
        return []


def _benchmark_umat_warp(src_w: int = 960, src_h: int = 720,
                         dst_w: int = 1000, dst_h: int = 400,
                         iters: int = 8) -> Tuple[float, float]:
    """Compare CPU vs OpenCL UMat perspective warp wall time (in ms) including transfer."""
    frame = np.zeros((src_h, src_w, 3), dtype=np.uint8)
    mat = np.array([[1.0, 0.05, 10.0], [0.02, 0.8, 5.0], [0.0001, 0.0001, 1.0]], dtype=np.float32)

    # Warm-up CPU
    cv2.warpPerspective(frame, mat, (dst_w, dst_h))
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = cv2.warpPerspective(frame, mat, (dst_w, dst_h))
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / iters

    try:
        cv2.ocl.setUseOpenCL(True)
        u_frame = cv2.UMat(frame)
        _ = cv2.warpPerspective(u_frame, mat, (dst_w, dst_h)).get()
        t1 = time.perf_counter()
        for _ in range(iters):
            u_in = cv2.UMat(frame)
            _ = cv2.warpPerspective(u_in, mat, (dst_w, dst_h)).get()
        umat_ms = (time.perf_counter() - t1) * 1000.0 / iters
    except Exception:
        umat_ms = 0.0

    return cpu_ms, umat_ms


def probe_gpu_environment(requested_backend: str = "AUTO",
                          run_warp_benchmark: bool = True) -> GPUCapabilities:
    """Detect available GPU vendor/capabilities and configure OpenCV acceleration."""
    req = (requested_backend or "AUTO").strip().upper()
    caps = GPUCapabilities(requested_backend=req)

    # 1. Check NVIDIA SMI first (fast & gives VRAM + driver)
    nv = _probe_nvidia_smi()
    if nv is not None:
        caps.vendor = "NVIDIA"
        caps.device_name, caps.driver_version, caps.vram_mb = nv

    # 2. Check OpenCV OpenCL devices (covers NVIDIA, AMD, Intel on Windows/Linux)
    try:
        if cv2.ocl.haveOpenCL():
            dev = cv2.ocl.Device.getDefault()
            if dev is not None and dev.available():
                caps.opencl_available = True
                caps.opencl_device = (dev.name() or "").strip()
                if caps.vendor == "NONE" and caps.opencl_device:
                    v_guess = _classify_vendor(f"{dev.vendorName()} {caps.opencl_device}")
                    if v_guess != "NONE":
                        caps.vendor = v_guess
                        caps.device_name = caps.opencl_device
    except Exception:
        caps.opencl_available = False

    # 3. Apple Silicon Metal check on macOS
    if caps.vendor == "NONE" and sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        caps.vendor = "APPLE"
        caps.device_name = f"Apple Silicon ({platform.processor() or 'arm64'})"

    # 4. Windows CIM fallback for AMD/Intel GPUs if OpenCL wasn't exposed
    if caps.vendor == "NONE":
        win_name = _probe_windows_display_adapter()
        if win_name:
            v_guess = _classify_vendor(win_name)
            if v_guess != "NONE":
                caps.vendor = v_guess
                caps.device_name = win_name

    caps.ort_providers = _probe_ort_providers()

    # 5. Configure OpenCV OpenCL & UMat warp policy according to requested_backend
    if req == "CPU":
        try:
            cv2.ocl.setUseOpenCL(False)
        except Exception:
            pass
        caps.use_umat_warp = False
    elif caps.opencl_available:
        if req == "OPENCL":
            cv2.ocl.setUseOpenCL(True)
            caps.use_umat_warp = True
            if run_warp_benchmark:
                caps.warp_cpu_ms, caps.warp_umat_ms = _benchmark_umat_warp()
        elif run_warp_benchmark:
            cpu_ms, umat_ms = _benchmark_umat_warp()
            caps.warp_cpu_ms, caps.warp_umat_ms = cpu_ms, umat_ms
            # Only enable UMat warp in AUTO/GPU mode if measurably faster than CPU
            if 0.0 < umat_ms < 0.90 * cpu_ms:
                cv2.ocl.setUseOpenCL(True)
                caps.use_umat_warp = True
            else:
                # Keep CPU ndarray path to avoid PCIe round-trip overhead
                caps.use_umat_warp = False

    return caps


def create_hand_landmarker_with_fallback(
    mp_module,
    mp_python_module,
    mp_vision_module,
    model_path: str,
    num_hands: int,
    min_det_conf: float,
    min_trk_conf: float,
    caps: Optional[GPUCapabilities] = None,
    requested_backend: str = "AUTO",
) -> Tuple[object, GPUCapabilities]:
    """Create a MediaPipe HandLandmarker using the best supported hardware delegate.

    Tries Delegate.GPU first whenever GPU is requested/auto and a GPU is present
    (plus a 1-frame warm-up detect_for_video check), falling back cleanly to
    Delegate.CPU (XNNPACK) if the platform wheel lacks LiteRT GPU support.
    """
    req = (requested_backend or (caps.requested_backend if caps else "AUTO")).strip().upper()
    if caps is None:
        caps = probe_gpu_environment(req, run_warp_benchmark=False)

    def _build(delegate_enum):
        base_opts = mp_python_module.BaseOptions(
            model_asset_path=model_path,
            delegate=delegate_enum,
        )
        opts = mp_vision_module.HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=mp_vision_module.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_det_conf,
            min_hand_presence_confidence=min_det_conf,
            min_tracking_confidence=min_trk_conf,
        )
        lm = mp_vision_module.HandLandmarker.create_from_options(opts)
        # Warm-up 1 blank frame to catch lazy delegate NotImplementedError/OpenGL errors
        warm = np.zeros((64, 64, 3), dtype=np.uint8)
        mp_img = mp_module.Image(image_format=mp_module.ImageFormat.SRGB, data=warm)
        lm.detect_for_video(mp_img, 0)
        return lm

    try_gpu = req in ("AUTO", "GPU", "CUDA", "OPENCL", "DIRECTML", "ROCM", "METAL") and (
        caps.has_gpu or req == "GPU"
    )
    if req == "CPU":
        try_gpu = False

    gpu_err_reason = None
    if try_gpu:
        try:
            landmarker = _build(mp_python_module.BaseOptions.Delegate.GPU)
            caps.landmarker_backend = "GPU"
            caps.landmarker_detail = f"MediaPipe-GPU ({caps.device_name})"
            return landmarker, caps
        except Exception as exc:
            msg = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
            if "without GPU support" in msg or isinstance(exc, NotImplementedError):
                gpu_err_reason = "MediaPipe wheel built without GPU delegate"
            else:
                gpu_err_reason = f"GPU delegate unavailable ({msg[:60]})"

    # CPU fallback (XNNPACK multi-threaded SIMD)
    landmarker = _build(mp_python_module.BaseOptions.Delegate.CPU)
    caps.landmarker_backend = "CPU"
    if req == "CPU":
        caps.landmarker_detail = "XNNPACK-CPU (forced by GPU_BACKEND='CPU')"
    elif gpu_err_reason:
        caps.landmarker_detail = f"XNNPACK-CPU ({gpu_err_reason})"
    elif not caps.has_gpu:
        caps.landmarker_detail = "XNNPACK-CPU (no GPU detected)"
    else:
        caps.landmarker_detail = "XNNPACK-CPU"
    return landmarker, caps


_GLOBAL_CAPS: Optional[GPUCapabilities] = None


def get_gpu_capabilities(requested_backend: str = "AUTO",
                         refresh: bool = False) -> GPUCapabilities:
    """Singleton hardware probe so startup only benchmarks OpenCL once."""
    global _GLOBAL_CAPS
    req = (requested_backend or "AUTO").strip().upper()
    if _GLOBAL_CAPS is None or refresh or _GLOBAL_CAPS.requested_backend != req:
        _GLOBAL_CAPS = probe_gpu_environment(req, run_warp_benchmark=True)
    return _GLOBAL_CAPS
