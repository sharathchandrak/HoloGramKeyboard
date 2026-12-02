"""Unit tests for multi-vendor GPU detection, OpenCL UMat parity, and CPU fallback."""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from hologram_keyboard import calibrator, gpu_accel, layout_qwerty, tracker_rgb


def test_vendor_classification():
    assert gpu_accel._classify_vendor("NVIDIA GeForce GTX 1060") == "NVIDIA"
    assert gpu_accel._classify_vendor("AMD Radeon RX 7800 XT") == "AMD"
    assert gpu_accel._classify_vendor("Advanced Micro Devices, Inc. gfx1100") == "AMD"
    assert gpu_accel._classify_vendor("Intel(R) Arc(TM) A770 Graphics") == "INTEL"
    assert gpu_accel._classify_vendor("Intel(R) Iris(R) Xe Graphics") == "INTEL"
    assert gpu_accel._classify_vendor("Apple M3 Pro") == "APPLE"
    assert gpu_accel._classify_vendor("") == "NONE"


def test_no_gpu_environment_runs_cleanly_on_cpu():
    orig_nv = gpu_accel._probe_nvidia_smi
    orig_win = gpu_accel._probe_windows_display_adapter
    orig_have = gpu_accel.cv2.ocl.haveOpenCL
    orig_plat = gpu_accel.sys.platform
    try:
        gpu_accel._probe_nvidia_smi = lambda: None
        gpu_accel._probe_windows_display_adapter = lambda: None
        gpu_accel.cv2.ocl.haveOpenCL = lambda: False
        gpu_accel.sys.platform = "linux"

        caps = gpu_accel.probe_gpu_environment("AUTO", run_warp_benchmark=False)
        assert not caps.has_gpu
        assert caps.vendor == "NONE"
        assert not caps.use_umat_warp
        assert caps.hud_badge == "CPU"
        assert "No GPU detected" in caps.summary_line()
    finally:
        gpu_accel._probe_nvidia_smi = orig_nv
        gpu_accel._probe_windows_display_adapter = orig_win
        gpu_accel.cv2.ocl.haveOpenCL = orig_have
        gpu_accel.sys.platform = orig_plat


def test_delegate_selection_gpu_success_and_cpu_fallback():
    created_delegates = []

    class FakeDelegate:
        DEFAULT = 0
        CPU = 1
        GPU = 2

    class FakeBaseOptions:
        Delegate = FakeDelegate

        def __init__(self, model_asset_path, delegate=0):
            self.model_asset_path = model_asset_path
            self.delegate = delegate

    class FakeRunningMode:
        VIDEO = "VIDEO"

    class FakeOptions:
        def __init__(self, **kwargs):
            self.base_options = kwargs["base_options"]

    class FakeMP:
        class ImageFormat:
            SRGB = 1

        @staticmethod
        def Image(image_format, data):
            return data

    # Case 1: Platform supports MediaPipe GPU delegate (e.g. Linux OpenGL ES / macOS Metal)
    class FakeVisionGPUWorks:
        RunningMode = FakeRunningMode
        HandLandmarkerOptions = FakeOptions

        class HandLandmarker:
            @staticmethod
            def create_from_options(opts):
                created_delegates.append(opts.base_options.delegate)

                class _LM:
                    def detect_for_video(self, img, ts):
                        return None
                return _LM()

    class FakePython:
        BaseOptions = FakeBaseOptions

    caps_amd = gpu_accel.GPUCapabilities(vendor="AMD", device_name="AMD Radeon RX 6800")
    _, out_caps = gpu_accel.create_hand_landmarker_with_fallback(
        FakeMP, FakePython, FakeVisionGPUWorks, "dummy.task", 2, 0.25, 0.25,
        caps=caps_amd, requested_backend="AUTO",
    )
    assert created_delegates == [FakeDelegate.GPU]
    assert out_caps.landmarker_backend == "GPU"
    assert out_caps.hud_badge == "GPU:AMD"

    # Case 2: Platform wheel lacks GPU delegate (Windows LiteRT NotImplementedError) -> CPU fallback
    created_delegates.clear()

    class FakeVisionGPUNotBuilt:
        RunningMode = FakeRunningMode
        HandLandmarkerOptions = FakeOptions

        class HandLandmarker:
            @staticmethod
            def create_from_options(opts):
                created_delegates.append(opts.base_options.delegate)
                if opts.base_options.delegate == FakeDelegate.GPU:
                    raise NotImplementedError("InferenceCalculatorLiteRt was built without GPU support.")

                class _LM:
                    def detect_for_video(self, img, ts):
                        return None
                return _LM()

    caps_nv = gpu_accel.GPUCapabilities(vendor="NVIDIA", device_name="NVIDIA GeForce GTX 1060")
    _, out_nv = gpu_accel.create_hand_landmarker_with_fallback(
        FakeMP, FakePython, FakeVisionGPUNotBuilt, "dummy.task", 2, 0.25, 0.25,
        caps=caps_nv, requested_backend="AUTO",
    )
    assert created_delegates == [FakeDelegate.GPU, FakeDelegate.CPU]
    assert out_nv.landmarker_backend == "CPU"
    assert "without GPU delegate" in out_nv.landmarker_detail

    # Case 3: Forced GPU_BACKEND="CPU" skips GPU attempt completely
    created_delegates.clear()
    caps_force = gpu_accel.GPUCapabilities(vendor="INTEL", device_name="Intel Arc A770")
    _, out_cpu = gpu_accel.create_hand_landmarker_with_fallback(
        FakeMP, FakePython, FakeVisionGPUWorks, "dummy.task", 2, 0.25, 0.25,
        caps=caps_force, requested_backend="CPU",
    )
    assert created_delegates == [FakeDelegate.CPU]
    assert out_cpu.landmarker_backend == "CPU"


def test_umat_and_cpu_warp_parity_and_live_tracker_modes():
    cal = calibrator.HomographyCalibrator.from_state({
        "norm_matrix": [[1000.0, 0.0, 0.0], [0.0, 400.0, 0.0], [0.0, 0.0, 1.0]],
        "calib_size": [960, 720],
        "offset_x": 0.0,
        "offset_y": 0.0,
    })
    cal.set_frame_shape((720, 960, 3))
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 255, size=(720, 960, 3), dtype=np.uint8)
    w_cpu = cal.warp_to_canonical(frame, use_umat=False)
    w_umat = cal.warp_to_canonical(frame, use_umat=True)
    assert w_cpu.shape == (400, 1000, 3)
    assert w_umat.shape == (400, 1000, 3)
    assert int(np.max(np.abs(w_cpu.astype(int) - w_umat.astype(int)))) <= 1

    # End-to-end real RGBHandTracker creation & inference in both AUTO and CPU modes
    keys = layout_qwerty.build_qwerty_layout()
    for mode in ("AUTO", "CPU", "OPENCL"):
        trk = tracker_rgb.RGBHandTracker(cal, keys, gpu_backend=mode)
        try:
            obs = trk.process_frame(np.zeros((720, 960, 3), dtype=np.uint8), timestamp=10.0)
            assert obs == []
            assert trk.gpu_caps.requested_backend == mode
        finally:
            trk.close()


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
