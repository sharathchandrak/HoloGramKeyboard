import math
import os
import json
import time
import cv2
import numpy as np
from typing import Optional, List, Tuple
from .config import (
    CANONICAL_WIDTH,
    CANONICAL_HEIGHT,
    CALIBRATION_FILE,
    CALIBRATION_META_FILE,
    MIN_QUAD_AREA_RATIO,
    HEALTH_QUAD_AREA_RATIO,
)
from .layout_qwerty import build_qwerty_layout


class HomographyCalibrator:
    LEGACY_FRAME_SIZE = (1280, 720)  # size assumed for files saved before meta existed

    def __init__(self, load_saved: bool = True):
        self.matrix: Optional[np.ndarray] = None
        self.inv_matrix: Optional[np.ndarray] = None
        self.norm_matrix: Optional[np.ndarray] = None  # resolution-independent form
        self.calib_size: Tuple[int, int] = self.LEGACY_FRAME_SIZE
        self._current_size: Optional[Tuple[int, int]] = None
        self.clicked_points: List[Tuple[int, int]] = []
        self._hover_pt: Optional[Tuple[int, int]] = None
        self.offset_x: float = 0.0
        self.offset_y: float = 0.0
        self._cam_cx: float = CANONICAL_WIDTH * 0.5
        self._cam_cy: float = CANONICAL_HEIGHT * 0.5
        self._cam_cz_mm: float = 0.0
        if load_saved:
            self.load()

    def to_state(self) -> dict:
        """JSON-serializable snapshot (stored in session recordings)."""
        return {
            "norm_matrix": None if self.norm_matrix is None else self.norm_matrix.tolist(),
            "calib_size": list(self.calib_size),
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
        }

    @classmethod
    def from_state(cls, state: dict) -> "HomographyCalibrator":
        """Rebuild a calibrator from to_state() output without touching disk."""
        cal = cls(load_saved=False)
        if state.get("norm_matrix") is not None:
            cal.norm_matrix = np.array(state["norm_matrix"], dtype=np.float64)
            cal.calib_size = tuple(int(v) for v in state["calib_size"])
            cal.offset_x = float(state.get("offset_x", 0.0))
            cal.offset_y = float(state.get("offset_y", 0.0))
            cal._update_camera_pose()
            cal.set_frame_shape((cal.calib_size[1], cal.calib_size[0], 3))
        return cal

    def _update_camera_pose(self, hfov_deg: float = 62.0):
        """Recover 3D camera center (Cx, Cy in canonical px, Cz in mm) from the
        homography so fingertip landmark height above the paper can be corrected
        along the true 3D camera ray at every point on the keyboard."""
        self._cam_cz_mm = 0.0
        if self.norm_matrix is None:
            return
        try:
            cw, ch = float(self.calib_size[0]), float(self.calib_size[1])
            if cw <= 0 or ch <= 0:
                return
            mm_per_cpx = 0.26  # 1000 canonical px == 260 mm A4 template width
            calib_pixel_m = self.norm_matrix @ np.diag([1.0 / cw, 1.0 / ch, 1.0])
            inv_m = np.linalg.inv(calib_pixel_m)
            m_mm = inv_m @ np.diag([1.0 / mm_per_cpx, 1.0 / mm_per_cpx, 1.0])
            fx = (cw * 0.5) / math.tan(math.radians(hfov_deg * 0.5))
            k_inv = np.array([[1.0 / fx, 0.0, -cw / (2.0 * fx)],
                              [0.0, 1.0 / fx, -ch / (2.0 * fx)],
                              [0.0, 0.0, 1.0]])
            b = k_inv @ m_mm
            if b[2, 2] < 0:
                b = -b
            n1, n2 = float(np.linalg.norm(b[:, 0])), float(np.linalg.norm(b[:, 1]))
            if n1 < 1e-9 or n2 < 1e-9:
                return
            r1, r2 = b[:, 0] / n1, b[:, 1] / n2
            u_svd, _, vt_svd = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
            rot = u_svd @ vt_svd
            if np.linalg.det(rot) < 0:
                rot[:, 2] *= -1
            c_mm = -rot.T @ (b[:, 2] / math.sqrt(n1 * n2))
            cz = abs(float(c_mm[2]))
            if 50.0 <= cz <= 2000.0:
                self._cam_cx = float(c_mm[0] / mm_per_cpx)
                self._cam_cy = float(c_mm[1] / mm_per_cpx)
                self._cam_cz_mm = cz
        except Exception:
            self._cam_cz_mm = 0.0

    def _set_norm_from_pixel(self, pixel_matrix: np.ndarray, size: Tuple[int, int]):
        """The saved homography maps camera PIXELS -> canonical. Its normalized
        form maps (u/width, v/height) -> canonical, which keeps the calibration
        valid at ANY camera resolution, including a different aspect ratio."""
        w, h = size
        self.calib_size = (int(w), int(h))
        self.norm_matrix = pixel_matrix @ np.diag([float(w), float(h), 1.0])
        self._current_size = None
        self._update_camera_pose()

    def set_frame_shape(self, frame_shape):
        """Re-derive the pixel-space homography for the current frame size.

        Call this with each captured frame (cheap no-op when size is unchanged)
        so switching camera resolution never invalidates the calibration."""
        if self.norm_matrix is None:
            return
        h, w = int(frame_shape[0]), int(frame_shape[1])
        if self._current_size == (w, h) and self.matrix is not None:
            return
        self._current_size = (w, h)
        self.matrix = self.norm_matrix @ np.diag([1.0 / w, 1.0 / h, 1.0])
        self.inv_matrix = np.linalg.inv(self.matrix)

    def load(self) -> bool:
        if not os.path.exists(CALIBRATION_FILE):
            return False
        try:
            matrix = np.load(CALIBRATION_FILE, allow_pickle=False)
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                raise ValueError("not a finite 3x3 homography")
            size = self.LEGACY_FRAME_SIZE
            if os.path.exists(CALIBRATION_META_FILE):
                try:
                    with open(CALIBRATION_META_FILE, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    size = (int(meta["width"]), int(meta["height"]))
                    self.offset_x = float(meta.get("offset_x", 0.0))
                    self.offset_y = float(meta.get("offset_y", 0.0))
                except Exception:
                    size = self.LEGACY_FRAME_SIZE
            self._set_norm_from_pixel(matrix, size)
            self.set_frame_shape((size[1], size[0], 3))
            print(f"[INFO] Loaded saved calibration from {CALIBRATION_FILE} "
                  f"(captured at {size[0]}x{size[1]})")
            return True
        except Exception as e:
            print(f"[WARN] Ignoring invalid calibration file ({e}); recalibration required.")
            self.matrix = None
            self.inv_matrix = None
            self.norm_matrix = None
            return False

    @staticmethod
    def _quad_valid(points: List[Tuple[int, int]], frame_shape) -> Tuple[bool, str]:
        """Reject degenerate clicks before they become a garbage homography."""
        pts = np.array(points, dtype=np.float32)
        frame_area = float(frame_shape[0] * frame_shape[1])
        area = float(cv2.contourArea(pts))
        ratio = area / frame_area if frame_area > 0 else 0.0
        if ratio < MIN_QUAD_AREA_RATIO:
            return False, f"Quad too small ({100 * ratio:.1f}% of frame)"
        if not cv2.isContourConvex(pts.astype(np.int32)):
            return False, "Quad not convex (wrong corner order?)"
        for i in range(4):
            a = pts[i - 1] - pts[i]
            b = pts[(i + 1) % 4] - pts[i]
            la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            if la < 1.0 or lb < 1.0:
                return False, "Corners overlap"
            cosang = float(np.dot(a, b) / (la * lb))
            if abs(cosang) > 0.98:
                return False, "Nearly collinear corners"
        return True, ""

    def aspect_mismatch(self, frame_shape, tol: float = 0.02) -> bool:
        """True if the calibration was captured at a different aspect ratio.

        The normalized homography survives pure resolution changes, but a
        different aspect ratio usually means the camera crops a different
        field of view (e.g. 16:9 is a crop of the 4:3 sensor), so the saved
        mapping no longer lines up with the paper and must be redone.
        """
        if self.norm_matrix is None:
            return False
        h, w = int(frame_shape[0]), int(frame_shape[1])
        cw, ch = self.calib_size
        if h <= 0 or ch <= 0:
            return False
        return abs((w / h) / (cw / ch) - 1.0) > tol

    def health_report(self, frame_shape) -> str:
        """Describe how much of the frame the keyboard covers (parallax proxy)."""
        if self.inv_matrix is None:
            return "[CALIB] Not calibrated - press C to calibrate."
        canonical = np.array(
            [[[0, 0], [CANONICAL_WIDTH, 0],
              [CANONICAL_WIDTH, CANONICAL_HEIGHT], [0, CANONICAL_HEIGHT]]],
            dtype=np.float32,
        )
        quad = cv2.perspectiveTransform(canonical, self.inv_matrix)[0]
        area = float(cv2.contourArea(quad.astype(np.int32)))
        ratio = area / float(frame_shape[0] * frame_shape[1])
        corners = ", ".join(f"({int(p[0])},{int(p[1])})" for p in quad)
        msg = f"[CALIB] Keyboard quad corners: {corners} | covers {100 * ratio:.1f}% of frame"
        if self.aspect_mismatch(frame_shape):
            msg += (
                f"\n[WARN] Calibration was captured at {self.calib_size[0]}x{self.calib_size[1]} "
                f"but the camera now delivers {frame_shape[1]}x{frame_shape[0]} (different aspect "
                "ratio / field of view). Press C to recalibrate."
            )
        if ratio < HEALTH_QUAD_AREA_RATIO:
            msg += (
                f"\n[WARN] Keyboard covers only {100 * ratio:.1f}% of the frame "
                f"(< {100 * HEALTH_QUAD_AREA_RATIO:.0f}%). Raise/center the camera and "
                "press C to recalibrate for reliable taps."
            )
        return msg

    def _save_meta(self):
        try:
            os.makedirs(os.path.dirname(CALIBRATION_META_FILE), exist_ok=True)
            with open(CALIBRATION_META_FILE, "w", encoding="utf-8") as f:
                json.dump({
                    "width": self.calib_size[0],
                    "height": self.calib_size[1],
                    "offset_x": self.offset_x,
                    "offset_y": self.offset_y,
                }, f)
        except Exception as e:
            print(f"[WARN] Could not save calibration metadata: {e}")

    def save(self):
        if self.matrix is not None:
            os.makedirs(os.path.dirname(CALIBRATION_FILE), exist_ok=True)
            np.save(CALIBRATION_FILE, self.matrix)
            self._save_meta()

    def nudge_offset(self, dx: float, dy: float):
        self.offset_x += dx
        self.offset_y += dy
        self._save_meta()

    def reset_offset(self):
        self.offset_x = 0.0
        self.offset_y = 0.0
        self._save_meta()

    def _mouse_callback(self, event, x, y, flags, param):
        self._hover_pt = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and len(self.clicked_points) < 4:
            self._subpixel_corners = None
            self.clicked_points.append((x, y))

    @staticmethod
    def _draw_zoom_loupe(display: np.ndarray, src_frame: np.ndarray, pt: Tuple[int, int]):
        """Draw a 4x zoom loupe with crosshair in the top-right corner for sub-pixel corner picking."""
        h, w = src_frame.shape[:2]
        half = 22
        loupe_size = 132
        x0 = max(0, min(w - 2 * half, pt[0] - half))
        y0 = max(0, min(h - 2 * half, pt[1] - half))
        patch = src_frame[y0:y0 + 2 * half, x0:x0 + 2 * half]
        if patch.size == 0:
            return
        zoom = cv2.resize(patch, (loupe_size, loupe_size), interpolation=cv2.INTER_NEAREST)
        cx = int((pt[0] - x0) * (loupe_size / (2 * half)))
        cy = int((pt[1] - y0) * (loupe_size / (2 * half)))
        cv2.line(zoom, (cx, 0), (cx, loupe_size - 1), (0, 255, 0), 1)
        cv2.line(zoom, (0, cy), (loupe_size - 1, cy), (0, 255, 0), 1)
        cv2.rectangle(zoom, (0, 0), (loupe_size - 1, loupe_size - 1), (0, 220, 255), 2)
        dh, dw = display.shape[:2]
        if dw > loupe_size + 16 and dh > loupe_size + 16:
            display[10:10 + loupe_size, dw - loupe_size - 10:dw - 10] = zoom

    @staticmethod
    def _draw_key_grid_preview(display: np.ndarray, clicked_points: List[Tuple[int, int]], keys):
        """Project the canonical key grid onto the clicked quad so alignment can be verified before saving."""
        src_pts = np.array(clicked_points, dtype=np.float32)
        dst_pts = np.array([
            [0, 0], [CANONICAL_WIDTH, 0],
            [CANONICAL_WIDTH, CANONICAL_HEIGHT], [0, CANONICAL_HEIGHT],
        ], dtype=np.float32)
        inv_h = cv2.getPerspectiveTransform(dst_pts, src_pts)
        boxes = np.array(
            [[[k.x, k.y], [k.x + k.w, k.y], [k.x + k.w, k.y + k.h], [k.x, k.y + k.h]] for k in keys],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(boxes, inv_h).reshape(-1, 4, 2).astype(np.int32)
        cv2.polylines(display, [poly for poly in proj], isClosed=True, color=(0, 255, 180), thickness=1)

    @classmethod
    def detect_template_corners(cls, frame: np.ndarray) -> Optional[np.ndarray]:
        """Automatically locate the 4 sub-pixel corners (1:TL, 2:TR, 3:BR, 4:BL)
        of A4_Printable_QWERTY_Template.png from the 4 red corner bullseyes and
        the 10px black outer border rectangle. Returns (4, 2) float32 or None."""
        if frame is None or frame.ndim != 3:
            return None
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Isolate the bright A4 page connected component
        thresh = max(70, int(np.percentile(gray, 68)))
        _, pm = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
        nl, lb, st, _ = cv2.connectedComponentsWithStats(pm)
        if nl <= 1:
            return None
        best_cc = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[best_cc, cv2.CC_STAT_AREA] < 0.06 * w * h:
            return None
        page = (lb == best_cc).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(page, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        page_hull = np.zeros_like(page)
        cv2.drawContours(page_hull, [cv2.convexHull(max(cnts, key=cv2.contourArea))], -1, 255, -1)

        # 2. Find the 4 red corner bullseyes inside the page hull
        b, g, r = cv2.split(frame)
        red = ((r.astype(np.int16) - np.maximum(g, b).astype(np.int16) > 16)
               & (page_hull > 0)).astype(np.uint8) * 255
        red_d = cv2.dilate(red, np.ones((9, 9), np.uint8))
        nr, _, sr, cr = cv2.connectedComponentsWithStats(red_d)
        if nr < 5:
            return None
        idx = np.argsort(sr[1:, cv2.CC_STAT_AREA])[::-1][:4] + 1
        if int(sr[idx[-1], cv2.CC_STAT_AREA]) < 35:
            return None
        seeds = cr[idx].astype(np.float32)

        c_pt = seeds.mean(axis=0)
        ang = np.arctan2(seeds[:, 1] - c_pt[1], seeds[:, 0] - c_pt[0])
        cw = seeds[np.argsort(ang)]
        valid_seeds, _ = cls._quad_valid([(int(p[0]), int(p[1])) for p in cw], frame.shape)
        if not valid_seeds:
            return None

        # 3. Fit 4 sub-pixel Huber lines along the outer black border between bullseyes
        lines = []
        offs = np.arange(-12, 13, dtype=np.float32)
        for i in range(4):
            p1, p2 = cw[i], cw[(i + 1) % 4]
            v = p2 - p1
            elen = float(np.linalg.norm(v))
            if elen < 30.0:
                return None
            u = v / elen
            n = np.array([-u[1], u[0]], dtype=np.float32)
            edge_pts = []
            for t in np.linspace(0.15, 0.85, 45):
                base = p1 + t * v
                xs = np.clip((base[0] + offs * n[0]).round().astype(int), 0, w - 1)
                ys = np.clip((base[1] + offs * n[1]).round().astype(int), 0, h - 1)
                prof = gray[ys, xs].astype(np.float32)
                k = int(np.argmin(prof))
                if 1 <= k < len(offs) - 1 and (float(prof.max()) - float(prof[k])) > 14.0:
                    denom = 2.0 * (prof[k - 1] - 2.0 * prof[k] + prof[k + 1])
                    delta = (prof[k - 1] - prof[k + 1]) / denom if abs(denom) > 1e-4 else 0.0
                    best_off = float(offs[k]) + float(np.clip(delta, -0.5, 0.5))
                    edge_pts.append(base + best_off * n)
            if len(edge_pts) < 12:
                return None
            pts_arr = np.array(edge_pts, dtype=np.float32)
            vx, vy, x0, y0 = cv2.fitLine(pts_arr, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
            lines.append((float(vy), float(-vx), float(vx * y0 - vy * x0)))

        q_sub = np.zeros((4, 2), dtype=np.float32)
        for i in range(4):
            a1, b1, c1 = lines[(i - 1) % 4]
            a2, b2, c2 = lines[i]
            det = a1 * b2 - a2 * b1
            if abs(det) < 1e-7:
                return None
            q_sub[i] = [(b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det]

        # 4. Auto-orient 1:TL -> 2:TR -> 3:BR -> 4:BL via number-row dividers vs blank spacebar
        dst = np.array([[0, 0], [CANONICAL_WIDTH, 0],
                        [CANONICAL_WIDTH, CANONICAL_HEIGHT], [0, CANONICAL_HEIGHT]], dtype=np.float32)
        best_rot, best_sc = None, -1e9
        for cand in range(4):
            ordered = np.roll(q_sub, -cand, axis=0)
            valid_q, _ = cls._quad_valid([(int(p[0]), int(p[1])) for p in ordered], frame.shape)
            if not valid_q:
                continue
            hm = cv2.getPerspectiveTransform(ordered, dst)
            wg = cv2.warpPerspective(gray, hm, (CANONICAL_WIDTH, CANONICAL_HEIGHT))
            gx = np.abs(cv2.Sobel(wg, cv2.CV_32F, 1, 0, ksize=3))
            gy = np.abs(cv2.Sobel(wg, cv2.CV_32F, 0, 1, ksize=3))
            # Number row (top) has 5 vertical key dividers; spacebar (bottom) has 0; 4 horizontal row gaps
            sc = float(gx[20:65, 300:650].mean() - 1.3 * gx[335:380, 300:650].mean()
                       + 0.4 * gy[65:335, 100:900].mean())
            if sc > best_sc:
                best_sc, best_rot = sc, ordered
        return best_rot

    def auto_calibrate(self, frame: np.ndarray, save: bool = True) -> bool:
        """Detect the printed A4 template sub-pixel corners and update calibration."""
        corners = self.detect_template_corners(frame)
        if corners is None:
            return False
        dst = np.array([[0, 0], [CANONICAL_WIDTH, 0],
                        [CANONICAL_WIDTH, CANONICAL_HEIGHT], [0, CANONICAL_HEIGHT]], dtype=np.float32)
        pixel_matrix = cv2.getPerspectiveTransform(corners, dst)
        self._set_norm_from_pixel(pixel_matrix, (frame.shape[1], frame.shape[0]))
        self.set_frame_shape(frame.shape)
        self.offset_x = 0.0
        self.offset_y = 0.0
        if save:
            self.save()
        return True

    def run_interactive_calibration(self, cap: cv2.VideoCapture) -> bool:
        """
        Prompts user to click the 4 corners of the printed keyboard template:
        1: Top-Left -> 2: Top-Right -> 3: Bottom-Right -> 4: Bottom-Left
        """
        self.clicked_points = []
        self._subpixel_corners = None
        win_name = "Calibration - Click 4 Corners (TL -> TR -> BR -> BL) | A: Auto | R: Reset | ESC: Cancel"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win_name, self._mouse_callback)

        labels = ["1: Top-Left", "2: Top-Right", "3: Bottom-Right", "4: Bottom-Left"]
        preview_keys = build_qwerty_layout()
        error_msg = ""
        error_until = 0.0
        failures = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                # Do NOT busy-spin: that starves waitKey and freezes the window
                # (and mouse clicks) whenever the camera hiccups.
                failures += 1
                key = cv2.waitKey(30) & 0xFF
                if key == 27 or failures > 60:
                    print("[ERROR] Camera stalled during calibration; aborting.")
                    cv2.destroyWindow(win_name)
                    return False
                continue
            failures = 0

            display = frame.copy()
            step = len(self.clicked_points)

            if step < 4:
                msg = f"Click {labels[step]}  (or press A to Auto-Detect)"
                color = (0, 220, 255)
            else:
                msg = "4 Corners Captured! ENTER/SPACE: Save | A: Auto-Detect | R: Reset"
                color = (0, 255, 100)

            cv2.rectangle(display, (10, 10), (780, 55), (20, 20, 20), -1)
            cv2.putText(display, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)

            if time.time() < error_until:
                cv2.rectangle(display, (10, 60), (780, 100), (20, 20, 20), -1)
                cv2.putText(display, error_msg, (20, 88), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (0, 0, 255), 2, cv2.LINE_AA)

            # Draw clicked points and polygon
            for idx, pt in enumerate(self.clicked_points):
                cv2.circle(display, pt, 7, (0, 0, 255), -1)
                cv2.putText(display, str(idx + 1), (pt[0] + 10, pt[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            if len(self.clicked_points) >= 2:
                pts_arr = np.array(self.clicked_points, dtype=np.int32)
                cv2.polylines(display, [pts_arr], isClosed=(len(self.clicked_points) == 4),
                              color=(0, 255, 0), thickness=2)
            if len(self.clicked_points) == 4:
                self._draw_key_grid_preview(display, self.clicked_points, preview_keys)
            elif self._hover_pt is not None:
                self._draw_zoom_loupe(display, frame, self._hover_pt)

            cv2.imshow(win_name, display)
            key = cv2.waitKey(16) & 0xFF

            if key == 27:  # ESC
                cv2.destroyWindow(win_name)
                return False
            elif key in (ord("r"), ord("R")):
                self.clicked_points = []
                self._subpixel_corners = None
                error_msg = ""
            elif key in (ord("a"), ord("A")):
                corners = self.detect_template_corners(frame)
                if corners is not None:
                    self._subpixel_corners = corners
                    self.clicked_points = [(int(round(p[0])), int(round(p[1]))) for p in corners]
                    error_msg = ""
                else:
                    error_msg = "Auto-detect could not see all 4 unobstructed red bullseyes."
                    error_until = time.time() + 3.5
            elif key in (13, 32) and len(self.clicked_points) == 4:  # ENTER or SPACE
                valid, reason = self._quad_valid(self.clicked_points, frame.shape)
                if not valid:
                    error_msg = f"Invalid corners: {reason}. Press R and click again."
                    error_until = time.time() + 4.0
                    print(f"[WARN] {error_msg}")
                    continue

                src_pts = (self._subpixel_corners if self._subpixel_corners is not None
                           else np.array(self.clicked_points, dtype=np.float32))
                dst_pts = np.array([
                    [0, 0],
                    [CANONICAL_WIDTH, 0],
                    [CANONICAL_WIDTH, CANONICAL_HEIGHT],
                    [0, CANONICAL_HEIGHT],
                ], dtype=np.float32)

                pixel_matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
                self._set_norm_from_pixel(pixel_matrix, (frame.shape[1], frame.shape[0]))
                self.set_frame_shape(frame.shape)
                self.offset_x = 0.0
                self.offset_y = 0.0
                self.save()
                print("[OK] Calibration saved.")
                print(self.health_report(frame.shape))
                cv2.destroyWindow(win_name)
                return True

    def camera_to_canonical(self, u: float, v: float,
                            height_mm: float = 0.0) -> Optional[Tuple[float, float]]:
        if self.matrix is None:
            return None
        pt = np.array([[[u, v]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.matrix)[0][0]
        px, py = float(mapped[0]), float(mapped[1])
        if height_mm > 0.0 and self._cam_cz_mm > 0.0:
            ratio = min(height_mm / self._cam_cz_mm, 0.25)
            px += ratio * (self._cam_cx - px)
            py += ratio * (self._cam_cy - py)
        return px + self.offset_x, py + self.offset_y

    def local_px_per_cpx(self, u: float, v: float) -> float:
        """Local horizontal camera-pixels per canonical-pixel on the paper plane
        at (u, v). Comparing apparent palm width against this perspective scale
        separates surface hands from hands hovering 2-5 cm in the air."""
        if self.matrix is None or self.inv_matrix is None:
            return 0.0
        pt = np.array([[[u, v]]], dtype=np.float32)
        cx, cy = cv2.perspectiveTransform(pt, self.matrix)[0][0]
        pair = np.array([[[cx, cy], [cx + 20.0, cy]]], dtype=np.float32)
        q = cv2.perspectiveTransform(pair, self.inv_matrix)[0]
        return float(np.linalg.norm(q[1] - q[0])) / 20.0

    def draw_quad_overlay(self, frame: np.ndarray):
        """Draw the calibrated keyboard outline onto the raw camera frame so any
        paper slide or camera tilt is immediately visible."""
        if self.inv_matrix is None:
            return
        canonical = np.array(
            [[[0, 0], [CANONICAL_WIDTH, 0],
              [CANONICAL_WIDTH, CANONICAL_HEIGHT], [0, CANONICAL_HEIGHT]]],
            dtype=np.float32,
        )
        quad = cv2.perspectiveTransform(canonical, self.inv_matrix)[0].astype(np.int32)
        cv2.polylines(frame, [quad], isClosed=True, color=(0, 220, 120), thickness=2, lineType=cv2.LINE_AA)
        for p in quad:
            cv2.circle(frame, (int(p[0]), int(p[1])), 4, (0, 220, 255), -1)

    def warp_to_canonical(self, frame: np.ndarray,
                          use_umat: bool = False) -> Optional[np.ndarray]:
        if self.matrix is None:
            return None
        if use_umat:
            try:
                u_in = cv2.UMat(frame)
                return cv2.warpPerspective(u_in, self.matrix, (CANONICAL_WIDTH, CANONICAL_HEIGHT)).get()
            except Exception:
                pass
        return cv2.warpPerspective(frame, self.matrix, (CANONICAL_WIDTH, CANONICAL_HEIGHT))