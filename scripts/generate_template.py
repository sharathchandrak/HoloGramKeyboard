import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np
from hologram_keyboard.layout_qwerty import build_qwerty_layout
from hologram_keyboard.config import CANONICAL_WIDTH, CANONICAL_HEIGHT, TEMPLATE_FILE


def create_printable_a4_template(output_path: str = TEMPLATE_FILE):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    # A4 Landscape at 300 DPI: 3508 x 2480 px
    a4_w, a4_h = 3508, 2480
    canvas = np.full((a4_h, a4_w, 3), 255, dtype=np.uint8)

    # Scale canonical 1000x400 keyboard to ~260 mm wide (3070 x 1228 px) centered on A4
    scale = 3.07
    kb_w = int(CANONICAL_WIDTH * scale)
    kb_h = int(CANONICAL_HEIGHT * scale)
    offset_x = (a4_w - kb_w) // 2
    offset_y = (a4_h - kb_h) // 2 + 80

    # Title & Instructions
    cv2.putText(
        canvas,
        "HOLOGRAM KEYBOARD - PHASE 1 CALIBRATION TEMPLATE (PRINT AT 100% SCALE)",
        (offset_x, offset_y - 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (20, 20, 20),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Click corners in exact order during calibration: [1] TL -> [2] TR -> [3] BR -> [4] BL",
        (offset_x, offset_y - 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (80, 80, 80),
        3,
        cv2.LINE_AA,
    )

    # Outer Keyboard Boundary (Exact Homography Target Box)
    cv2.rectangle(
        canvas,
        (offset_x, offset_y),
        (offset_x + kb_w, offset_y + kb_h),
        (0, 0, 0),
        10,
    )

    # Draw Keys
    keys = build_qwerty_layout()
    for k in keys:
        x1 = offset_x + int(k.x * scale)
        y1 = offset_y + int(k.y * scale)
        x2 = offset_x + int((k.x + k.w) * scale)
        y2 = offset_y + int((k.y + k.h) * scale)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (30, 30, 30), 5)

        font_scale = 1.4 if len(k.label) == 1 else 0.95
        thickness = 4 if len(k.label) == 1 else 3
        (tw, th), _ = cv2.getTextSize(k.label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        tx = x1 + (x2 - x1 - tw) // 2
        ty = y1 + (y2 - y1 + th) // 2
        cv2.putText(canvas, k.label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

    # High-contrast Corner Target Bullseyes for Camera Clicking
    corners = [
        ("1:TL", (offset_x, offset_y), (-140, -35)),
        ("2:TR", (offset_x + kb_w, offset_y), (25, -35)),
        ("3:BR", (offset_x + kb_w, offset_y + kb_h), (25, 65)),
        ("4:BL", (offset_x, offset_y + kb_h), (-140, 65)),
    ]
    for tag, (cx, cy), (lx, ly) in corners:
        cv2.circle(canvas, (cx, cy), 34, (0, 0, 220), 6)
        cv2.line(canvas, (cx - 50, cy), (cx + 50, cy), (0, 0, 220), 5)
        cv2.line(canvas, (cx, cy - 50), (cx, cy + 50), (0, 0, 220), 5)
        cv2.putText(canvas, tag, (cx + lx, cy + ly), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 220), 4, cv2.LINE_AA)

    cv2.imwrite(output_path, canvas)
    print(f"[OK] Saved printable A4 template to: {output_path}")


if __name__ == "__main__":
    create_printable_a4_template()