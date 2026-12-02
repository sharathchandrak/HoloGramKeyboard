from dataclasses import dataclass
from typing import List, Optional, Tuple
from .config import CANONICAL_WIDTH, CANONICAL_HEIGHT, KEY_SNAP_PAD_PX


@dataclass
class KeyDef:
    label: str
    code: str
    x: int
    y: int
    w: int
    h: int

    def contains(self, px: float, py: float) -> bool:
        return (self.x <= px <= self.x + self.w) and (self.y <= py <= self.y + self.h)


def build_qwerty_layout() -> List[KeyDef]:
    """
    Generates a proportional 5-row ANSI QWERTY layout inside a 1000x400 canonical grid.
    """
    keys: List[KeyDef] = []
    margin_x = 16
    margin_y = 16
    gap = 6

    usable_w = CANONICAL_WIDTH - 2 * margin_x
    usable_h = CANONICAL_HEIGHT - 2 * margin_y
    num_rows = 5
    row_h = int((usable_h - (num_rows - 1) * gap) / num_rows)

    # Each tuple: (Display Label, HID Key Code, Relative Width Weight)
    rows = [
        [
            ("`", "`", 1.0), ("1", "1", 1.0), ("2", "2", 1.0), ("3", "3", 1.0),
            ("4", "4", 1.0), ("5", "5", 1.0), ("6", "6", 1.0), ("7", "7", 1.0),
            ("8", "8", 1.0), ("9", "9", 1.0), ("0", "0", 1.0), ("-", "-", 1.0),
            ("=", "=", 1.0), ("BKSP", "backspace", 2.0),
        ],
        [
            ("TAB", "tab", 1.5), ("Q", "q", 1.0), ("W", "w", 1.0), ("E", "e", 1.0),
            ("R", "r", 1.0), ("T", "t", 1.0), ("Y", "y", 1.0), ("U", "u", 1.0),
            ("I", "i", 1.0), ("O", "o", 1.0), ("P", "p", 1.0), ("[", "[", 1.0),
            ("]", "]", 1.0), ("\\", "\\", 1.5),
        ],
        [
            ("CAPS", "caps_lock", 1.8), ("A", "a", 1.0), ("S", "s", 1.0), ("D", "d", 1.0),
            ("F", "f", 1.0), ("G", "g", 1.0), ("H", "h", 1.0), ("J", "j", 1.0),
            ("K", "k", 1.0), ("L", "l", 1.0), (";", ";", 1.0), ("'", "'", 1.0),
            ("ENTER", "enter", 2.2),
        ],
        [
            ("SHIFT", "shift", 2.3), ("Z", "z", 1.0), ("X", "x", 1.0), ("C", "c", 1.0),
            ("V", "v", 1.0), ("B", "b", 1.0), ("N", "n", 1.0), ("M", "m", 1.0),
            (",", ",", 1.0), (".", ".", 1.0), ("/", "/", 1.0), ("RSHIFT", "shift", 2.7),
        ],
        [
            ("CTRL", "ctrl", 1.5), ("WIN", "cmd", 1.25), ("ALT", "alt", 1.25),
            ("SPACE", "space", 6.25),
            ("ALT", "alt", 1.25), ("FN", "fn", 1.25), ("CTRL", "ctrl", 2.25),
        ],
    ]

    for r_idx, row in enumerate(rows):
        total_weight = sum(item[2] for item in row)
        total_gaps = (len(row) - 1) * gap
        unit_w = (usable_w - total_gaps) / total_weight

        cur_x = float(margin_x)
        cur_y = margin_y + r_idx * (row_h + gap)

        for label, code, weight in row:
            w = int(round(unit_w * weight))
            keys.append(KeyDef(label=label, code=code, x=int(round(cur_x)), y=cur_y, w=w, h=row_h))
            cur_x += unit_w * weight + gap

    return keys


def find_key_at(keys: List[KeyDef], px: float, py: float,
                snap_pad: float = KEY_SNAP_PAD_PX) -> Optional[KeyDef]:
    for key in keys:
        if key.contains(px, py):
            return key
    # Snap points falling inside the narrow 6px inter-key gap (within keyboard
    # margins) to the nearest key so border-line hits aren't dropped as None.
    if snap_pad <= 0.0 or not (12.0 <= px <= CANONICAL_WIDTH - 12.0
                               and 12.0 <= py <= CANONICAL_HEIGHT - 12.0):
        return None
    best_key: Optional[KeyDef] = None
    best_d2 = snap_pad * snap_pad
    for key in keys:
        dx = max(key.x - px, 0.0, px - (key.x + key.w))
        dy = max(key.y - py, 0.0, py - (key.y + key.h))
        d2 = dx * dx + dy * dy
        if d2 <= best_d2:
            best_d2 = d2
            best_key = key
    return best_key