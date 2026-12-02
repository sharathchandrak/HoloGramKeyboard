from .config import OUTPUT_MODE

try:
    from pynput.keyboard import Controller, Key
    PYNPUT_AVAILABLE = True
except Exception:
    Controller = None
    Key = None
    PYNPUT_AVAILABLE = False

SPECIAL_KEYS = {
    "backspace": Key.backspace,
    "tab": Key.tab,
    "caps_lock": Key.caps_lock,
    "enter": Key.enter,
    "shift": Key.shift,
    "ctrl": Key.ctrl,
    "cmd": Key.cmd,
    "alt": Key.alt,
    "space": Key.space,
} if PYNPUT_AVAILABLE else {}


class HIDDispatcher:
    def __init__(self):
        self.mode = OUTPUT_MODE
        self.kb = Controller() if PYNPUT_AVAILABLE else None
        self._warned = False
        if not PYNPUT_AVAILABLE:
            print("[WARN] pynput unavailable: LOCAL_OS typing disabled (DRY_RUN still works)")

    def toggle_mode(self):
        self.mode = "LOCAL_OS" if self.mode == "DRY_RUN" else "DRY_RUN"
        print(f"[INFO] Switched output mode to: {self.mode}")

    def send_key(self, key_code: str):
        if key_code == "fn":
            return

        if self.mode == "DRY_RUN":
            print(f"[DRY_RUN KEY] -> {key_code.upper()}")
            return

        if self.mode == "LOCAL_OS":
            if self.kb is None:
                if not self._warned:
                    print("[WARN] LOCAL_OS requested but pynput is unavailable; printing instead")
                    self._warned = True
                print(f"[DRY_RUN KEY] -> {key_code.upper()}")
                return
            target = SPECIAL_KEYS.get(key_code, key_code)
            self.kb.press(target)
            self.kb.release(target)