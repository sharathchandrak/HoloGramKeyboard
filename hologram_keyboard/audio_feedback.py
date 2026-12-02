import numpy as np

try:
    import pygame
    PYGAME_AVAILABLE = True
except Exception:
    pygame = None
    PYGAME_AVAILABLE = False


class ClickAudio:
    def __init__(self):
        self.enabled = False
        self.click_sound = None

        if not PYGAME_AVAILABLE:
            print("[WARN] Audio feedback disabled: pygame is not installed")
            return

        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=256)
        except Exception:
            try:
                pygame.mixer.init()  # Fall back to backend defaults
            except Exception as e:
                print(f"[WARN] Audio feedback disabled: {e}")
                return

        try:
            self.click_sound = self._synthesize_click()
            self.enabled = True
        except Exception as e:
            print(f"[WARN] Audio feedback disabled: {e}")

    def _synthesize_click(self):
        init = pygame.mixer.get_init()
        sample_rate = init[0] if init else 44100
        channels = init[2] if init else 1

        duration = 0.018  # 18 ms crisp transient click
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        envelope = np.exp(-t * 280.0)
        wave = (np.sin(2 * np.pi * 1200 * t) + 0.5 * np.sin(2 * np.pi * 2400 * t)) * envelope
        audio_int16 = np.int16(wave / np.max(np.abs(wave)) * 16000)

        if channels >= 2:
            # sndarray requires the sample array to match the mixer channel count
            audio_int16 = np.repeat(audio_int16[:, None], 2, axis=1).astype(np.int16)

        return pygame.sndarray.make_sound(np.ascontiguousarray(audio_int16))

    def play_click(self):
        if self.enabled and self.click_sound is not None:
            self.click_sound.play()