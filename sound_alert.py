"""Single-trigger non-blocking buzzer alert for target lock events."""

import threading
import time

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False


class SoundAlert:
    """Plays a lock-on buzzer sound once when a drone target is newly acquired."""

    def __init__(self, enabled: bool = True, cooldown_s: float = 2.0) -> None:
        self.enabled = enabled
        self.cooldown_s = cooldown_s
        self._last_buzz_time = 0.0
        self._lock = threading.Lock()

    def toggle(self) -> bool:
        """Toggle sound mute state and return the new state."""
        self.enabled = not self.enabled
        return self.enabled

    def trigger_lock_buzzer(self) -> None:
        """Play a short two-tone radar lock buzzer once (respecting cooldown)."""
        if not self.enabled:
            return
        now = time.monotonic()
        with self._lock:
            if now - self._last_buzz_time < self.cooldown_s:
                return
            self._last_buzz_time = now

        thread = threading.Thread(target=self._play_pattern, daemon=True)
        thread.start()

    @staticmethod
    def _play_pattern() -> None:
        if HAS_WINSOUND:
            try:
                # Crisp tactical double-chirp lock buzzer
                winsound.Beep(1450, 120)
                winsound.Beep(1950, 180)
                return
            except RuntimeError:
                pass
        # Fallback terminal bell if winsound is unavailable
        print("\a", end="", flush=True)
