"""Only one local app runs per data folder: starting it again opens the one that is running."""

import time
from pathlib import Path
from typing import Optional

from fasteners import InterProcessLock


class RunningApp:
    """Holds a lock for as long as the app runs. The system drops it when the program ends, even after a crash."""

    def __init__(self, folder: Path) -> None:
        self._lock = InterProcessLock(str(folder / "running.lock"))
        self._port = folder / "running.port"

    def claim(self) -> bool:
        """False when another start already runs."""
        if not self._lock.acquire(blocking=False):
            return False
        self._port.unlink(missing_ok=True)  # left by a start that crashed
        return True

    def announce(self, port: int) -> None:
        """Written once the app answers, so that a second start never opens a page that is not there yet."""
        self._port.write_text(str(port), encoding="ascii")

    def port(self, wait_seconds: float = 0) -> Optional[int]:
        """The port of the running app; None while it is still starting."""
        until = time.monotonic() + wait_seconds
        while True:
            try:
                return int(self._port.read_text(encoding="ascii"))
            except (FileNotFoundError, ValueError):
                if time.monotonic() >= until:
                    return None
                time.sleep(0.2)

    def release(self) -> None:
        self._port.unlink(missing_ok=True)
        self._lock.release()
