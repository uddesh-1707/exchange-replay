"""Request pacing and daily-limit detection shared by the tau2 runner and the live demo runs."""

from __future__ import annotations

import threading
import time
from collections import deque


def is_daily_limit_error(exc: BaseException) -> bool:
    """True when an HTTP 429 error comes from a per-day quota rather than a per-minute burst."""
    text = str(exc).lower()
    return "perday" in text or "requests per day" in text or "generaterequestsperday" in text


class RatePacer:
    """Sliding 60-second window pacer shared by every worker, so the account's total stays under an RPM limit.

    A caller reserves its dispatch time under the lock and sleeps outside it, so waiting workers do not block each
    other. `penalize` pushes every later dispatch back after a 429, which is how all workers back off together."""

    def __init__(self, rpm: float = 0.0) -> None:
        self.rpm = float(rpm)
        self._times: deque[float] = deque()
        self._lock = threading.Lock()
        self._not_before = 0.0
        self.schedule: list[float] = []

    def wait(self) -> None:
        if self.rpm <= 0:
            return
        with self._lock:
            now = time.monotonic()
            # Dispatches are spread evenly rather than sent in a burst: NVIDIA answered 429 to 16 calls sent in about three
            # seconds, well inside its per-minute limit.
            at = max(now, self._not_before, self._times[-1] + 60.0 / self.rpm if self._times else 0.0)
            while self._times and at - self._times[0] >= 60.0:
                self._times.popleft()
            if len(self._times) >= self.rpm:
                at = max(at, self._times[-int(self.rpm)] + 60.0 + 0.05)
            self._times.append(at)
            self.schedule.append(at)
        delay = at - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def penalize(self, seconds: float) -> None:
        with self._lock:
            self._not_before = max(self._not_before, time.monotonic() + seconds)

    def peak_per_minute(self) -> int:
        """The most dispatches that fell inside any 60-second window: the figure to hold against the account's limit."""
        with self._lock:
            times, peak, lo = list(self.schedule), 0, 0
        for hi, t in enumerate(times):
            while t - times[lo] >= 60.0:
                lo += 1
            peak = max(peak, hi - lo + 1)
        return peak
