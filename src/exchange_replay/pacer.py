"""Request pacing and daily-limit detection shared by the tau2 runner and the live demo runs."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable


def is_daily_limit_error(exc: BaseException) -> bool:
    """True when an HTTP 429 error comes from a per-day quota rather than a per-minute burst."""
    text = str(exc).lower()
    return "perday" in text or "requests per day" in text or "generaterequestsperday" in text


class RatePacer:
    """Sliding 60-second window pacer shared by every worker, so the account's total stays under an RPM limit.

    A caller reserves its dispatch time under the lock and sleeps outside it, so waiting workers do not block each
    other. `penalize` pushes every later dispatch back after a 429, which is how all workers back off together."""

    def __init__(
        self, rpm: float = 0.0, *, clock: Callable[[], float] | None = None, sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.rpm = float(rpm)
        # Looked up on each call, not bound here: tests of the tau2 runner replace time.monotonic and time.sleep on the
        # shared module after the pacer exists, and a default bound at import would keep the real clock.
        self._clock = clock or (lambda: time.monotonic())
        self._sleep = sleep or (lambda seconds: time.sleep(seconds))
        self._times: deque[float] = deque()
        self._lock = threading.Lock()
        self._not_before = 0.0
        self.schedule: list[float] = []

    def wait(self) -> None:
        if self.rpm <= 0:
            return
        with self._lock:
            now = self._clock()
            # Dispatches are spread evenly rather than sent in a burst: NVIDIA answered 429 to 16 calls sent in about three
            # seconds, well inside its per-minute limit.
            at = max(now, self._not_before, self._times[-1] + 60.0 / self.rpm if self._times else 0.0)
            while self._times and at - self._times[0] >= 60.0:
                self._times.popleft()
            if len(self._times) >= self.rpm:
                at = max(at, self._times[-int(self.rpm)] + 60.0 + 0.05)
            self._times.append(at)
            self.schedule.append(at)
        delay = at - self._clock()
        if delay > 0:
            self._sleep(delay)

    def penalize(self, seconds: float) -> None:
        with self._lock:
            self._not_before = max(self._not_before, self._clock() + seconds)

    def dispatched_in_last_minute(self) -> int:
        """Dispatches sent, retries included, in the 60 seconds up to now; reserved future slots are not counted."""
        with self._lock:
            now = self._clock()
            return sum(1 for t in self.schedule if now - 60.0 < t <= now)

    def peak_per_minute(self) -> int:
        """The most dispatches that fell inside any 60-second window: the figure to hold against the account's limit."""
        with self._lock:
            times, peak, lo = list(self.schedule), 0, 0
        for hi, t in enumerate(times):
            while t - times[lo] >= 60.0:
                lo += 1
            peak = max(peak, hi - lo + 1)
        return peak


class SlidingWindowLimiter:
    """Allow at most ``limit`` events per key in any ``window`` seconds."""

    # Bounds memory when many addresses pass through; keys idle for a whole window carry no state.
    _PRUNE_AT = 5000

    def __init__(self, limit: int, window: float = 60.0, clock: Callable[[], float] | None = None) -> None:
        self.limit = limit
        self.window = window
        self.clock = clock or (lambda: time.monotonic())
        self._hits: dict[str, deque[float]] = {}
        # Sign-in and request checks arrive on worker threads.
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        with self._lock:
            return self._allow(key)

    def _allow(self, key: str) -> bool:
        now = self.clock()
        if len(self._hits) > self._PRUNE_AT:
            self._hits = {k: q for k, q in self._hits.items() if q and now - q[-1] < self.window}
        hits = self._hits.setdefault(key, deque())
        while hits and now - hits[0] >= self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True
