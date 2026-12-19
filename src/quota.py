"""In-memory request quotas. Nothing about request content is stored."""

from __future__ import annotations

import threading
import time
from collections import deque


class QuotaExceeded(RuntimeError):
    """Raised when a session or application limit has been reached."""


class SlidingWindow:
    """Thread-safe count of events within a trailing time window."""

    def __init__(self, limit: int, window_s: float, clock=time.monotonic) -> None:
        self.limit, self.window_s, self.clock = limit, window_s, clock
        self._events: deque[float] = deque()
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        with self._lock:
            now = self.clock()
            while self._events and now - self._events[0] >= self.window_s:
                self._events.popleft()
            if len(self._events) >= self.limit:
                return False
            self._events.append(now)
            return True


class Quota:
    """A set of windows that must all admit a request."""

    def __init__(self, *windows: SlidingWindow, label: str) -> None:
        self.windows, self.label = windows, label

    def acquire(self) -> None:
        for window in self.windows:
            if not window.try_acquire():
                raise QuotaExceeded(f"The {self.label} limit has been reached. Try again later.")


class SessionCounter:
    """A lifetime cap for one browser session."""

    def __init__(self, limit: int, label: str) -> None:
        self.limit, self.label, self.used = limit, label, 0

    def acquire(self) -> None:
        if self.used >= self.limit:
            raise QuotaExceeded(f"This session has used its {self.limit} {self.label}.")
        self.used += 1
