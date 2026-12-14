"""A tiny in-process rate limiter for the expensive API endpoints.

The Docker deployment is a single Uvicorn process, so a fixed-window counter in
memory is enough to stop one client from hammering query/upload (and burning LLM
tokens). Multi-replica deployments would need a shared store; that trade-off is
documented in the README.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

# POST endpoints that cost CPU, disk, or LLM tokens.
LIMITED_PATHS = (
    "/api/query",
    "/api/upload",
    "/api/demo/reviewer-check",
    "/api/load-samples",
)


@dataclass
class _Window:
    count: int = 0
    reset_at: float = 0.0


@dataclass
class RateLimiter:
    """Fixed-window limiter keyed by client identity.

    ``limit`` is the number of requests allowed per window. ``limit <= 0``
    disables the limiter entirely.
    """

    limit: int
    window_seconds: float = 60.0
    _windows: dict[str, _Window] = field(default_factory=dict, repr=False)
    _clock: object = time.monotonic

    def check(self, key: str) -> float | None:
        """Return ``None`` when allowed, or the seconds until the window resets."""
        if self.limit <= 0:
            return None
        now = self._now()
        window = self._windows.get(key)
        if window is None or now >= window.reset_at:
            self._windows[key] = _Window(count=1, reset_at=now + self.window_seconds)
            self._prune(now)
            return None
        if window.count >= self.limit:
            return max(window.reset_at - now, 0.0)
        window.count += 1
        return None

    def _now(self) -> float:
        return float(self._clock())  # type: ignore[operator]

    def _prune(self, now: float) -> None:
        """Drop expired windows so the dict cannot grow without bound."""
        if len(self._windows) < 1024:
            return
        for key in [k for k, w in self._windows.items() if now >= w.reset_at]:
            del self._windows[key]
