"""The rate limiter is pure logic, so it is tested with a fake clock."""

from __future__ import annotations

from api.rate_limit import LIMITED_PATHS, RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_limiter(limit: int = 3, window: float = 60.0) -> tuple[RateLimiter, FakeClock]:
    clock = FakeClock()
    limiter = RateLimiter(limit=limit, window_seconds=window, _clock=clock)
    return limiter, clock


def test_allows_requests_up_to_the_limit() -> None:
    limiter, _ = make_limiter(limit=3)

    assert [limiter.check("1.2.3.4") for _ in range(3)] == [None, None, None]


def test_rejects_the_request_after_the_limit_with_retry_after() -> None:
    limiter, clock = make_limiter(limit=2, window=60.0)
    limiter.check("1.2.3.4")
    limiter.check("1.2.3.4")
    clock.advance(15.0)

    retry_after = limiter.check("1.2.3.4")

    assert retry_after == 45.0


def test_window_resets_after_it_expires() -> None:
    limiter, clock = make_limiter(limit=1, window=60.0)
    assert limiter.check("1.2.3.4") is None
    assert limiter.check("1.2.3.4") is not None

    clock.advance(60.0)

    assert limiter.check("1.2.3.4") is None


def test_limits_are_per_client() -> None:
    limiter, _ = make_limiter(limit=1)

    assert limiter.check("alice") is None
    assert limiter.check("bob") is None
    assert limiter.check("alice") is not None


def test_zero_limit_disables_the_limiter() -> None:
    limiter, _ = make_limiter(limit=0)

    assert all(limiter.check("1.2.3.4") is None for _ in range(50))


def test_limited_paths_cover_the_expensive_endpoints() -> None:
    assert "/api/query" in LIMITED_PATHS
    assert "/api/upload" in LIMITED_PATHS
