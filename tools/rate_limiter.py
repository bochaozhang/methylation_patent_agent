"""
Rate limiter with exponential back-off and per-domain token buckets.
"""
from __future__ import annotations

import asyncio
import random
import time
from collections import defaultdict
from typing import Optional

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)


class RateLimiter:
    """Simple async token-bucket rate limiter."""

    def __init__(self, calls_per_minute: int = 30):
        self.calls_per_minute = calls_per_minute
        self._interval = 60.0 / calls_per_minute
        self._last_call: float = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self._interval - (now - self._last_call)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()


class ScrapingDelay:
    """Random delay helper for polite web scraping."""

    def __init__(self, min_seconds: float = 2.0, max_seconds: float = 5.0):
        self.min_seconds = min_seconds
        self.max_seconds = max_seconds

    async def wait(self) -> None:
        delay = random.uniform(self.min_seconds, self.max_seconds)
        await asyncio.sleep(delay)

    def wait_sync(self) -> None:
        delay = random.uniform(self.min_seconds, self.max_seconds)
        time.sleep(delay)


def make_retry_decorator(max_attempts: int = 3, min_wait: float = 2, max_wait: float = 10):
    """Return a tenacity retry decorator for HTTP calls."""
    import httpx
    return retry(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=1, min=min_wait, max=max_wait),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
        reraise=True,
    )
