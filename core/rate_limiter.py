"""Token-bucket rate limiter for external API calls.

Every collector references this module to enforce the limits defined in CLAUDE.md:
    binance:    1200 req/min
    coingecko:    50 req/min  (free tier)
    twitter:     300 req/15min
    etherscan:     5 req/sec
    github:       60 req/hour (unauthenticated)
    cmc:          30 req/min  (free tier)
    newsapi:      50 req/day (free) / unlimited (paid) — we use a conservative 1/s
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import ClassVar

from core.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Pre-configured limits matching CLAUDE.md
# ---------------------------------------------------------------------------
RATE_LIMITS: dict[str, dict[str, float]] = {
    "binance": {"requests": 1200, "window": 60},
    "coingecko": {"requests": 50, "window": 60},
    "twitter": {"requests": 300, "window": 900},  # 15 min window
    "etherscan": {"requests": 5, "window": 1},
    "github": {"requests": 60, "window": 3600},
    "cmc": {"requests": 30, "window": 60},
    "newsapi": {"requests": 1, "window": 1},  # conservative
    "dune": {"requests": 10, "window": 60},
    "defillama": {"requests": 100, "window": 60},  # public, generous
    "alchemy": {"requests": 300, "window": 60},
}


@dataclass
class TokenBucket:
    """Thread-safe async token bucket.

    Tokens refill at ``capacity / window`` tokens per second.

    Args:
        capacity: Maximum number of tokens (= max burst).
        window: Refill window in seconds (capacity tokens added per window).
    """

    capacity: float
    window: float
    _tokens: float = field(init=False)
    _last_refill: float = field(init=False)
    _lock: asyncio.Lock = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._tokens = self.capacity
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    @property
    def rate(self) -> float:
        """Tokens per second."""
        return self.capacity / self.window

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        added = elapsed * self.rate
        self._tokens = min(self.capacity, self._tokens + added)
        self._last_refill = now

    async def acquire(self, tokens: float = 1.0) -> None:
        """Block until ``tokens`` are available, then consume them.

        Args:
            tokens: Number of tokens to consume (default 1).
        """
        async with self._lock:
            while True:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                # Sleep for the time needed to accumulate enough tokens
                deficit = tokens - self._tokens
                wait = deficit / self.rate
                logger.debug(
                    "Rate limit: waiting %.2fs for %.0f token(s)", wait, tokens
                )
                await asyncio.sleep(wait)


class RateLimiterRegistry:
    """Global registry of per-source TokenBucket instances.

    Usage::

        from core.rate_limiter import get_limiter

        async def fetch_something():
            await get_limiter("binance").acquire()
            # ... make API call ...
    """

    _buckets: ClassVar[dict[str, TokenBucket]] = {}
    _lock: ClassVar[asyncio.Lock | None] = None

    @classmethod
    def _get_lock(cls) -> asyncio.Lock:
        if cls._lock is None:
            cls._lock = asyncio.Lock()
        return cls._lock

    @classmethod
    def get(cls, source: str) -> TokenBucket:
        """Return the TokenBucket for a given API source.

        Creates the bucket on first access using :data:`RATE_LIMITS`.

        Args:
            source: API source key (e.g. ``"binance"``, ``"coingecko"``).

        Returns:
            :class:`TokenBucket` for the source.

        Raises:
            KeyError: If ``source`` is not in :data:`RATE_LIMITS` and no
                      custom bucket has been registered.
        """
        if source not in cls._buckets:
            if source not in RATE_LIMITS:
                raise KeyError(
                    f"Unknown rate-limit source '{source}'. "
                    f"Valid keys: {list(RATE_LIMITS.keys())}"
                )
            cfg = RATE_LIMITS[source]
            cls._buckets[source] = TokenBucket(
                capacity=cfg["requests"],
                window=cfg["window"],
            )
        return cls._buckets[source]

    @classmethod
    def register(cls, source: str, requests: float, window: float) -> None:
        """Register or override a rate limit for a source.

        Args:
            source: API source key.
            requests: Max requests per window.
            window: Window duration in seconds.
        """
        cls._buckets[source] = TokenBucket(capacity=requests, window=window)
        logger.debug(
            "RateLimiter: registered '%s' at %.0f req / %.0fs",
            source,
            requests,
            window,
        )

    @classmethod
    def reset(cls) -> None:
        """Clear all buckets — useful in tests."""
        cls._buckets.clear()


def get_limiter(source: str) -> TokenBucket:
    """Convenience alias for :meth:`RateLimiterRegistry.get`.

    Args:
        source: API source key (e.g. ``"binance"``).

    Returns:
        :class:`TokenBucket` for the source.
    """
    return RateLimiterRegistry.get(source)
