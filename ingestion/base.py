"""Abstract base class for all data collectors."""

from __future__ import annotations

import asyncio
import hashlib
import json
from abc import ABC, abstractmethod
from typing import Any

from core.config import Config, get_config
from core.logger import get_logger
from core.rate_limiter import TokenBucket, get_limiter
from core.types import CollectionResult


class BaseCollector(ABC):
    """All collectors inherit from this class and implement :meth:`fetch`.

    Subclasses declare their ``_source_key`` class variable so the base class
    can automatically acquire the right rate-limit token before every request.

    Example::

        class BinanceCollector(BaseCollector):
            _source_key = "binance"
    """

    _source_key: str = ""  # override in subclass to enable rate limiting

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or get_config()
        self.logger = get_logger(self.__class__.__name__)
        self._limiter: TokenBucket | None = (
            get_limiter(self._source_key) if self._source_key else None
        )

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    async def fetch(self, **kwargs: Any) -> CollectionResult:
        """Fetch data from the remote source.

        Args:
            **kwargs: Source-specific parameters (symbol, timeframe, etc.).

        Returns:
            :class:`~core.types.CollectionResult` with data, errors, metadata.
        """

    # ------------------------------------------------------------------
    # Rate-limiting helpers
    # ------------------------------------------------------------------

    async def _acquire(self, tokens: float = 1.0) -> None:
        """Consume rate-limit tokens before making an API request.

        Args:
            tokens: Weight of the upcoming request (default 1).
                    Binance uses weighted request counts.
        """
        if self._limiter is not None:
            await self._limiter.acquire(tokens)

    # ------------------------------------------------------------------
    # Retry with exponential backoff
    # ------------------------------------------------------------------

    async def _retry(
        self,
        coro_factory: Any,
        retries: int = 3,
        base_delay: float = 1.0,
    ) -> Any:
        """Run a coroutine with exponential backoff on failure.

        Automatically acquires a rate-limit token before the *first* attempt
        only. Subsequent retries wait for the backoff duration but do NOT
        re-acquire tokens (the original token was consumed; a new one would
        fire too quickly after a 429).

        Args:
            coro_factory: Zero-argument callable that returns a coroutine.
            retries: Maximum number of attempts.
            base_delay: Initial delay in seconds (doubles on each attempt).

        Returns:
            The return value of the successful coroutine.

        Raises:
            Exception: The last exception if all retries are exhausted.
        """
        from core.exceptions import RateLimitError

        last_exc: Exception | None = None
        for attempt in range(retries):
            try:
                await self._acquire()
                return await coro_factory()
            except RateLimitError as exc:
                # On a 429 always add a longer back-off
                last_exc = exc
                delay = max(base_delay * (2**attempt), 5.0)
                self.logger.warning(
                    "Rate limit hit on attempt %d/%d — sleeping %.1fs",
                    attempt + 1,
                    retries,
                    delay,
                )
                await asyncio.sleep(delay)
            except Exception as exc:
                last_exc = exc
                delay = base_delay * (2**attempt)
                self.logger.warning(
                    "Attempt %d/%d failed: %s — retrying in %.1fs",
                    attempt + 1,
                    retries,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
        raise last_exc  # type: ignore[misc]

    # ------------------------------------------------------------------
    # Optional cache-aware fetch
    # ------------------------------------------------------------------

    async def fetch_cached(
        self,
        cache_key: str,
        ttl: int = 300,
        **kwargs: Any,
    ) -> CollectionResult:
        """Try the Redis cache before hitting the external API.

        If the cache is unavailable the request falls through silently.

        Args:
            cache_key: Unique string that identifies this specific request.
            ttl: Cache TTL in seconds (default 5 min).
            **kwargs: Forwarded to :meth:`fetch`.

        Returns:
            :class:`~core.types.CollectionResult` (from cache or live).
        """
        try:
            from storage.cache import Cache

            cache = Cache()
            cached = cache.get(cache_key)
            if cached is not None:
                self.logger.debug("Cache hit: %s", cache_key)
                return CollectionResult(**cached)
        except Exception as exc:
            self.logger.debug("Cache unavailable (%s) — fetching live", exc)

        result = await self.fetch(**kwargs)

        try:
            from storage.cache import Cache

            cache = Cache()
            cache.set(
                cache_key,
                {
                    "data": result.data,
                    "errors": result.errors,
                    "metadata": result.metadata,
                },
                ttl_seconds=ttl,
            )
        except Exception:
            pass  # cache write failure is non-fatal

        return result

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def make_cache_key(source: str, **params: Any) -> str:
        """Build a deterministic cache key from source name and request params.

        Args:
            source: Collector name (e.g. ``"binance"``).
            **params: Request parameters to include in the key.

        Returns:
            Short hex digest string suitable as a Redis key.
        """
        raw = json.dumps({"source": source, **params}, sort_keys=True, default=str)
        digest = hashlib.md5(raw.encode()).hexdigest()[:12]
        return f"ci:{source}:{digest}"
