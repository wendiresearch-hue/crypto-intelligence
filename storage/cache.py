"""Cache implementations — Redis-backed and in-process fallback.

Two classes are provided:

``SimpleCache``
    Pure-Python dict with per-key TTL.  No external services required.
    Use for development, testing, and environments where Redis is unavailable.
    Not thread-safe for concurrent writers — adequate for a single-process API.

``Cache``
    Redis-backed cache with JSON serialisation.  Falls back gracefully on
    connection errors (returns None / skips writes) so the caller never
    hard-fails due to cache unavailability.
"""

from __future__ import annotations

import json
import time
from typing import Any

from core.exceptions import CacheError
from core.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# SimpleCache — no external dependencies
# ---------------------------------------------------------------------------


class SimpleCache:
    """In-process dict-based cache with per-key TTL.

    Suitable for development and testing.  Keys expire lazily (on ``get()``
    or ``exists()`` call) rather than via a background thread.

    Args:
        default_ttl: Default TTL in seconds (default 300 s = 5 min).
    """

    def __init__(self, default_ttl: int = 300) -> None:
        self.default_ttl = default_ttl
        self._store: dict[str, tuple[Any, float]] = {}  # key → (value, expiry)

    def get(self, key: str) -> Any | None:
        """Return the cached value or ``None`` if absent / expired.

        Args:
            key: Cache key.

        Returns:
            Stored value, or ``None``.
        """
        entry = self._store.get(key)
        if entry is None:
            return None
        value, expiry = entry
        if time.monotonic() > expiry:
            del self._store[key]
            return None
        return value

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        """Store a value with a TTL.

        Args:
            key: Cache key.
            value: Any picklable / JSON-serialisable value.
            ttl_seconds: Seconds until expiry (default: ``self.default_ttl``).
        """
        ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl
        self._store[key] = (value, time.monotonic() + ttl)

    def delete(self, key: str) -> None:
        """Remove a key from the cache.

        Args:
            key: Cache key.
        """
        self._store.pop(key, None)

    def exists(self, key: str) -> bool:
        """Return True if the key exists and has not expired.

        Args:
            key: Cache key.

        Returns:
            True if the key is live.
        """
        return self.get(key) is not None

    def clear(self) -> None:
        """Remove all entries from the cache."""
        self._store.clear()

    def __len__(self) -> int:
        """Return the number of non-expired entries (approximate)."""
        now = time.monotonic()
        return sum(1 for _, expiry in self._store.values() if expiry > now)


# ---------------------------------------------------------------------------
# Cache — Redis-backed
# ---------------------------------------------------------------------------


class Cache:
    """Redis cache wrapper with JSON serialisation and graceful degradation.

    All methods catch exceptions and log warnings rather than raising, so
    cache failures never propagate to the caller.

    Args:
        redis_url: Redis connection URL.  Defaults to ``REDIS_URL`` env var.
    """

    def __init__(self, redis_url: str | None = None) -> None:
        from core.config import get_config

        cfg = get_config()
        self.redis_url = redis_url or cfg.storage.redis_url
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                import redis  # type: ignore[import-untyped]

                self._client = redis.from_url(self.redis_url, decode_responses=True)
                self._client.ping()
                logger.info("Redis connected: %s", self.redis_url)
            except ImportError as exc:
                raise CacheError(
                    "redis not installed — run: pip install redis"
                ) from exc
            except Exception as exc:
                raise CacheError(f"Redis connection failed: {exc}") from exc
        return self._client

    def get(self, key: str) -> Any | None:
        """Return the cached value or ``None`` if absent / expired.

        Args:
            key: Cache key.

        Returns:
            Deserialised value, or ``None``.
        """
        try:
            raw = self._get_client().get(key)
            return json.loads(raw) if raw is not None else None
        except Exception as exc:
            logger.warning("Cache.get key='%s': %s", key, exc)
            return None

    def set(self, key: str, value: Any, ttl_seconds: int = 300) -> None:
        """Store a JSON-serialisable value with a TTL.

        Args:
            key: Cache key.
            value: Value to store.
            ttl_seconds: Seconds until expiry (default 5 min).
        """
        try:
            self._get_client().setex(key, ttl_seconds, json.dumps(value, default=str))
        except Exception as exc:
            logger.warning("Cache.set key='%s': %s", key, exc)

    def delete(self, key: str) -> None:
        """Remove a key from the cache.

        Args:
            key: Cache key.
        """
        try:
            self._get_client().delete(key)
        except Exception as exc:
            logger.warning("Cache.delete key='%s': %s", key, exc)

    def exists(self, key: str) -> bool:
        """Return True if the key exists and has not expired.

        Args:
            key: Cache key.

        Returns:
            True if the key is live.
        """
        try:
            return bool(self._get_client().exists(key))
        except Exception:
            return False


# ---------------------------------------------------------------------------
# CacheLayer — async interface with statistics
# ---------------------------------------------------------------------------


class CacheLayer:
    """Async cache interface wrapping :class:`SimpleCache` with hit/miss tracking.

    Provides ``async``-compatible ``get``/``set``/``delete``/``exists``/``clear``
    methods and a ``stats()`` method returning cumulative counters.

    Args:
        default_ttl: Default TTL in seconds (default 300 s = 5 min).
    """

    def __init__(self, default_ttl: int = 300) -> None:
        self._cache = SimpleCache(default_ttl=default_ttl)
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    async def get(self, key: str) -> Any | None:
        """Return the cached value, incrementing hit or miss counter.

        Args:
            key: Cache key.

        Returns:
            Stored value, or ``None`` on cache miss / expiry.
        """
        value = self._cache.get(key)
        if value is None:
            self._misses += 1
        else:
            self._hits += 1
        return value

    async def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        """Store a value with an optional TTL.

        Args:
            key: Cache key.
            value: Any JSON-serialisable value.
            ttl_seconds: Seconds until expiry (default: ``self._cache.default_ttl``).
        """
        self._cache.set(key, value, ttl_seconds)

    async def delete(self, key: str) -> None:
        """Remove a key from the cache, incrementing eviction counter if it existed.

        Args:
            key: Cache key.
        """
        existed = self._cache.exists(key)
        self._cache.delete(key)
        if existed:
            self._evictions += 1

    async def exists(self, key: str) -> bool:
        """Return True if the key exists and has not expired.

        Args:
            key: Cache key.

        Returns:
            True if the key is live.
        """
        return self._cache.exists(key)

    async def clear(self) -> None:
        """Remove all entries, counting each as an eviction."""
        count = len(self._cache)
        self._cache.clear()
        self._evictions += count

    async def stats(self) -> dict[str, Any]:
        """Return cumulative cache statistics.

        Returns:
            Dict with keys ``hits``, ``misses``, ``evictions``, ``size``,
            and ``hit_rate`` (fraction of accesses that were hits, 0–1).
        """
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0
        return {
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "size": len(self._cache),
            "hit_rate": round(hit_rate, 4),
        }
