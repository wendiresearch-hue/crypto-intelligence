"""Unit tests for core/rate_limiter.py."""

import time

import pytest

from core.rate_limiter import (
    RATE_LIMITS,
    RateLimiterRegistry,
    TokenBucket,
    get_limiter,
)


@pytest.fixture(autouse=True)
def reset_registry():
    """Clear global registry before each test."""
    RateLimiterRegistry.reset()
    yield
    RateLimiterRegistry.reset()


class TestTokenBucket:
    def test_initial_tokens_equal_capacity(self):
        bucket = TokenBucket(capacity=10, window=1)
        assert bucket._tokens == 10

    @pytest.mark.asyncio
    async def test_acquire_reduces_tokens(self):
        bucket = TokenBucket(capacity=10, window=60)
        await bucket.acquire(3)
        # tokens should be approximately 7 (plus small refill during acquire)
        assert bucket._tokens < 8

    @pytest.mark.asyncio
    async def test_acquire_blocks_when_empty(self):
        """Bucket with 1 token per second: second acquire should wait ~1s."""
        bucket = TokenBucket(capacity=1, window=1)
        await bucket.acquire(1)  # consume the only token
        start = time.monotonic()
        await bucket.acquire(1)  # should wait ~1s for refill
        elapsed = time.monotonic() - start
        assert elapsed >= 0.8, f"Expected ~1s wait, got {elapsed:.2f}s"

    @pytest.mark.asyncio
    async def test_burst_up_to_capacity(self):
        """All tokens can be consumed instantly up to capacity."""
        capacity = 5
        bucket = TokenBucket(capacity=capacity, window=60)
        for _ in range(capacity):
            await bucket.acquire(1)
        # Should not have raised or timed out

    def test_rate_property(self):
        bucket = TokenBucket(capacity=120, window=60)
        assert bucket.rate == 2.0  # 2 tokens/sec


class TestRateLimiterRegistry:
    def test_get_known_source(self):
        limiter = get_limiter("binance")
        assert isinstance(limiter, TokenBucket)
        assert limiter.capacity == RATE_LIMITS["binance"]["requests"]

    def test_get_unknown_source_raises(self):
        with pytest.raises(KeyError, match="Unknown rate-limit source"):
            get_limiter("nonexistent_api_xyz")

    def test_same_source_returns_same_instance(self):
        a = get_limiter("coingecko")
        b = get_limiter("coingecko")
        assert a is b

    def test_register_custom_source(self):
        RateLimiterRegistry.register("custom_api", requests=100, window=30)
        limiter = get_limiter("custom_api")
        assert limiter.capacity == 100
        assert limiter.window == 30

    def test_register_overrides_existing(self):
        get_limiter("coingecko")  # initialize
        RateLimiterRegistry.register("coingecko", requests=500, window=60)
        limiter = get_limiter("coingecko")
        assert limiter.capacity == 500

    def test_reset_clears_all_buckets(self):
        get_limiter("binance")
        get_limiter("coingecko")
        RateLimiterRegistry.reset()
        # After reset, new instances should be created
        limiter = get_limiter("binance")
        assert limiter._tokens == RATE_LIMITS["binance"]["requests"]


class TestRateLimits:
    def test_all_expected_sources_present(self):
        expected = {"binance", "coingecko", "twitter", "etherscan", "github", "cmc"}
        assert expected.issubset(RATE_LIMITS.keys())

    def test_binance_limit(self):
        assert RATE_LIMITS["binance"]["requests"] == 1200
        assert RATE_LIMITS["binance"]["window"] == 60

    def test_coingecko_free_tier_limit(self):
        assert RATE_LIMITS["coingecko"]["requests"] == 50

    def test_etherscan_per_second_limit(self):
        assert RATE_LIMITS["etherscan"]["requests"] == 5
        assert RATE_LIMITS["etherscan"]["window"] == 1
