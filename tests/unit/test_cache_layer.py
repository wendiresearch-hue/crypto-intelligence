"""Unit tests for the CacheLayer async wrapper."""

from __future__ import annotations

import asyncio

import pytest

from storage.cache import CacheLayer


@pytest.fixture
def cache() -> CacheLayer:
    return CacheLayer(default_ttl=60)


# ---------------------------------------------------------------------------
# get / set
# ---------------------------------------------------------------------------


class TestCacheLayerGetSet:
    async def test_get_returns_none_on_miss(self, cache: CacheLayer) -> None:
        assert await cache.get("missing_key") is None

    async def test_set_and_get_string(self, cache: CacheLayer) -> None:
        await cache.set("k", "hello")
        assert await cache.get("k") == "hello"

    async def test_set_and_get_dict(self, cache: CacheLayer) -> None:
        await cache.set("data", {"price": 65000.0})
        assert await cache.get("data") == {"price": 65000.0}

    async def test_set_and_get_list(self, cache: CacheLayer) -> None:
        await cache.set("lst", [1, 2, 3])
        assert await cache.get("lst") == [1, 2, 3]

    async def test_set_with_custom_ttl(self, cache: CacheLayer) -> None:
        await cache.set("short", "val", ttl_seconds=3600)
        assert await cache.get("short") == "val"

    async def test_expired_key_returns_none(self) -> None:
        short_cache = CacheLayer(default_ttl=1)
        await short_cache.set("x", "val")
        await asyncio.sleep(1.05)
        assert await short_cache.get("x") is None

    async def test_overwrite_updates_value(self, cache: CacheLayer) -> None:
        await cache.set("k", "v1")
        await cache.set("k", "v2")
        assert await cache.get("k") == "v2"


# ---------------------------------------------------------------------------
# delete
# ---------------------------------------------------------------------------


class TestCacheLayerDelete:
    async def test_delete_removes_key(self, cache: CacheLayer) -> None:
        await cache.set("k", "v")
        await cache.delete("k")
        assert await cache.get("k") is None

    async def test_delete_nonexistent_no_error(self, cache: CacheLayer) -> None:
        await cache.delete("does_not_exist")  # must not raise

    async def test_delete_increments_evictions(self, cache: CacheLayer) -> None:
        await cache.set("k", "v")
        before = (await cache.stats())["evictions"]
        await cache.delete("k")
        after = (await cache.stats())["evictions"]
        assert after == before + 1

    async def test_delete_nonexistent_does_not_increment_evictions(
        self, cache: CacheLayer
    ) -> None:
        before = (await cache.stats())["evictions"]
        await cache.delete("ghost")
        after = (await cache.stats())["evictions"]
        assert after == before


# ---------------------------------------------------------------------------
# exists
# ---------------------------------------------------------------------------


class TestCacheLayerExists:
    async def test_true_for_live_key(self, cache: CacheLayer) -> None:
        await cache.set("k", 42)
        assert await cache.exists("k") is True

    async def test_false_for_missing_key(self, cache: CacheLayer) -> None:
        assert await cache.exists("no_such") is False

    async def test_false_after_delete(self, cache: CacheLayer) -> None:
        await cache.set("k", "v")
        await cache.delete("k")
        assert await cache.exists("k") is False


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------


class TestCacheLayerClear:
    async def test_clear_removes_all_entries(self, cache: CacheLayer) -> None:
        await cache.set("a", 1)
        await cache.set("b", 2)
        await cache.clear()
        assert await cache.get("a") is None
        assert await cache.get("b") is None

    async def test_clear_increments_evictions_by_size(self, cache: CacheLayer) -> None:
        await cache.set("a", 1)
        await cache.set("b", 2)
        before = (await cache.stats())["evictions"]
        await cache.clear()
        after = (await cache.stats())["evictions"]
        assert after == before + 2

    async def test_clear_resets_size_to_zero(self, cache: CacheLayer) -> None:
        await cache.set("a", 1)
        await cache.clear()
        s = await cache.stats()
        assert s["size"] == 0


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------


class TestCacheLayerStats:
    async def test_stats_has_required_keys(self, cache: CacheLayer) -> None:
        s = await cache.stats()
        for key in ("hits", "misses", "evictions", "size", "hit_rate"):
            assert key in s

    async def test_initial_stats_all_zero(self, cache: CacheLayer) -> None:
        s = await cache.stats()
        assert s["hits"] == 0
        assert s["misses"] == 0
        assert s["evictions"] == 0
        assert s["size"] == 0
        assert s["hit_rate"] == 0.0

    async def test_hit_increments_hits(self, cache: CacheLayer) -> None:
        await cache.set("k", "v")
        await cache.get("k")
        s = await cache.stats()
        assert s["hits"] == 1

    async def test_miss_increments_misses(self, cache: CacheLayer) -> None:
        await cache.get("missing")
        s = await cache.stats()
        assert s["misses"] == 1

    async def test_hit_rate_zero_when_no_accesses(self, cache: CacheLayer) -> None:
        s = await cache.stats()
        assert s["hit_rate"] == 0.0

    async def test_hit_rate_computed_correctly(self, cache: CacheLayer) -> None:
        await cache.set("k", "v")
        await cache.get("k")  # hit
        await cache.get("k")  # hit
        await cache.get("no")  # miss
        s = await cache.stats()
        assert abs(s["hit_rate"] - 2 / 3) < 0.01

    async def test_size_reflects_live_entries(self, cache: CacheLayer) -> None:
        await cache.set("a", 1)
        await cache.set("b", 2)
        s = await cache.stats()
        assert s["size"] == 2

    async def test_size_decreases_after_delete(self, cache: CacheLayer) -> None:
        await cache.set("a", 1)
        await cache.set("b", 2)
        await cache.delete("a")
        s = await cache.stats()
        assert s["size"] == 1

    async def test_multiple_hits_accumulate(self, cache: CacheLayer) -> None:
        await cache.set("k", "v")
        for _ in range(5):
            await cache.get("k")
        s = await cache.stats()
        assert s["hits"] == 5

    async def test_hit_rate_all_hits(self, cache: CacheLayer) -> None:
        await cache.set("k", "v")
        await cache.get("k")
        s = await cache.stats()
        assert s["hit_rate"] == 1.0

    async def test_hit_rate_all_misses(self, cache: CacheLayer) -> None:
        await cache.get("x")
        await cache.get("y")
        s = await cache.stats()
        assert s["hit_rate"] == 0.0
