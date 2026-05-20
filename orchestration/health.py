"""System health checks — verifies all service dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class HealthStatus:
    service: str
    healthy: bool
    detail: str = ""


async def check_all() -> dict[str, Any]:
    """Run all health checks and return a consolidated status.

    Returns:
        Dict with ``healthy`` boolean and per-service ``checks`` list.
    """
    checks = await check_storage() + await check_external_apis()
    all_healthy = all(c.healthy for c in checks)

    if all_healthy:
        logger.info("Health check: all services GREEN")
    else:
        failed = [c.service for c in checks if not c.healthy]
        logger.warning("Health check: services DOWN — %s", failed)

    return {
        "healthy": all_healthy,
        "checks": [
            {"service": c.service, "healthy": c.healthy, "detail": c.detail}
            for c in checks
        ],
    }


async def check_storage() -> list[HealthStatus]:
    """Verify DuckDB and SQLite storage backends."""
    results: list[HealthStatus] = []

    # DuckDB
    try:
        from storage.timeseries_db import TimeSeriesDB

        db = TimeSeriesDB()
        db._get_conn()
        db.close()
        results.append(HealthStatus("duckdb", True, "connected"))
    except Exception as exc:
        results.append(HealthStatus("duckdb", False, str(exc)))

    # SQLite
    try:
        from storage.document_store import DocumentStore

        store = DocumentStore()
        store._get_conn()
        store.close()
        results.append(HealthStatus("sqlite", True, "connected"))
    except Exception as exc:
        results.append(HealthStatus("sqlite", False, str(exc)))

    # Redis
    try:
        from storage.cache import Cache

        cache = Cache()
        cache._get_client()
        results.append(HealthStatus("redis", True, "connected"))
    except Exception as exc:
        results.append(HealthStatus("redis", False, str(exc)))

    return results


async def check_external_apis() -> list[HealthStatus]:
    """Ping external APIs to verify connectivity."""
    results: list[HealthStatus] = []

    # Binance
    try:
        import aiohttp

        async with aiohttp.ClientSession() as session:
            async with session.get(
                "https://api.binance.com/api/v3/ping",
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                ok = resp.status == 200
                results.append(HealthStatus("binance", ok, f"HTTP {resp.status}"))
    except Exception as exc:
        results.append(HealthStatus("binance", False, str(exc)))

    # CoinGecko
    try:
        import aiohttp

        async with aiohttp.ClientSession() as session:
            async with session.get(
                "https://api.coingecko.com/api/v3/ping",
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                ok = resp.status == 200
                results.append(HealthStatus("coingecko", ok, f"HTTP {resp.status}"))
    except Exception as exc:
        results.append(HealthStatus("coingecko", False, str(exc)))

    return results
