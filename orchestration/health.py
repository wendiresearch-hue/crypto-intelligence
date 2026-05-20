"""System health checks — verifies all service dependencies.

Two interfaces are provided:

- Module-level functions :func:`check_all`, :func:`check_storage`,
  :func:`check_external_apis` — used by the existing REST API routes.
- :class:`HealthChecker` — object-based interface with finer-grained
  methods and an Anthropic LLM availability check.
"""

from __future__ import annotations

import asyncio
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


# ---------------------------------------------------------------------------
# HealthChecker — object-based interface with LLM availability check
# ---------------------------------------------------------------------------


class HealthChecker:
    """Class-based health checker with individual check methods.

    Args:
        config: Optional :class:`~core.config.Config` (defaults to singleton).
    """

    def __init__(self, config: Any | None = None) -> None:
        from core.config import get_config

        self._config = config or get_config()
        self._logger = get_logger(self.__class__.__name__)

    async def check_api_connectivity(self) -> dict[str, Any]:
        """Ping external market data APIs.

        Returns:
            Dict with ``status`` (``"ok"`` or ``"degraded"``) and ``issues`` list.
        """
        statuses = await check_external_apis()
        issues = [f"{s.service}: {s.detail}" for s in statuses if not s.healthy]
        return {
            "status": "ok" if not issues else "degraded",
            "issues": issues,
            "checks": [{"service": s.service, "healthy": s.healthy, "detail": s.detail} for s in statuses],
        }

    async def check_database_health(self) -> dict[str, Any]:
        """Verify DuckDB and SQLite storage backends.

        Returns:
            Dict with ``status`` and ``issues`` list.
        """
        statuses = await check_storage()
        issues = [f"{s.service}: {s.detail}" for s in statuses if not s.healthy]
        return {
            "status": "ok" if not issues else "degraded",
            "issues": issues,
            "checks": [{"service": s.service, "healthy": s.healthy, "detail": s.detail} for s in statuses],
        }

    async def check_llm_availability(self) -> dict[str, Any]:
        """Test Anthropic API with a minimal message call.

        Returns:
            Dict with ``status`` (``"ok"`` or ``"error"``) and ``issues`` list.
        """
        key = self._config.llm.anthropic_api_key
        if not key:
            return {"status": "degraded", "issues": ["ANTHROPIC_API_KEY not configured"]}

        try:
            import anthropic

            client = anthropic.Anthropic(api_key=key)
            resp = await asyncio.to_thread(
                lambda: client.messages.create(
                    model="claude-haiku-4-5-20251001",
                    max_tokens=5,
                    messages=[{"role": "user", "content": "ping"}],
                )
            )
            ok = bool(resp.content)
            return {"status": "ok" if ok else "degraded", "issues": []}
        except Exception as exc:
            self._logger.warning("HealthChecker: LLM check failed: %s", exc)
            return {"status": "error", "issues": [str(exc)]}

    async def check_all(self) -> dict[str, Any]:
        """Run all health checks in parallel and return a consolidated status.

        Returns:
            Dict with ``healthy`` bool, ``status`` string, ``checks`` dict,
            and ``timestamp`` ISO string.
        """
        from datetime import datetime, timezone

        _gathered = await asyncio.gather(
            self.check_api_connectivity(),
            self.check_database_health(),
            self.check_llm_availability(),
            return_exceptions=True,
        )
        api_check, db_check, llm_check = _gathered[0], _gathered[1], _gathered[2]

        all_checks: dict[str, Any] = {}

        def _safe(result: Any, name: str) -> dict[str, Any]:
            if isinstance(result, Exception):
                self._logger.error("HealthChecker: %s raised: %s", name, result)
                return {"status": "error", "issues": [str(result)]}
            return result  # type: ignore[return-value]

        all_checks["api"] = _safe(api_check, "api")
        all_checks["database"] = _safe(db_check, "database")
        all_checks["llm"] = _safe(llm_check, "llm")

        all_healthy = all(v.get("status") == "ok" for v in all_checks.values())
        overall = "healthy" if all_healthy else "degraded"

        if all_healthy:
            self._logger.info("HealthChecker: all systems healthy")
        else:
            degraded = [k for k, v in all_checks.items() if v.get("status") != "ok"]
            self._logger.warning("HealthChecker: degraded — %s", degraded)

        return {
            "healthy": all_healthy,
            "status": overall,
            "checks": all_checks,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
