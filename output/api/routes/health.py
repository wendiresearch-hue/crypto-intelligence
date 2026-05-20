"""Dedicated health-check router for the CryptoMind API.

Mounted at ``/api/health`` in :func:`~output.api.app.create_app`.

Endpoints
---------
GET /              Liveness probe — always 200 if the process is alive.
GET /storage       Readiness probe — DuckDB + SQLite connectivity.
GET /config        Configuration probe — required API keys present.
"""

from __future__ import annotations

import os

from fastapi import APIRouter

from output.api.schemas import HealthResponse, HealthStorageDetail

router = APIRouter()


@router.get("", response_model=HealthResponse, tags=["health"])
async def liveness() -> HealthResponse:
    """Liveness probe — returns 200 as long as the process is running."""
    return HealthResponse(status="ok")


@router.get("/storage", response_model=HealthResponse, tags=["health"])
async def storage_health() -> HealthResponse:
    """Readiness probe — verifies DuckDB and SQLite can be opened."""
    checks: list[HealthStorageDetail] = []
    all_ok = True

    # DuckDB
    try:
        from storage.timeseries_db import TimeSeriesDB

        db = TimeSeriesDB()
        db._get_conn()
        db.close()
        checks.append(
            HealthStorageDetail(service="duckdb", healthy=True, detail="connected")
        )
    except Exception as exc:
        all_ok = False
        checks.append(
            HealthStorageDetail(service="duckdb", healthy=False, detail=str(exc))
        )

    # SQLite
    try:
        from storage.document_store import DocumentStore

        store = DocumentStore()
        store._get_conn()
        store.close()
        checks.append(
            HealthStorageDetail(service="sqlite", healthy=True, detail="connected")
        )
    except Exception as exc:
        all_ok = False
        checks.append(
            HealthStorageDetail(service="sqlite", healthy=False, detail=str(exc))
        )

    return HealthResponse(status="ok" if all_ok else "degraded", checks=checks)


@router.get("/config", response_model=HealthResponse, tags=["health"])
async def config_health() -> HealthResponse:
    """Configuration probe — checks that required API keys are set."""
    checks: list[HealthStorageDetail] = []
    all_ok = True

    _keys = [
        ("ANTHROPIC_API_KEY", "anthropic"),
        ("COINGECKO_API_KEY", "coingecko"),
        ("BINANCE_API_KEY", "binance"),
    ]
    for env_var, service in _keys:
        val = os.environ.get(env_var, "")
        if val:
            checks.append(
                HealthStorageDetail(service=service, healthy=True, detail="configured")
            )
        else:
            all_ok = False
            checks.append(
                HealthStorageDetail(
                    service=service, healthy=False, detail="not configured"
                )
            )

    return HealthResponse(status="ok" if all_ok else "degraded", checks=checks)
