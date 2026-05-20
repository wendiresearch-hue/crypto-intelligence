"""CryptoMind Intelligence API — FastAPI application.

Startup/shutdown lifecycle is managed via the ``lifespan`` context manager
(the recommended approach in FastAPI 0.93+).

Error handlers return JSON bodies consistent with :class:`~output.api.schemas.ErrorResponse`.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from core.logger import get_logger
from output.api.routes import (
    alerts,
    analysis,
    coins,
    health,
    macro,
    narratives,
    portfolio,
    reports,
    risk,
    valuation,
)
from output.api.schemas import ErrorResponse, HealthResponse, HealthStorageDetail

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application startup / shutdown lifecycle."""
    logger.info("CryptoMind API starting up")
    yield
    logger.info("CryptoMind API shutting down")


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Build and configure the FastAPI application.

    Separated from the module-level ``app`` instance so tests can call
    ``create_app()`` with different settings without side-effects.

    Returns:
        Configured FastAPI instance.
    """
    application = FastAPI(
        title="CryptoMind Intelligence API",
        description=(
            "Institutional-grade cryptocurrency research and intelligence system. "
            "Provides live analysis, historical data, alerts, and AI-generated reports."
        ),
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS — restrict in production
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routers — original v1 paths
    application.include_router(coins.router, prefix="/v1/coins", tags=["coins"])
    application.include_router(alerts.router, prefix="/v1/alerts", tags=["alerts"])
    application.include_router(reports.router, prefix="/v1/reports", tags=["reports"])
    # Routers — new /api paths (Phase 5A spec)
    application.include_router(health.router, prefix="/api/health", tags=["health"])
    application.include_router(analysis.router, prefix="/api/v1", tags=["analysis"])
    application.include_router(valuation.router, prefix="/api/v1", tags=["valuation"])
    application.include_router(risk.router, prefix="/api/v1", tags=["risk"])
    application.include_router(narratives.router, prefix="/api/v1", tags=["narratives"])
    application.include_router(macro.router, prefix="/api/v1", tags=["macro"])
    application.include_router(portfolio.router, prefix="/api/v1", tags=["portfolio"])

    # Error handlers
    @application.exception_handler(404)
    async def not_found(_req: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content=ErrorResponse(detail="Not found", code=404).model_dump(),
        )

    @application.exception_handler(500)
    async def server_error(_req: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled server error: %s", exc)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                detail="Internal server error", code=500
            ).model_dump(),
        )

    # Health endpoints
    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health_check() -> HealthResponse:
        """Liveness probe — always returns 200 if the process is up."""
        return HealthResponse(status="ok")

    @application.get("/health/storage", response_model=HealthResponse, tags=["system"])
    async def storage_health() -> HealthResponse:
        """Readiness probe — checks DuckDB and SQLite connectivity."""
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

    return application


app = create_app()
