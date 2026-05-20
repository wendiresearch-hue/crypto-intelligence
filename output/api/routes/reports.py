"""Report retrieval and generation API routes.

Endpoints
---------
GET  /v1/reports                  List report summaries
GET  /v1/reports/{report_id}      Fetch a full report by ID
POST /v1/reports/deep-dive/{coin} Trigger and return a deep-dive analysis
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from core.logger import get_logger
from output.api.schemas import ReportResponse, ReportSummary
from storage.document_store import DocumentStore

router = APIRouter()
logger = get_logger(__name__)


@router.get("", response_model=list[ReportSummary])
async def list_reports(
    report_type: Annotated[str | None, Query()] = None,
    coin: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> list[ReportSummary]:
    """List report summaries (no content body), newest first.

    Args:
        report_type: Filter by ``daily_brief|deep_dive|alert_report``.
        coin: Filter by coin ticker.
        limit: Max records (default 20).

    Returns:
        List of :class:`~output.api.schemas.ReportSummary`.
    """
    try:
        store = DocumentStore()
        rows = store.list_reports(report_type=report_type, coin=coin, limit=limit)
        store.close()
        return [ReportSummary(**r) for r in rows]
    except Exception as exc:
        logger.error("GET /reports failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/{report_id}", response_model=ReportResponse)
async def get_report(report_id: str) -> ReportResponse:
    """Fetch a full report including content body.

    Args:
        report_id: Report ID (e.g. ``"daily_brief_20240101"``).

    Returns:
        :class:`~output.api.schemas.ReportResponse`.

    Raises:
        404: Report not found.
    """
    try:
        store = DocumentStore()
        row = store.get_report(report_id)
        store.close()
        if row is None:
            raise HTTPException(
                status_code=404, detail=f"Report {report_id!r} not found"
            )
        return ReportResponse(**row)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("GET /reports/%s failed: %s", report_id, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/deep-dive/{coin}", response_model=ReportResponse)
async def trigger_deep_dive(coin: str) -> ReportResponse:
    """Trigger a full multi-agent deep-dive analysis for a coin.

    Args:
        coin: Ticker symbol (e.g. ``SOL``).

    Returns:
        :class:`~output.api.schemas.ReportResponse`.

    Raises:
        500: Pipeline or agent errors.
    """
    try:
        from output.reporters.deep_dive import DeepDiveReporter

        reporter = DeepDiveReporter()
        report_text = await reporter.analyze(coin=coin.upper())
        return ReportResponse(
            id=f"deep_dive_{coin.upper()}_api",
            type="deep_dive",
            coin=coin.upper(),
            content=report_text,
            confidence=0.0,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
    except Exception as exc:
        logger.error("POST /reports/deep-dive/%s failed: %s", coin, exc)
        raise HTTPException(status_code=500, detail=str(exc))
