"""Alert management API routes.

Endpoints
---------
GET   /v1/alerts                  List alerts with optional filters
GET   /v1/alerts/failed-jobs      List failed background jobs
GET   /v1/alerts/{alert_id}       Fetch a single alert by ID
PATCH /v1/alerts/{alert_id}/delivered  Mark alert as delivered
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from core.logger import get_logger
from output.api.schemas import AlertResponse, JobResponse
from storage.document_store import DocumentStore

router = APIRouter()
logger = get_logger(__name__)


@router.get("", response_model=list[AlertResponse])
async def list_alerts(
    coin: Annotated[str | None, Query()] = None,
    severity: Annotated[str | None, Query()] = None,
    delivered: Annotated[bool | None, Query()] = None,
    start: Annotated[
        str | None, Query(description="ISO-8601 lower bound on alert timestamp")
    ] = None,
    end: Annotated[
        str | None, Query(description="ISO-8601 upper bound on alert timestamp")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[AlertResponse]:
    """List alerts with optional filters, newest first.

    Args:
        coin: Filter by ticker.
        severity: Filter by ``low|medium|high|critical``.
        delivered: Filter by delivery status.
        start: ISO-8601 lower bound on alert timestamp (inclusive).
        end: ISO-8601 upper bound on alert timestamp (inclusive).
        limit: Max records (default 50).

    Returns:
        List of :class:`~output.api.schemas.AlertResponse`.
    """
    try:
        store = DocumentStore()
        rows = store.list_alerts(
            coin=coin,
            severity=severity,
            delivered=delivered,
            start_time=start,
            end_time=end,
            limit=limit,
        )
        store.close()
        return [AlertResponse(**r) for r in rows]
    except Exception as exc:
        logger.error("GET /alerts failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/failed-jobs", response_model=list[JobResponse])
async def get_failed_jobs(
    hours: Annotated[int, Query(ge=1, le=168)] = 24,
) -> list[JobResponse]:
    """Return jobs that failed in the last N hours.

    Args:
        hours: Look-back window (default 24, max 168).

    Returns:
        List of :class:`~output.api.schemas.JobResponse`.
    """
    try:
        store = DocumentStore()
        rows = store.get_failed_jobs(hours=hours)
        store.close()
        return [JobResponse(**r) for r in rows]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/{alert_id}", response_model=AlertResponse)
async def get_alert(alert_id: str) -> AlertResponse:
    """Fetch a single alert by UUID.

    Args:
        alert_id: Alert UUID string.

    Returns:
        :class:`~output.api.schemas.AlertResponse`.

    Raises:
        404: Alert not found.
    """
    try:
        store = DocumentStore()
        row = store.get_alert(alert_id)
        store.close()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id!r} not found")
        return AlertResponse(**row)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.patch("/{alert_id}/delivered", response_model=dict)
async def mark_alert_delivered(alert_id: str) -> dict:
    """Mark an alert as delivered.

    Args:
        alert_id: Alert UUID string.

    Returns:
        ``{"updated": true, "alert_id": "..."}``

    Raises:
        404: Alert not found.
    """
    try:
        store = DocumentStore()
        updated = store.update_alert_delivered(alert_id)
        store.close()
        if not updated:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id!r} not found")
        return {"updated": True, "alert_id": alert_id}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
