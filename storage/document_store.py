"""SQLite document store for reports, alerts, and job tracking.

SQLite is stdlib — no extra installation required.  Pass
``db_url='sqlite:///:memory:'`` for in-process testing.
"""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.exceptions import StorageError
from core.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id          TEXT    PRIMARY KEY,
    type        TEXT    NOT NULL,
    coin        TEXT    DEFAULT '',
    content     TEXT    NOT NULL,
    confidence  REAL    DEFAULT 0,
    created_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id            TEXT    PRIMARY KEY,
    coin          TEXT    NOT NULL,
    alert_type    TEXT    NOT NULL,
    severity      TEXT    NOT NULL,
    trigger_value REAL    DEFAULT 0,
    threshold     REAL    DEFAULT 0,
    message       TEXT    NOT NULL,
    ai_context    TEXT    DEFAULT '',
    timestamp     TEXT    NOT NULL,
    delivered     INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT    PRIMARY KEY,
    job_type    TEXT    NOT NULL,
    status      TEXT    NOT NULL DEFAULT 'running',
    started_at  TEXT    NOT NULL,
    finished_at TEXT,
    error       TEXT
);

CREATE INDEX IF NOT EXISTS idx_reports_type   ON reports (type);
CREATE INDEX IF NOT EXISTS idx_reports_coin   ON reports (coin);
CREATE INDEX IF NOT EXISTS idx_alerts_coin    ON alerts  (coin);
CREATE INDEX IF NOT EXISTS idx_alerts_deliv   ON alerts  (delivered);
CREATE INDEX IF NOT EXISTS idx_jobs_status    ON jobs    (status);
"""


class DocumentStore:
    """SQLite-backed store for reports, alerts, and background jobs."""

    def __init__(self, db_url: str | None = None) -> None:
        from core.config import get_config

        cfg = get_config()
        raw = db_url or cfg.storage.database_url
        self.db_path = raw.replace("sqlite:///", "").replace("sqlite://", "")
        if self.db_path not in (":memory:", ""):
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
            logger.info("SQLite connected: %s", self.db_path)
        return self._conn

    def close(self) -> None:
        """Close the SQLite connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------
    # Reports — write
    # ------------------------------------------------------------------

    def save_report(
        self,
        report_id: str,
        report_type: str,
        content: str,
        coin: str = "",
        confidence: float = 0.0,
    ) -> None:
        """Upsert a report record.

        Args:
            report_id: Unique identifier (e.g. ``"daily_brief_20240101"``).
            report_type: Category (``"daily_brief"``, ``"deep_dive"``, …).
            content: Report body (Markdown or plain text).
            coin: Coin the report covers, empty for market-wide reports.
            confidence: AI confidence score [0, 1].

        Raises:
            StorageError: On database error.
        """
        conn = self._get_conn()
        try:
            conn.execute(
                """INSERT OR REPLACE INTO reports
                   (id, type, coin, content, confidence, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    report_id,
                    report_type,
                    coin.upper(),
                    content,
                    float(confidence),
                    _now(),
                ),
            )
            conn.commit()
        except Exception as exc:
            raise StorageError(f"save_report failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Reports — read
    # ------------------------------------------------------------------

    def get_report(self, report_id: str) -> dict[str, Any] | None:
        """Fetch a single report by ID.

        Args:
            report_id: Report identifier.

        Returns:
            Report dict, or ``None`` if not found.
        """
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM reports WHERE id = ?", [report_id]).fetchone()
        return dict(row) if row else None

    def list_reports(
        self,
        report_type: str | None = None,
        coin: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List reports ordered by creation time (newest first).

        Args:
            report_type: Filter by type (``"daily_brief"``, …).
            coin: Filter by coin ticker.
            limit: Maximum rows to return.

        Returns:
            List of report dicts (content excluded for brevity).
        """
        conn = self._get_conn()
        sql = "SELECT id, type, coin, confidence, created_at FROM reports WHERE 1=1"
        params: list[Any] = []
        if report_type:
            sql += " AND type = ?"
            params.append(report_type)
        if coin:
            sql += " AND coin = ?"
            params.append(coin.upper())
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Alerts — write
    # ------------------------------------------------------------------

    def save_alert(self, alert: Any) -> None:
        """Persist an :class:`~core.types.Alert` dataclass instance.

        Args:
            alert: Alert dataclass with standard fields.

        Raises:
            StorageError: On database error.
        """
        conn = self._get_conn()
        try:
            conn.execute(
                """INSERT OR REPLACE INTO alerts
                   (id, coin, alert_type, severity, trigger_value, threshold,
                    message, ai_context, timestamp, delivered)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    alert.id,
                    alert.coin.upper(),
                    alert.alert_type,
                    alert.severity,
                    float(alert.trigger_value),
                    float(alert.threshold),
                    alert.message,
                    alert.ai_context or "",
                    alert.timestamp.isoformat(),
                    int(alert.delivered),
                ),
            )
            conn.commit()
        except Exception as exc:
            raise StorageError(f"save_alert failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Alerts — read
    # ------------------------------------------------------------------

    def get_alert(self, alert_id: str) -> dict[str, Any] | None:
        """Fetch a single alert by ID.

        Args:
            alert_id: Alert UUID string.

        Returns:
            Alert dict, or ``None`` if not found.
        """
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM alerts WHERE id = ?", [alert_id]).fetchone()
        return dict(row) if row else None

    def list_alerts(
        self,
        coin: str | None = None,
        severity: str | None = None,
        delivered: bool | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List alerts with optional filters.

        Args:
            coin: Filter by ticker.
            severity: Filter by severity (``"low"``, ``"medium"``, ``"high"``, ``"critical"``).
            delivered: If True/False, filter by delivery status.
            start_time: ISO-8601 lower bound on alert timestamp (inclusive).
            end_time: ISO-8601 upper bound on alert timestamp (inclusive).
            limit: Maximum rows to return.

        Returns:
            List of alert dicts, newest first.
        """
        conn = self._get_conn()
        sql = "SELECT * FROM alerts WHERE 1=1"
        params: list[Any] = []
        if coin:
            sql += " AND coin = ?"
            params.append(coin.upper())
        if severity:
            sql += " AND severity = ?"
            params.append(severity)
        if delivered is not None:
            sql += " AND delivered = ?"
            params.append(int(delivered))
        if start_time is not None:
            sql += " AND timestamp >= ?"
            params.append(start_time)
        if end_time is not None:
            sql += " AND timestamp <= ?"
            params.append(end_time)
        sql += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def update_alert_delivered(self, alert_id: str) -> bool:
        """Mark an alert as delivered.

        Args:
            alert_id: Alert UUID string.

        Returns:
            True if the row was updated, False if the alert was not found.
        """
        conn = self._get_conn()
        cur = conn.execute("UPDATE alerts SET delivered = 1 WHERE id = ?", [alert_id])
        conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Jobs — write
    # ------------------------------------------------------------------

    def save_job(self, job_id: str, job_type: str) -> None:
        """Record the start of a background job.

        Args:
            job_id: Unique job identifier.
            job_type: E.g. ``"pipeline"``, ``"daily_brief"``.
        """
        conn = self._get_conn()
        try:
            conn.execute(
                """INSERT OR REPLACE INTO jobs (id, job_type, status, started_at)
                   VALUES (?, ?, 'running', ?)""",
                (job_id, job_type, _now()),
            )
            conn.commit()
        except Exception as exc:
            raise StorageError(f"save_job failed: {exc}") from exc

    def update_job(
        self,
        job_id: str,
        status: str,
        error: str | None = None,
    ) -> None:
        """Update a job's terminal status.

        Args:
            job_id: Job identifier.
            status: Terminal state — ``"completed"`` or ``"failed"``.
            error: Error message if the job failed.
        """
        conn = self._get_conn()
        try:
            conn.execute(
                """UPDATE jobs SET status = ?, finished_at = ?, error = ?
                   WHERE id = ?""",
                (status, _now(), error, job_id),
            )
            conn.commit()
        except Exception as exc:
            raise StorageError(f"update_job failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Jobs — read
    # ------------------------------------------------------------------

    def get_failed_jobs(self, hours: int = 24) -> list[dict[str, Any]]:
        """Return jobs that failed within the last *hours* hours.

        Args:
            hours: Look-back window.

        Returns:
            List of failed job dicts.
        """
        conn = self._get_conn()
        rows = conn.execute(
            """SELECT * FROM jobs
               WHERE status = 'failed'
               AND started_at > datetime('now', ?)
               ORDER BY started_at DESC""",
            (f"-{hours} hours",),
        ).fetchall()
        return [dict(row) for row in rows]

    def list_jobs(
        self,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List jobs with optional status filter.

        Args:
            status: ``"running"``, ``"completed"``, or ``"failed"``.
            limit: Maximum rows.

        Returns:
            List of job dicts, newest first.
        """
        conn = self._get_conn()
        sql = "SELECT * FROM jobs WHERE 1=1"
        params: list[Any] = []
        if status:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY started_at DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Async interface — thin wrappers using asyncio.to_thread
    # ------------------------------------------------------------------

    async def save_report_async(
        self,
        report_id: str,
        report_type: str,
        content: str,
        coin: str = "",
        confidence: float = 0.0,
    ) -> None:
        """Async variant of :meth:`save_report`.

        Args:
            report_id: Unique report identifier.
            report_type: Category (e.g. ``"daily_brief"``).
            content: Report body text.
            coin: Coin ticker, empty for market-wide reports.
            confidence: AI confidence score [0, 1].
        """
        await asyncio.to_thread(
            self.save_report, report_id, report_type, content, coin, confidence
        )

    async def get_report_async(self, report_id: str) -> dict[str, Any] | None:
        """Async variant of :meth:`get_report`.

        Args:
            report_id: Report identifier.

        Returns:
            Report dict, or ``None`` if not found.
        """
        return await asyncio.to_thread(self.get_report, report_id)

    async def list_reports_async(
        self,
        report_type: str | None = None,
        coin: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Async variant of :meth:`list_reports`.

        Args:
            report_type: Filter by type.
            coin: Filter by coin ticker.
            limit: Maximum rows to return.

        Returns:
            List of report summary dicts.
        """
        return await asyncio.to_thread(self.list_reports, report_type, coin, limit)

    async def save_alert_async(self, alert: Any) -> None:
        """Async variant of :meth:`save_alert`.

        Args:
            alert: Alert dataclass with standard fields.
        """
        await asyncio.to_thread(self.save_alert, alert)

    async def get_alert_async(self, alert_id: str) -> dict[str, Any] | None:
        """Async variant of :meth:`get_alert`.

        Args:
            alert_id: Alert UUID string.

        Returns:
            Alert dict, or ``None`` if not found.
        """
        return await asyncio.to_thread(self.get_alert, alert_id)

    async def list_alerts_async(
        self,
        coin: str | None = None,
        severity: str | None = None,
        delivered: bool | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Async variant of :meth:`list_alerts`.

        Args:
            coin: Filter by ticker.
            severity: Filter by severity.
            delivered: Filter by delivery status.
            start_time: ISO-8601 lower bound.
            end_time: ISO-8601 upper bound.
            limit: Maximum rows to return.

        Returns:
            List of alert dicts.
        """
        return await asyncio.to_thread(
            self.list_alerts, coin, severity, delivered, start_time, end_time, limit
        )

    async def update_alert_delivered_async(self, alert_id: str) -> bool:
        """Async variant of :meth:`update_alert_delivered`.

        Args:
            alert_id: Alert UUID string.

        Returns:
            True if the row was updated, False if not found.
        """
        return await asyncio.to_thread(self.update_alert_delivered, alert_id)

    async def get_alerts_range(
        self,
        coin: str,
        start_time: str,
        end_time: str,
    ) -> list[dict[str, Any]]:
        """Return alerts for a coin within a time window (async).

        Convenience alias over :meth:`list_alerts_async` with explicit start/end.

        Args:
            coin: Coin ticker.
            start_time: ISO-8601 lower bound (inclusive).
            end_time: ISO-8601 upper bound (inclusive).

        Returns:
            List of alert dicts.
        """
        return await asyncio.to_thread(
            self.list_alerts, coin, None, None, start_time, end_time
        )

    async def mark_alert_delivered(self, alert_id: str) -> bool:
        """Mark an alert as delivered (async).

        Convenience alias for :meth:`update_alert_delivered_async`.

        Args:
            alert_id: Alert UUID string.

        Returns:
            True if the row was updated.
        """
        return await asyncio.to_thread(self.update_alert_delivered, alert_id)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
