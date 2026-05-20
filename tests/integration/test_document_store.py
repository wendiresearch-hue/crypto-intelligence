"""Integration tests for DocumentStore — edge cases not covered in test_storage.py.

Focuses on: date-range filters for alerts, coin uppercasing, ordering guarantees,
limit params, job error storage, combined multi-filter queries.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

import pytest

from core.types import Alert
from storage.document_store import DocumentStore

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store():
    """Fresh in-memory SQLite DocumentStore per test."""
    s = DocumentStore(db_url="sqlite:///:memory:")
    yield s
    s.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _alert(
    coin: str = "BTC",
    severity: str = "medium",
    alert_type: str = "rsi_overbought",
    ts: datetime | None = None,
) -> Alert:
    return Alert(
        id=str(uuid.uuid4()),
        coin=coin,
        alert_type=alert_type,
        severity=severity,
        trigger_value=75.0,
        threshold=70.0,
        message=f"{coin} triggered",
        ai_context="AI context text",
        timestamp=ts or datetime.now(timezone.utc),
    )


# ---------------------------------------------------------------------------
# Alerts — coin case normalization
# ---------------------------------------------------------------------------


class TestAlertCaseNormalization:
    def test_coin_stored_uppercase(self, store):
        a = _alert("btc")
        store.save_alert(a)
        row = store.get_alert(a.id)
        assert row["coin"] == "BTC"

    def test_list_alerts_coin_filter_lowercase_input(self, store):
        store.save_alert(_alert("ETH"))
        store.save_alert(_alert("BTC"))
        rows = store.list_alerts(coin="eth")
        assert len(rows) == 1
        assert rows[0]["coin"] == "ETH"


# ---------------------------------------------------------------------------
# Alerts — field integrity
# ---------------------------------------------------------------------------


class TestAlertFieldIntegrity:
    def test_trigger_value_stored_correctly(self, store):
        a = _alert()
        a = Alert(
            id=a.id,
            coin="BTC",
            alert_type="rsi",
            severity="high",
            trigger_value=99.999,
            threshold=95.0,
            message="msg",
            ai_context="ctx",
            timestamp=datetime.now(timezone.utc),
        )
        store.save_alert(a)
        row = store.get_alert(a.id)
        assert row["trigger_value"] == pytest.approx(99.999)
        assert row["threshold"] == pytest.approx(95.0)

    def test_ai_context_stored_and_retrieved(self, store):
        a = _alert()
        store.save_alert(a)
        row = store.get_alert(a.id)
        assert row["ai_context"] == "AI context text"

    def test_alert_type_stored_correctly(self, store):
        a = _alert(alert_type="whale_tx")
        store.save_alert(a)
        row = store.get_alert(a.id)
        assert row["alert_type"] == "whale_tx"

    def test_delivered_defaults_to_false(self, store):
        a = _alert()
        store.save_alert(a)
        row = store.get_alert(a.id)
        assert bool(row["delivered"]) is False


# ---------------------------------------------------------------------------
# Alerts — list with limit
# ---------------------------------------------------------------------------


class TestAlertListLimit:
    def test_limit_respected(self, store):
        for _ in range(10):
            store.save_alert(_alert())
        rows = store.list_alerts(limit=3)
        assert len(rows) == 3

    def test_default_limit_fifty(self, store):
        for _ in range(60):
            store.save_alert(_alert())
        rows = store.list_alerts()
        assert len(rows) == 50


# ---------------------------------------------------------------------------
# Alerts — multi-filter combination
# ---------------------------------------------------------------------------


class TestAlertCombinedFilters:
    def test_coin_and_severity_combined(self, store):
        store.save_alert(_alert("BTC", "high"))
        store.save_alert(_alert("BTC", "low"))
        store.save_alert(_alert("ETH", "high"))
        rows = store.list_alerts(coin="BTC", severity="high")
        assert len(rows) == 1
        assert rows[0]["coin"] == "BTC"
        assert rows[0]["severity"] == "high"

    def test_coin_and_delivered_combined(self, store):
        a1 = _alert("BTC")
        a2 = _alert("BTC")
        store.save_alert(a1)
        store.save_alert(a2)
        store.update_alert_delivered(a1.id)
        rows = store.list_alerts(coin="BTC", delivered=True)
        assert len(rows) == 1
        assert rows[0]["id"] == a1.id

    def test_all_filters_combined(self, store):
        a = _alert("ETH", "critical", "whale_tx")
        store.save_alert(a)
        store.save_alert(_alert("ETH", "low"))
        store.save_alert(_alert("BTC", "critical"))
        rows = store.list_alerts(coin="ETH", severity="critical", delivered=False)
        assert len(rows) == 1
        assert rows[0]["alert_type"] == "whale_tx"


# ---------------------------------------------------------------------------
# Alerts — date-range filtering (new feature)
# ---------------------------------------------------------------------------


class TestAlertDateRange:
    def _ts(self, delta_hours: int = 0) -> datetime:
        return datetime(2024, 1, 15, 12 + delta_hours, 0, 0, tzinfo=timezone.utc)

    def test_start_time_filters_older_alerts(self, store):
        a_old = _alert(ts=self._ts(-2))
        a_new = _alert(ts=self._ts(+1))
        store.save_alert(a_old)
        store.save_alert(a_new)
        cutoff = self._ts(0).isoformat()
        rows = store.list_alerts(start_time=cutoff)
        assert len(rows) == 1
        assert rows[0]["id"] == a_new.id

    def test_end_time_filters_newer_alerts(self, store):
        a_old = _alert(ts=self._ts(-2))
        a_new = _alert(ts=self._ts(+2))
        store.save_alert(a_old)
        store.save_alert(a_new)
        cutoff = self._ts(0).isoformat()
        rows = store.list_alerts(end_time=cutoff)
        assert len(rows) == 1
        assert rows[0]["id"] == a_old.id

    def test_combined_start_end_range(self, store):
        for h in [-3, -1, 0, 1, 3]:
            store.save_alert(_alert(ts=self._ts(h)))
        start = self._ts(-1).isoformat()
        end = self._ts(+1).isoformat()
        rows = store.list_alerts(start_time=start, end_time=end, limit=100)
        assert len(rows) == 3  # hours -1, 0, +1

    def test_no_match_range_returns_empty(self, store):
        store.save_alert(_alert(ts=self._ts(0)))
        rows = store.list_alerts(start_time=self._ts(5).isoformat())
        assert rows == []


# ---------------------------------------------------------------------------
# Reports — coin uppercase + field completeness
# ---------------------------------------------------------------------------


class TestReportFieldIntegrity:
    def test_coin_stored_uppercase(self, store):
        store.save_report("r1", "deep_dive", "content", coin="eth")
        rows = store.list_reports(coin="ETH")
        assert len(rows) == 1

    def test_get_report_returns_all_keys(self, store):
        store.save_report("r1", "daily_brief", "body", coin="BTC", confidence=0.85)
        row = store.get_report("r1")
        for key in ("id", "type", "coin", "content", "confidence", "created_at"):
            assert key in row

    def test_confidence_stored_precisely(self, store):
        store.save_report("r1", "deep_dive", "body", confidence=0.7654)
        row = store.get_report("r1")
        assert row["confidence"] == pytest.approx(0.7654, rel=1e-4)

    def test_list_reports_newest_first(self, store):
        for i in range(3):
            store.save_report(f"r{i}", "daily_brief", f"content {i}")
            time.sleep(0.01)  # ensure distinct timestamps
        rows = store.list_reports(limit=10)
        timestamps = [r["created_at"] for r in rows]
        assert timestamps == sorted(timestamps, reverse=True)

    def test_list_reports_limit(self, store):
        for i in range(8):
            store.save_report(f"r{i}", "daily_brief", "body")
        rows = store.list_reports(limit=5)
        assert len(rows) == 5

    def test_list_reports_filter_by_type_and_coin(self, store):
        store.save_report("a", "deep_dive", "body", coin="BTC")
        store.save_report("b", "deep_dive", "body", coin="ETH")
        store.save_report("c", "daily_brief", "body", coin="BTC")
        rows = store.list_reports(report_type="deep_dive", coin="BTC")
        assert len(rows) == 1
        assert rows[0]["id"] == "a"


# ---------------------------------------------------------------------------
# Jobs — error message and ordering
# ---------------------------------------------------------------------------


class TestJobEdgeCases:
    def test_error_message_preserved(self, store):
        store.save_job("j1", "pipeline")
        store.update_job("j1", "failed", error="Connection timeout after 30s")
        rows = store.get_failed_jobs(hours=24)
        assert any(r["error"] == "Connection timeout after 30s" for r in rows)

    def test_list_jobs_limit(self, store):
        for i in range(10):
            store.save_job(f"job-{i}", "pipeline")
        rows = store.list_jobs(limit=4)
        assert len(rows) == 4

    def test_list_jobs_newest_first(self, store):
        for i in range(3):
            store.save_job(f"job-{i}", "pipeline")
            time.sleep(0.01)
        rows = store.list_jobs(limit=10)
        timestamps = [r["started_at"] for r in rows]
        assert timestamps == sorted(timestamps, reverse=True)

    def test_job_status_running_by_default(self, store):
        store.save_job("j1", "daily_brief")
        rows = store.list_jobs(status="running")
        assert any(r["id"] == "j1" for r in rows)

    def test_completed_job_not_in_failed(self, store):
        store.save_job("j1", "pipeline")
        store.update_job("j1", "completed")
        assert store.get_failed_jobs() == []
