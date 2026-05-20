"""End-to-end integration tests: storage layer → REST API.

Each test populates an in-memory store (DocumentStore or TimeSeriesDB),
then patches the store constructor in the API router so the same data
is visible to the API client.  This validates the full data path from
persistence to serialised HTTP response without network dependencies.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from core.types import Alert
from storage.document_store import DocumentStore
from storage.timeseries_db import TimeSeriesDB

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def app_client():
    from output.api.app import create_app

    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _fresh_docstore() -> DocumentStore:
    return DocumentStore(db_url="sqlite:///:memory:")


def _fresh_tsdb() -> TimeSeriesDB:
    return TimeSeriesDB(db_path=":memory:")


def _make_alert(coin: str = "BTC", severity: str = "high") -> Alert:
    return Alert(
        id=str(uuid.uuid4()),
        coin=coin,
        alert_type="rsi_overbought",
        severity=severity,
        trigger_value=80.0,
        threshold=70.0,
        message=f"{coin} alert triggered",
        ai_context="Test context",
        timestamp=datetime.now(timezone.utc),
    )


def _make_ohlcv_row(symbol: str = "BTC", offset_hours: int = 0) -> dict:
    base = 1_700_000_000
    return {
        "symbol": symbol,
        "open_time": datetime.fromtimestamp(
            base + offset_hours * 3600, tz=timezone.utc
        ),
        "open": 40000.0,
        "high": 41000.0,
        "low": 39000.0,
        "close": 40500.0 + offset_hours * 10,
        "volume": 1000.0,
        "quote_volume": 40e6,
        "trades": 500,
    }


# ---------------------------------------------------------------------------
# Scenario 1: Alert created in store → visible via GET /v1/alerts
# ---------------------------------------------------------------------------


class TestAlertStorageToApi:
    def test_saved_alert_appears_in_list(self, app_client):
        store = _fresh_docstore()
        alert = _make_alert("ETH", "critical")
        store.save_alert(alert)

        with patch("output.api.routes.alerts.DocumentStore", return_value=store):
            resp = app_client.get("/v1/alerts")
        assert resp.status_code == 200
        ids = [r["id"] for r in resp.json()]
        assert alert.id in ids

    def test_saved_alert_coin_matches(self, app_client):
        store = _fresh_docstore()
        alert = _make_alert("SOL", "medium")
        store.save_alert(alert)

        with patch("output.api.routes.alerts.DocumentStore", return_value=store):
            resp = app_client.get("/v1/alerts?coin=SOL")
        assert len(resp.json()) == 1
        assert resp.json()[0]["coin"] == "SOL"

    def test_get_single_alert_by_id(self, app_client):
        store = _fresh_docstore()
        alert = _make_alert("BTC", "high")
        store.save_alert(alert)

        with patch("output.api.routes.alerts.DocumentStore", return_value=store):
            resp = app_client.get(f"/v1/alerts/{alert.id}")
        assert resp.status_code == 200
        body = resp.json()
        assert body["id"] == alert.id
        assert body["severity"] == "high"


# ---------------------------------------------------------------------------
# Scenario 2: Mark delivered in store → delivered filter shows it
# ---------------------------------------------------------------------------


class TestAlertDeliveredFlow:
    def test_mark_delivered_then_filter(self, app_client):
        store = _fresh_docstore()
        alert = _make_alert("BTC")
        store.save_alert(alert)
        # Stub close() so the in-memory SQLite connection survives between requests.
        store.close = MagicMock()

        with patch("output.api.routes.alerts.DocumentStore", return_value=store):
            patch_resp = app_client.patch(f"/v1/alerts/{alert.id}/delivered")
        assert patch_resp.status_code == 200
        assert patch_resp.json()["updated"] is True

        with patch("output.api.routes.alerts.DocumentStore", return_value=store):
            list_resp = app_client.get("/v1/alerts?delivered=true")
        assert any(r["id"] == alert.id for r in list_resp.json())

    def test_undelivered_absent_after_mark(self, app_client):
        store = _fresh_docstore()
        alert = _make_alert("ETH")
        store.save_alert(alert)
        store.update_alert_delivered(alert.id)
        store.close = MagicMock()

        with patch("output.api.routes.alerts.DocumentStore", return_value=store):
            resp = app_client.get("/v1/alerts?delivered=false")
        assert not any(r["id"] == alert.id for r in resp.json())


# ---------------------------------------------------------------------------
# Scenario 3: Report saved → retrievable via GET /v1/reports/{id}
# ---------------------------------------------------------------------------


class TestReportStorageToApi:
    def test_saved_report_returned_by_get(self, app_client):
        store = _fresh_docstore()
        store.save_report(
            "deep_BTC_001",
            "deep_dive",
            "Full analysis body...",
            coin="BTC",
            confidence=0.82,
        )

        with patch("output.api.routes.reports.DocumentStore", return_value=store):
            resp = app_client.get("/v1/reports/deep_BTC_001")
        assert resp.status_code == 200
        body = resp.json()
        assert body["content"] == "Full analysis body..."
        assert body["coin"] == "BTC"

    def test_saved_report_appears_in_list(self, app_client):
        store = _fresh_docstore()
        store.save_report("brief_001", "daily_brief", "Market brief content")

        with patch("output.api.routes.reports.DocumentStore", return_value=store):
            resp = app_client.get("/v1/reports")
        assert resp.status_code == 200
        ids = [r["id"] for r in resp.json()]
        assert "brief_001" in ids

    def test_report_not_found_returns_404(self, app_client):
        store = _fresh_docstore()

        with patch("output.api.routes.reports.DocumentStore", return_value=store):
            resp = app_client.get("/v1/reports/nonexistent_id")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Scenario 4: OHLCV stored in TimeSeriesDB → accessible via /history
# ---------------------------------------------------------------------------


class TestOhlcvStorageToApi:
    def test_stored_ohlcv_returned_by_history(self, app_client):
        tsdb = _fresh_tsdb()
        rows = [_make_ohlcv_row("BTC", i) for i in range(5)]
        tsdb.insert_ohlcv(rows)

        with patch("output.api.routes.coins.TimeSeriesDB", return_value=tsdb):
            resp = app_client.get("/v1/coins/BTC/history")
        assert resp.status_code == 200
        assert len(resp.json()) == 5

    def test_price_values_survive_storage_roundtrip(self, app_client):
        tsdb = _fresh_tsdb()
        row = _make_ohlcv_row("ETH")
        row["close"] = 3141.59
        tsdb.insert_ohlcv([row])

        with patch("output.api.routes.coins.TimeSeriesDB", return_value=tsdb):
            resp = app_client.get("/v1/coins/ETH/history")
        body = resp.json()
        assert len(body) == 1
        assert abs(body[0]["close"] - 3141.59) < 0.01

    def test_empty_db_returns_404(self, app_client):
        tsdb = _fresh_tsdb()

        with patch("output.api.routes.coins.TimeSeriesDB", return_value=tsdb):
            resp = app_client.get("/v1/coins/GHOST/history")
        assert resp.status_code == 404
