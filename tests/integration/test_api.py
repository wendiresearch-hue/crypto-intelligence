"""Integration tests for the FastAPI REST API.

Uses FastAPI's ``TestClient`` (synchronous, no server needed) with
``unittest.mock`` to patch pipeline, storage, and agent calls so tests
run without API keys or real network calls.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from core.types import CoinAnalysis

# ---------------------------------------------------------------------------
# Fixture — one client per test class, app created fresh each time
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client():
    from output.api.app import create_app

    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _make_coin_analysis(symbol: str = "BTC", price: float = 40500.0) -> CoinAnalysis:
    return CoinAnalysis(
        symbol=symbol,
        timestamp=datetime.now(timezone.utc),
        price_usd=price,
        market_cap=800e9,
        rsi_14=62.0,
        macd_signal="bullish_cross",
        bb_position=0.7,
        volume_zscore=1.5,
        sentiment_composite=0.4,
        recommendation="buy",
        confidence=0.72,
    )


def _make_alert_row(coin: str = "BTC", severity: str = "medium") -> dict:
    return {
        "id": str(uuid.uuid4()),
        "coin": coin,
        "alert_type": "rsi_overbought",
        "severity": severity,
        "trigger_value": 75.0,
        "threshold": 70.0,
        "message": f"{coin} RSI triggered",
        "ai_context": "Context text",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "delivered": 0,
    }


def _make_report_row(report_id: str = "r1", report_type: str = "daily_brief") -> dict:
    return {
        "id": report_id,
        "type": report_type,
        "coin": "BTC",
        "confidence": 0.8,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "content": "Report body text",
    }


# ---------------------------------------------------------------------------
# System endpoints
# ---------------------------------------------------------------------------


class TestSystemEndpoints:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_health_has_version(self, client):
        assert "version" in client.get("/health").json()

    def test_storage_health_returns_200_or_degraded(self, client):
        resp = client.get("/health/storage")
        assert resp.status_code == 200
        assert resp.json()["status"] in ("ok", "degraded")

    def test_docs_endpoint_reachable(self, client):
        assert client.get("/docs").status_code == 200

    def test_openapi_json_reachable(self, client):
        assert client.get("/openapi.json").status_code == 200


# ---------------------------------------------------------------------------
# Coins — GET /{symbol}
# ---------------------------------------------------------------------------


class TestGetCoinAnalysis:
    def test_returns_200_with_valid_symbol(self, client):
        ca = _make_coin_analysis("BTC")
        with patch("output.api.routes.coins.Pipeline", autospec=True) as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[ca])
            resp = client.get("/v1/coins/BTC")
        assert resp.status_code == 200

    def test_response_contains_symbol(self, client):
        ca = _make_coin_analysis("ETH", price=2500.0)
        with patch("output.api.routes.coins.Pipeline", autospec=True) as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[ca])
            resp = client.get("/v1/coins/ETH")
        body = resp.json()
        assert body["symbol"] == "ETH"

    def test_response_contains_price(self, client):
        ca = _make_coin_analysis("SOL", price=120.0)
        with patch("output.api.routes.coins.Pipeline", autospec=True) as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[ca])
            resp = client.get("/v1/coins/SOL")
        assert resp.json()["price_usd"] == pytest.approx(120.0)

    def test_returns_404_when_pipeline_empty(self, client):
        with patch("output.api.routes.coins.Pipeline", autospec=True) as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[])
            resp = client.get("/v1/coins/UNKNOWN")
        assert resp.status_code == 404

    def test_returns_500_on_pipeline_error(self, client):
        with patch("output.api.routes.coins.Pipeline", autospec=True) as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(
                side_effect=RuntimeError("network")
            )
            resp = client.get("/v1/coins/BTC")
        assert resp.status_code == 500

    def test_symbol_uppercased_in_pipeline_call(self, client):
        ca = _make_coin_analysis("BTC")
        with patch("output.api.routes.coins.Pipeline", autospec=True) as MockPipeline:
            mock_run = AsyncMock(return_value=[ca])
            MockPipeline.return_value.run = mock_run
            client.get("/v1/coins/btc")
        # Pipeline called with uppercased symbol
        args = mock_run.call_args[0][0]
        assert args[0] == "BTC"


# ---------------------------------------------------------------------------
# Coins — GET /{symbol}/history
# ---------------------------------------------------------------------------


class TestGetOhlcvHistory:
    def _ohlcv_row(self, i: int = 0) -> dict:
        return {
            "symbol": "BTC",
            "open_time": f"2024-01-0{i+1}T00:00:00+00:00",
            "open": 40000.0,
            "high": 41000.0,
            "low": 39000.0,
            "close": 40500.0,
            "volume": 1000.0,
            "quote_volume": 40e6,
            "trades": 500,
        }

    def test_returns_200_with_data(self, client):
        rows = [self._ohlcv_row(i) for i in range(3)]
        with patch("output.api.routes.coins.TimeSeriesDB", autospec=True) as MockDB:
            MockDB.return_value.query_ohlcv = MagicMock(return_value=rows)
            MockDB.return_value.close = MagicMock()
            resp = client.get("/v1/coins/BTC/history")
        assert resp.status_code == 200
        assert len(resp.json()) == 3

    def test_returns_404_when_no_data(self, client):
        with patch("output.api.routes.coins.TimeSeriesDB", autospec=True) as MockDB:
            MockDB.return_value.query_ohlcv = MagicMock(return_value=[])
            MockDB.return_value.close = MagicMock()
            resp = client.get("/v1/coins/XRP/history")
        assert resp.status_code == 404

    def test_limit_query_param_passed(self, client):
        rows = [self._ohlcv_row(i) for i in range(5)]
        with patch("output.api.routes.coins.TimeSeriesDB", autospec=True) as MockDB:
            mock_query = MagicMock(return_value=rows)
            MockDB.return_value.query_ohlcv = mock_query
            MockDB.return_value.close = MagicMock()
            client.get("/v1/coins/BTC/history?limit=5")
        assert mock_query.call_args[1]["limit"] == 5

    def test_limit_defaults_to_200(self, client):
        with patch("output.api.routes.coins.TimeSeriesDB", autospec=True) as MockDB:
            mock_query = MagicMock(return_value=[self._ohlcv_row()])
            MockDB.return_value.query_ohlcv = mock_query
            MockDB.return_value.close = MagicMock()
            client.get("/v1/coins/BTC/history")
        assert mock_query.call_args[1]["limit"] == 200


# ---------------------------------------------------------------------------
# Coins — POST /analyze
# ---------------------------------------------------------------------------


class TestAnalyzeCoins:
    def test_returns_200(self, client):
        analyses = [_make_coin_analysis("BTC"), _make_coin_analysis("ETH")]
        with patch("output.api.routes.coins.Pipeline", autospec=True) as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=analyses)
            resp = client.post("/v1/coins/analyze", json={"symbols": ["BTC", "ETH"]})
        assert resp.status_code == 200

    def test_returns_list_of_summaries(self, client):
        analyses = [_make_coin_analysis("BTC"), _make_coin_analysis("SOL")]
        with patch("output.api.routes.coins.Pipeline", autospec=True) as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=analyses)
            resp = client.post("/v1/coins/analyze", json={"symbols": ["BTC", "SOL"]})
        body = resp.json()
        assert len(body) == 2
        symbols = {r["symbol"] for r in body}
        assert symbols == {"BTC", "SOL"}

    def test_rejects_empty_symbols(self, client):
        resp = client.post("/v1/coins/analyze", json={"symbols": []})
        assert resp.status_code == 422

    def test_rejects_too_many_symbols(self, client):
        resp = client.post(
            "/v1/coins/analyze", json={"symbols": [f"SYM{i}" for i in range(25)]}
        )
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Alerts — GET /v1/alerts
# ---------------------------------------------------------------------------


class TestListAlerts:
    def test_returns_200_empty(self, client):
        with patch(
            "output.api.routes.alerts.DocumentStore", autospec=True
        ) as MockStore:
            MockStore.return_value.list_alerts = MagicMock(return_value=[])
            MockStore.return_value.close = MagicMock()
            resp = client.get("/v1/alerts")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_returns_alert_list(self, client):
        rows = [_make_alert_row("BTC"), _make_alert_row("ETH")]
        with patch(
            "output.api.routes.alerts.DocumentStore", autospec=True
        ) as MockStore:
            MockStore.return_value.list_alerts = MagicMock(return_value=rows)
            MockStore.return_value.close = MagicMock()
            resp = client.get("/v1/alerts")
        assert len(resp.json()) == 2

    def test_coin_filter_passed_to_store(self, client):
        with patch(
            "output.api.routes.alerts.DocumentStore", autospec=True
        ) as MockStore:
            mock_list = MagicMock(return_value=[])
            MockStore.return_value.list_alerts = mock_list
            MockStore.return_value.close = MagicMock()
            client.get("/v1/alerts?coin=BTC")
        assert mock_list.call_args[1]["coin"] == "BTC"

    def test_severity_filter_passed(self, client):
        with patch(
            "output.api.routes.alerts.DocumentStore", autospec=True
        ) as MockStore:
            mock_list = MagicMock(return_value=[])
            MockStore.return_value.list_alerts = mock_list
            MockStore.return_value.close = MagicMock()
            client.get("/v1/alerts?severity=critical")
        assert mock_list.call_args[1]["severity"] == "critical"


# ---------------------------------------------------------------------------
# Alerts — GET /{alert_id}
# ---------------------------------------------------------------------------


class TestGetAlert:
    def test_returns_alert(self, client):
        row = _make_alert_row()
        with patch(
            "output.api.routes.alerts.DocumentStore", autospec=True
        ) as MockStore:
            MockStore.return_value.get_alert = MagicMock(return_value=row)
            MockStore.return_value.close = MagicMock()
            resp = client.get(f"/v1/alerts/{row['id']}")
        assert resp.status_code == 200
        assert resp.json()["coin"] == "BTC"

    def test_returns_404_not_found(self, client):
        with patch(
            "output.api.routes.alerts.DocumentStore", autospec=True
        ) as MockStore:
            MockStore.return_value.get_alert = MagicMock(return_value=None)
            MockStore.return_value.close = MagicMock()
            resp = client.get("/v1/alerts/nonexistent-id")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Alerts — PATCH /{alert_id}/delivered
# ---------------------------------------------------------------------------


class TestMarkAlertDelivered:
    def test_returns_updated_true(self, client):
        with patch(
            "output.api.routes.alerts.DocumentStore", autospec=True
        ) as MockStore:
            MockStore.return_value.update_alert_delivered = MagicMock(return_value=True)
            MockStore.return_value.close = MagicMock()
            resp = client.patch("/v1/alerts/some-id/delivered")
        assert resp.status_code == 200
        assert resp.json()["updated"] is True

    def test_returns_404_when_not_found(self, client):
        with patch(
            "output.api.routes.alerts.DocumentStore", autospec=True
        ) as MockStore:
            MockStore.return_value.update_alert_delivered = MagicMock(
                return_value=False
            )
            MockStore.return_value.close = MagicMock()
            resp = client.patch("/v1/alerts/ghost/delivered")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Alerts — GET /failed-jobs
# ---------------------------------------------------------------------------


class TestFailedJobs:
    def test_returns_empty_list(self, client):
        with patch(
            "output.api.routes.alerts.DocumentStore", autospec=True
        ) as MockStore:
            MockStore.return_value.get_failed_jobs = MagicMock(return_value=[])
            MockStore.return_value.close = MagicMock()
            resp = client.get("/v1/alerts/failed-jobs")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_hours_query_param_passed(self, client):
        with patch(
            "output.api.routes.alerts.DocumentStore", autospec=True
        ) as MockStore:
            mock_fn = MagicMock(return_value=[])
            MockStore.return_value.get_failed_jobs = mock_fn
            MockStore.return_value.close = MagicMock()
            client.get("/v1/alerts/failed-jobs?hours=48")
        assert mock_fn.call_args[1]["hours"] == 48


# ---------------------------------------------------------------------------
# Reports — GET /v1/reports
# ---------------------------------------------------------------------------


class TestListReports:
    def test_returns_empty(self, client):
        with patch(
            "output.api.routes.reports.DocumentStore", autospec=True
        ) as MockStore:
            MockStore.return_value.list_reports = MagicMock(return_value=[])
            MockStore.return_value.close = MagicMock()
            resp = client.get("/v1/reports")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_returns_report_summaries(self, client):
        rows = [_make_report_row("r1"), _make_report_row("r2", "deep_dive")]
        with patch(
            "output.api.routes.reports.DocumentStore", autospec=True
        ) as MockStore:
            MockStore.return_value.list_reports = MagicMock(return_value=rows)
            MockStore.return_value.close = MagicMock()
            resp = client.get("/v1/reports")
        body = resp.json()
        assert len(body) == 2
        # Content field should NOT appear in summary
        assert "content" not in body[0]


# ---------------------------------------------------------------------------
# Reports — GET /v1/reports/{report_id}
# ---------------------------------------------------------------------------


class TestGetReport:
    def test_returns_full_report(self, client):
        row = _make_report_row("daily_brief_20240101")
        with patch(
            "output.api.routes.reports.DocumentStore", autospec=True
        ) as MockStore:
            MockStore.return_value.get_report = MagicMock(return_value=row)
            MockStore.return_value.close = MagicMock()
            resp = client.get("/v1/reports/daily_brief_20240101")
        assert resp.status_code == 200
        body = resp.json()
        assert body["content"] == "Report body text"

    def test_returns_404_not_found(self, client):
        with patch(
            "output.api.routes.reports.DocumentStore", autospec=True
        ) as MockStore:
            MockStore.return_value.get_report = MagicMock(return_value=None)
            MockStore.return_value.close = MagicMock()
            resp = client.get("/v1/reports/missing-report")
        assert resp.status_code == 404
