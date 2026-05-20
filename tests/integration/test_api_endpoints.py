"""Integration tests for API endpoints — scenarios not covered in test_api.py.

Focuses on: signals endpoint, reports deep-dive, report filters, alert
date-range params, validation boundaries, response schema shape.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client():
    from output.api.app import create_app

    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _signal_row(symbol: str = "BTC", offset: int = 0) -> dict:
    return {
        "symbol": symbol,
        "timestamp": f"2024-01-0{offset + 1}T00:00:00",
        "rsi_14": 55.0,
        "macd": "bullish_cross",
        "bb_pos": 0.6,
        "vol_zscore": 0.8,
    }


def _report_row(
    report_id: str = "r1", report_type: str = "daily_brief", coin: str = "BTC"
) -> dict:
    return {
        "id": report_id,
        "type": report_type,
        "coin": coin,
        "confidence": 0.75,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "content": "Report content here",
    }


def _alert_row(coin: str = "BTC", severity: str = "medium") -> dict:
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


# ---------------------------------------------------------------------------
# Coins — GET /{symbol}/signals
# ---------------------------------------------------------------------------


class TestSignalsEndpoint:
    def test_returns_200_with_data(self, client):
        rows = [_signal_row("BTC", i) for i in range(3)]
        with patch("output.api.routes.coins.TimeSeriesDB", autospec=True) as MockDB:
            MockDB.return_value.query_signals = MagicMock(return_value=rows)
            MockDB.return_value.close = MagicMock()
            resp = client.get("/v1/coins/BTC/signals")
        assert resp.status_code == 200
        assert len(resp.json()) == 3

    def test_returns_404_when_no_signals(self, client):
        with patch("output.api.routes.coins.TimeSeriesDB", autospec=True) as MockDB:
            MockDB.return_value.query_signals = MagicMock(return_value=[])
            MockDB.return_value.close = MagicMock()
            resp = client.get("/v1/coins/XRP/signals")
        assert resp.status_code == 404

    def test_response_contains_expected_fields(self, client):
        rows = [_signal_row("ETH")]
        with patch("output.api.routes.coins.TimeSeriesDB", autospec=True) as MockDB:
            MockDB.return_value.query_signals = MagicMock(return_value=rows)
            MockDB.return_value.close = MagicMock()
            resp = client.get("/v1/coins/ETH/signals")
        body = resp.json()[0]
        for field in ("symbol", "timestamp", "rsi_14", "macd", "bb_pos", "vol_zscore"):
            assert field in body

    def test_limit_param_passed_to_db(self, client):
        with patch("output.api.routes.coins.TimeSeriesDB", autospec=True) as MockDB:
            mock_query = MagicMock(return_value=[_signal_row()])
            MockDB.return_value.query_signals = mock_query
            MockDB.return_value.close = MagicMock()
            client.get("/v1/coins/BTC/signals?limit=10")
        assert mock_query.call_args[1]["limit"] == 10

    def test_limit_too_high_returns_422(self, client):
        resp = client.get("/v1/coins/BTC/signals?limit=999")
        assert resp.status_code == 422

    def test_symbol_uppercased(self, client):
        with patch("output.api.routes.coins.TimeSeriesDB", autospec=True) as MockDB:
            mock_query = MagicMock(return_value=[_signal_row()])
            MockDB.return_value.query_signals = mock_query
            MockDB.return_value.close = MagicMock()
            client.get("/v1/coins/sol/signals")
        args = mock_query.call_args[0][0]
        assert args == "SOL"


# ---------------------------------------------------------------------------
# OHLCV history — validation boundary
# ---------------------------------------------------------------------------


class TestHistoryValidation:
    def test_limit_too_high_returns_422(self, client):
        resp = client.get("/v1/coins/BTC/history?limit=9999")
        assert resp.status_code == 422

    def test_limit_zero_returns_422(self, client):
        resp = client.get("/v1/coins/BTC/history?limit=0")
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Alerts — delivered filter and limit validation
# ---------------------------------------------------------------------------


class TestAlertFilters:
    def test_delivered_true_filter_passed(self, client):
        with patch(
            "output.api.routes.alerts.DocumentStore", autospec=True
        ) as MockStore:
            mock_list = MagicMock(return_value=[])
            MockStore.return_value.list_alerts = mock_list
            MockStore.return_value.close = MagicMock()
            client.get("/v1/alerts?delivered=true")
        assert mock_list.call_args[1]["delivered"] is True

    def test_delivered_false_filter_passed(self, client):
        with patch(
            "output.api.routes.alerts.DocumentStore", autospec=True
        ) as MockStore:
            mock_list = MagicMock(return_value=[])
            MockStore.return_value.list_alerts = mock_list
            MockStore.return_value.close = MagicMock()
            client.get("/v1/alerts?delivered=false")
        assert mock_list.call_args[1]["delivered"] is False

    def test_limit_zero_returns_422(self, client):
        resp = client.get("/v1/alerts?limit=0")
        assert resp.status_code == 422

    def test_limit_too_high_returns_422(self, client):
        resp = client.get("/v1/alerts?limit=201")
        assert resp.status_code == 422

    def test_start_date_param_passed(self, client):
        with patch(
            "output.api.routes.alerts.DocumentStore", autospec=True
        ) as MockStore:
            mock_list = MagicMock(return_value=[])
            MockStore.return_value.list_alerts = mock_list
            MockStore.return_value.close = MagicMock()
            client.get("/v1/alerts?start=2024-01-01T00:00:00")
        assert mock_list.call_args[1]["start_time"] == "2024-01-01T00:00:00"

    def test_end_date_param_passed(self, client):
        with patch(
            "output.api.routes.alerts.DocumentStore", autospec=True
        ) as MockStore:
            mock_list = MagicMock(return_value=[])
            MockStore.return_value.list_alerts = mock_list
            MockStore.return_value.close = MagicMock()
            client.get("/v1/alerts?end=2024-12-31T23:59:59")
        assert mock_list.call_args[1]["end_time"] == "2024-12-31T23:59:59"


# ---------------------------------------------------------------------------
# Reports — POST /deep-dive/{coin}
# ---------------------------------------------------------------------------


class TestDeepDiveEndpoint:
    def test_returns_200(self, client):
        # DeepDiveReporter is imported locally inside the route function,
        # so we patch the class in its home module.
        with patch("output.reporters.deep_dive.DeepDiveReporter") as MockReporter:
            MockReporter.return_value.analyze = AsyncMock(
                return_value="Deep dive report content"
            )
            resp = client.post("/v1/reports/deep-dive/BTC")
        assert resp.status_code == 200

    def test_returns_500_on_reporter_error(self, client):
        with patch("output.reporters.deep_dive.DeepDiveReporter") as MockReporter:
            MockReporter.return_value.analyze = AsyncMock(
                side_effect=RuntimeError("API error")
            )
            resp = client.post("/v1/reports/deep-dive/SOL")
        assert resp.status_code == 500


# ---------------------------------------------------------------------------
# Reports — list filters
# ---------------------------------------------------------------------------


class TestReportFilters:
    def test_report_type_filter_passed(self, client):
        with patch(
            "output.api.routes.reports.DocumentStore", autospec=True
        ) as MockStore:
            mock_list = MagicMock(return_value=[])
            MockStore.return_value.list_reports = mock_list
            MockStore.return_value.close = MagicMock()
            client.get("/v1/reports?report_type=deep_dive")
        assert mock_list.call_args[1]["report_type"] == "deep_dive"

    def test_coin_filter_passed(self, client):
        with patch(
            "output.api.routes.reports.DocumentStore", autospec=True
        ) as MockStore:
            mock_list = MagicMock(return_value=[])
            MockStore.return_value.list_reports = mock_list
            MockStore.return_value.close = MagicMock()
            client.get("/v1/reports?coin=ETH")
        assert mock_list.call_args[1]["coin"] == "ETH"

    def test_report_summary_excludes_content(self, client):
        rows = [_report_row("r1"), _report_row("r2")]
        with patch(
            "output.api.routes.reports.DocumentStore", autospec=True
        ) as MockStore:
            MockStore.return_value.list_reports = MagicMock(return_value=rows)
            MockStore.return_value.close = MagicMock()
            resp = client.get("/v1/reports")
        for item in resp.json():
            assert "content" not in item

    def test_get_report_includes_content(self, client):
        row = _report_row("r99")
        with patch(
            "output.api.routes.reports.DocumentStore", autospec=True
        ) as MockStore:
            MockStore.return_value.get_report = MagicMock(return_value=row)
            MockStore.return_value.close = MagicMock()
            resp = client.get("/v1/reports/r99")
        assert resp.json()["content"] == "Report content here"
