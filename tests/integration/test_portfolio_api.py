"""Integration tests for Phase 7B — portfolio API endpoints.

POST /api/v1/portfolio/analyze
POST /api/v1/portfolio/rebalance

The underlying portfolio functions are called directly (no heavy mocking
needed — they are pure functions with no I/O).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Shared payloads
# ---------------------------------------------------------------------------

_COINS = [
    {"symbol": "BTC", "risk_score": 0.3, "price": 60000.0},
    {"symbol": "ETH", "risk_score": 0.4, "price": 3000.0},
    {"symbol": "SOL", "risk_score": 0.6, "price": 150.0},
]

_ANALYZE_BODY = {
    "coins": _COINS,
    "account_size": 100000.0,
    "risk_tolerance": "medium",
    "optimize_for": "balanced",
}

_REBALANCE_BODY = {
    "current_portfolio": {"BTC": 60.0, "ETH": 25.0, "SOL": 15.0},
    "target_portfolio": {"BTC": 40.0, "ETH": 35.0, "SOL": 25.0},
    "threshold_pct": 5.0,
}


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client():
    from output.api.app import create_app

    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


# ---------------------------------------------------------------------------
# POST /api/v1/portfolio/analyze — happy path
# ---------------------------------------------------------------------------


class TestPortfolioAnalyzeSuccess:
    def test_returns_200(self, client):
        resp = client.post("/api/v1/portfolio/analyze", json=_ANALYZE_BODY)
        assert resp.status_code == 200

    def test_positions_is_list(self, client):
        resp = client.post("/api/v1/portfolio/analyze", json=_ANALYZE_BODY)
        assert isinstance(resp.json()["positions"], list)

    def test_positions_not_empty(self, client):
        resp = client.post("/api/v1/portfolio/analyze", json=_ANALYZE_BODY)
        assert len(resp.json()["positions"]) > 0

    def test_portfolio_metrics_present(self, client):
        resp = client.post("/api/v1/portfolio/analyze", json=_ANALYZE_BODY)
        assert "portfolio_metrics" in resp.json()

    def test_diversification_score_in_range(self, client):
        resp = client.post("/api/v1/portfolio/analyze", json=_ANALYZE_BODY)
        val = resp.json()["portfolio_metrics"]["diversification_score"]
        assert 0.0 <= val <= 1.0

    def test_cash_allocation_nonnegative(self, client):
        resp = client.post("/api/v1/portfolio/analyze", json=_ANALYZE_BODY)
        assert resp.json()["portfolio_metrics"]["cash_allocation"] >= 0.0

    def test_rebalance_signals_is_list(self, client):
        resp = client.post("/api/v1/portfolio/analyze", json=_ANALYZE_BODY)
        assert isinstance(resp.json()["rebalance_signals"], list)

    def test_recommendations_is_list(self, client):
        resp = client.post("/api/v1/portfolio/analyze", json=_ANALYZE_BODY)
        assert isinstance(resp.json()["recommendations"], list)

    def test_conservative_optimize_returns_200(self, client):
        body = {**_ANALYZE_BODY, "optimize_for": "conservative"}
        resp = client.post("/api/v1/portfolio/analyze", json=body)
        assert resp.status_code == 200

    def test_growth_optimize_returns_200(self, client):
        body = {**_ANALYZE_BODY, "optimize_for": "growth"}
        resp = client.post("/api/v1/portfolio/analyze", json=body)
        assert resp.status_code == 200

    def test_position_has_required_fields(self, client):
        resp = client.post("/api/v1/portfolio/analyze", json=_ANALYZE_BODY)
        pos = resp.json()["positions"][0]
        for key in ("symbol", "allocation_pct", "position_size_usd", "entry_price",
                    "exit_targets", "stop_loss", "risk_score"):
            assert key in pos

    def test_exit_targets_ascending(self, client):
        resp = client.post("/api/v1/portfolio/analyze", json=_ANALYZE_BODY)
        for pos in resp.json()["positions"]:
            targets = pos["exit_targets"]
            if len(targets) >= 2:
                assert targets[0] < targets[-1]

    def test_low_risk_tolerance_returns_200(self, client):
        body = {**_ANALYZE_BODY, "risk_tolerance": "low"}
        resp = client.post("/api/v1/portfolio/analyze", json=body)
        assert resp.status_code == 200

    def test_high_risk_tolerance_returns_200(self, client):
        body = {**_ANALYZE_BODY, "risk_tolerance": "high"}
        resp = client.post("/api/v1/portfolio/analyze", json=body)
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# POST /api/v1/portfolio/analyze — errors
# ---------------------------------------------------------------------------


class TestPortfolioAnalyzeErrors:
    def test_invalid_risk_tolerance_returns_422(self, client):
        body = {**_ANALYZE_BODY, "risk_tolerance": "extreme"}
        resp = client.post("/api/v1/portfolio/analyze", json=body)
        assert resp.status_code == 422

    def test_invalid_optimize_for_returns_422(self, client):
        body = {**_ANALYZE_BODY, "optimize_for": "moon"}
        resp = client.post("/api/v1/portfolio/analyze", json=body)
        assert resp.status_code == 422

    def test_empty_coins_returns_422(self, client):
        body = {**_ANALYZE_BODY, "coins": []}
        resp = client.post("/api/v1/portfolio/analyze", json=body)
        assert resp.status_code == 422

    def test_negative_account_size_returns_422(self, client):
        body = {**_ANALYZE_BODY, "account_size": -1000.0}
        resp = client.post("/api/v1/portfolio/analyze", json=body)
        assert resp.status_code == 422

    def test_risk_score_out_of_range_returns_422(self, client):
        body = {
            **_ANALYZE_BODY,
            "coins": [{"symbol": "BTC", "risk_score": 1.5, "price": 60000.0}],
        }
        resp = client.post("/api/v1/portfolio/analyze", json=body)
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# POST /api/v1/portfolio/rebalance — happy path
# ---------------------------------------------------------------------------


class TestPortfolioRebalanceSuccess:
    def test_returns_200(self, client):
        resp = client.post("/api/v1/portfolio/rebalance", json=_REBALANCE_BODY)
        assert resp.status_code == 200

    def test_signals_is_list(self, client):
        resp = client.post("/api/v1/portfolio/rebalance", json=_REBALANCE_BODY)
        assert isinstance(resp.json()["signals"], list)

    def test_rebalance_needed_is_bool(self, client):
        resp = client.post("/api/v1/portfolio/rebalance", json=_REBALANCE_BODY)
        assert isinstance(resp.json()["rebalance_needed"], bool)

    def test_large_drift_triggers_rebalance(self, client):
        resp = client.post("/api/v1/portfolio/rebalance", json=_REBALANCE_BODY)
        assert resp.json()["rebalance_needed"] is True

    def test_no_drift_no_rebalance(self, client):
        body = {
            "current_portfolio": {"BTC": 50.0, "ETH": 50.0},
            "target_portfolio": {"BTC": 50.0, "ETH": 50.0},
            "threshold_pct": 5.0,
        }
        resp = client.post("/api/v1/portfolio/rebalance", json=body)
        assert resp.json()["rebalance_needed"] is False

    def test_threshold_pct_reflected_in_response(self, client):
        resp = client.post("/api/v1/portfolio/rebalance", json=_REBALANCE_BODY)
        assert resp.json()["threshold_pct"] == _REBALANCE_BODY["threshold_pct"]

    def test_signal_has_required_fields(self, client):
        resp = client.post("/api/v1/portfolio/rebalance", json=_REBALANCE_BODY)
        if resp.json()["signals"]:
            sig = resp.json()["signals"][0]
            for key in ("symbol", "action", "current_allocation", "target_allocation",
                        "drift_pct", "recommended_action"):
                assert key in sig

    def test_action_is_valid(self, client):
        resp = client.post("/api/v1/portfolio/rebalance", json=_REBALANCE_BODY)
        for sig in resp.json()["signals"]:
            assert sig["action"] in {"buy", "sell", "hold"}
