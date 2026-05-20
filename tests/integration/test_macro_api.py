"""Integration tests for the macro API endpoint.

GET /api/v1/macro

fetch_macro_data and assess_macro_context are mocked so tests run without
yfinance, network access, or real market data.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Shared mock payloads
# ---------------------------------------------------------------------------

_MARKET_DATA = {
    "btc_price": 65000.0,
    "btc_dominance": 52.0,
    "dxy": 104.0,
    "vix": 18.0,
    "tlt_price": 95.0,
    "spy_price": 520.0,
    "gld_price": 185.0,
    "ust_10y": 4.5,
    "timestamp": "2026-05-20T00:00:00+00:00",
    "data_available": True,
}

_ASSESSMENT = {
    "market_condition": "bull",
    "conviction": 0.42,
    "macro_score": 0.71,
    "risk_level": "low",
    "altseason_probability": 0.52,
    "fed_policy_effect": "dovish — rate cuts expected, liquidity tailwind for crypto",
    "dxy_impact": {"trend": "stable", "impact": "neutral", "strength": 0.0},
    "btc_dominance_trend": {"trend": "stable", "strength": 0.0, "altseason_probability": 0.52},
    "tradfi_correlation": {
        "btc_spy_correlation": 0.45,
        "btc_dxy_correlation": -0.3,
        "btc_gold_correlation": 0.0,
        "diversification_benefit": 0.625,
    },
    "market_cycle": {
        "cycle_phase": "markup",
        "confidence": 0.62,
        "time_to_cycle_change": "typically 6–18 months of upward trend",
        "investment_implication": "Mark-up phase — momentum favours bulls, trend-follow with stops",
    },
    "recommendations": [
        "Macro backdrop favours risk-on: increase crypto allocation",
        "Low VIX: complacency risk — consider hedges",
    ],
    "timestamp": "2026-05-20T00:00:00+00:00",
}

_BEAR_ASSESSMENT = {
    **_ASSESSMENT,
    "market_condition": "bear",
    "macro_score": 0.30,
    "risk_level": "high",
    "conviction": 0.40,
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


def _mock_macro(market_data=None, assessment=None):
    """Patch fetch_macro_data and assess_macro_context inside the route."""
    md = market_data or _MARKET_DATA
    asmnt = assessment or _ASSESSMENT
    return (
        patch("output.api.routes.macro.fetch_macro_data", return_value=md),
        patch("output.api.routes.macro.assess_macro_context", return_value=asmnt),
    )


# ---------------------------------------------------------------------------
# Happy-path tests
# ---------------------------------------------------------------------------


class TestMacroEndpointSuccess:
    def test_returns_200(self, client):
        p1, p2 = _mock_macro()
        with p1, p2:
            resp = client.get("/api/v1/macro")
        assert resp.status_code == 200

    def test_market_condition_is_valid_label(self, client):
        p1, p2 = _mock_macro()
        with p1, p2:
            resp = client.get("/api/v1/macro")
        assert resp.json()["market_condition"] in {"bull", "bear", "transition"}

    def test_macro_score_in_range(self, client):
        p1, p2 = _mock_macro()
        with p1, p2:
            resp = client.get("/api/v1/macro")
        val = resp.json()["macro_score"]
        assert 0.0 <= val <= 1.0

    def test_conviction_in_range(self, client):
        p1, p2 = _mock_macro()
        with p1, p2:
            resp = client.get("/api/v1/macro")
        val = resp.json()["conviction"]
        assert 0.0 <= val <= 1.0

    def test_risk_level_is_valid(self, client):
        p1, p2 = _mock_macro()
        with p1, p2:
            resp = client.get("/api/v1/macro")
        assert resp.json()["risk_level"] in {"low", "medium", "high"}

    def test_altseason_probability_in_range(self, client):
        p1, p2 = _mock_macro()
        with p1, p2:
            resp = client.get("/api/v1/macro")
        val = resp.json()["altseason_probability"]
        assert 0.0 <= val <= 1.0

    def test_dxy_impact_is_dict(self, client):
        p1, p2 = _mock_macro()
        with p1, p2:
            resp = client.get("/api/v1/macro")
        assert isinstance(resp.json()["dxy_impact"], dict)

    def test_btc_dominance_trend_is_dict(self, client):
        p1, p2 = _mock_macro()
        with p1, p2:
            resp = client.get("/api/v1/macro")
        assert isinstance(resp.json()["btc_dominance_trend"], dict)

    def test_tradfi_correlation_is_dict(self, client):
        p1, p2 = _mock_macro()
        with p1, p2:
            resp = client.get("/api/v1/macro")
        assert isinstance(resp.json()["tradfi_correlation"], dict)

    def test_market_cycle_is_dict(self, client):
        p1, p2 = _mock_macro()
        with p1, p2:
            resp = client.get("/api/v1/macro")
        assert isinstance(resp.json()["market_cycle"], dict)

    def test_recommendations_is_list(self, client):
        p1, p2 = _mock_macro()
        with p1, p2:
            resp = client.get("/api/v1/macro")
        assert isinstance(resp.json()["recommendations"], list)

    def test_timestamp_present(self, client):
        p1, p2 = _mock_macro()
        with p1, p2:
            resp = client.get("/api/v1/macro")
        assert "timestamp" in resp.json()

    def test_data_available_is_bool(self, client):
        p1, p2 = _mock_macro()
        with p1, p2:
            resp = client.get("/api/v1/macro")
        assert isinstance(resp.json()["data_available"], bool)

    def test_bear_condition_scenario(self, client):
        p1, p2 = _mock_macro(assessment=_BEAR_ASSESSMENT)
        with p1, p2:
            resp = client.get("/api/v1/macro")
        data = resp.json()
        assert data["market_condition"] == "bear"
        assert data["risk_level"] == "high"

    def test_data_unavailable_still_200(self, client):
        md = {**_MARKET_DATA, "data_available": False}
        p1, p2 = _mock_macro(market_data=md)
        with p1, p2:
            resp = client.get("/api/v1/macro")
        assert resp.status_code == 200
        assert resp.json()["data_available"] is False


# ---------------------------------------------------------------------------
# Error-handling tests
# ---------------------------------------------------------------------------


class TestMacroEndpointErrors:
    def test_fetch_exception_returns_500(self, client):
        with patch(
            "output.api.routes.macro.fetch_macro_data",
            side_effect=RuntimeError("network error"),
        ):
            resp = client.get("/api/v1/macro")
        assert resp.status_code == 500

    def test_500_body_has_detail(self, client):
        with patch(
            "output.api.routes.macro.fetch_macro_data",
            side_effect=RuntimeError("network error"),
        ):
            resp = client.get("/api/v1/macro")
        assert "detail" in resp.json()

    def test_assess_exception_returns_500(self, client):
        p_fetch = patch("output.api.routes.macro.fetch_macro_data", return_value=_MARKET_DATA)
        p_assess = patch(
            "output.api.routes.macro.assess_macro_context",
            side_effect=ValueError("assess failed"),
        )
        with p_fetch, p_assess:
            resp = client.get("/api/v1/macro")
        assert resp.status_code == 500
