"""Integration tests for the risk API endpoint.

GET /api/v1/coin/{symbol}/risk

All pipeline calls are mocked so tests run without API keys or network access.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from core.types import CoinAnalysis

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client():
    from output.api.app import create_app

    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _analysis(
    symbol: str = "BTC",
    price: float = 40_000.0,
    market_cap: float = 800e9,
    rsi_14: float = 52.0,
    bb_position: float = 0.55,
    volume_zscore: float = 0.5,
    macd_signal: str = "bullish_cross",
    dev_activity_score: float = 7.5,
    tokenomics_score: float = 6.0,
    github_commits_30d: int = 80,
    whale_accumulation: bool = False,
) -> CoinAnalysis:
    return CoinAnalysis(
        symbol=symbol,
        timestamp=datetime.now(timezone.utc),
        price_usd=price,
        market_cap=market_cap,
        rsi_14=rsi_14,
        macd_signal=macd_signal,
        bb_position=bb_position,
        volume_zscore=volume_zscore,
        dev_activity_score=dev_activity_score,
        tokenomics_score=tokenomics_score,
        github_commits_30d=github_commits_30d,
        whale_accumulation=whale_accumulation,
        sentiment_composite=0.3,
        confidence=0.75,
        recommendation="buy",
    )


# ---------------------------------------------------------------------------
# Happy-path tests
# ---------------------------------------------------------------------------


class TestRiskEndpointSuccess:
    def test_returns_200(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/risk")
        assert resp.status_code == 200

    def test_response_contains_symbol(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis("ETH")])
            resp = client.get("/api/v1/coin/ETH/risk")
        assert resp.json()["symbol"] == "ETH"

    def test_symbol_uppercased_in_response(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis("BTC")])
            resp = client.get("/api/v1/coin/btc/risk")
        assert resp.json()["symbol"] == "BTC"

    def test_technical_risk_present_and_in_range(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/risk")
        val = resp.json()["technical_risk"]
        assert 0.0 <= val <= 1.0

    def test_fundamental_risk_present_and_in_range(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/risk")
        val = resp.json()["fundamental_risk"]
        assert 0.0 <= val <= 1.0

    def test_market_risk_present_and_in_range(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/risk")
        val = resp.json()["market_risk"]
        assert 0.0 <= val <= 1.0

    def test_liquidity_risk_present_and_in_range(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/risk")
        val = resp.json()["liquidity_risk"]
        assert 0.0 <= val <= 1.0

    def test_regulatory_risk_present_and_in_range(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/risk")
        val = resp.json()["regulatory_risk"]
        assert 0.0 <= val <= 1.0

    def test_overall_risk_score_in_range(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/risk")
        val = resp.json()["overall_risk_score"]
        assert 0.0 <= val <= 1.0

    def test_risk_level_is_valid_label(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/risk")
        assert resp.json()["risk_level"] in {"low", "medium", "high", "critical"}

    def test_risk_factors_is_list(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/risk")
        assert isinstance(resp.json()["risk_factors"], list)

    def test_position_size_pct_positive(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/risk")
        assert resp.json()["position_size_pct"] > 0

    def test_take_profit_gt_stop_loss(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/risk")
        body = resp.json()
        assert body["take_profit_pct"] > body["stop_loss_pct"]

    def test_confidence_in_range(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/risk")
        val = resp.json()["confidence"]
        assert 0.0 <= val <= 1.0


# ---------------------------------------------------------------------------
# Error-handling tests
# ---------------------------------------------------------------------------


class TestRiskEndpointErrors:
    def test_empty_pipeline_returns_404(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[])
            resp = client.get("/api/v1/coin/UNKNOWN/risk")
        assert resp.status_code == 404

    def test_404_body_has_detail(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[])
            resp = client.get("/api/v1/coin/INVALID/risk")
        assert "detail" in resp.json()

    def test_pipeline_exception_returns_500(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(
                side_effect=RuntimeError("pipeline down")
            )
            resp = client.get("/api/v1/coin/BTC/risk")
        assert resp.status_code == 500

    def test_500_body_has_detail(self, client):
        with patch("output.api.routes.risk.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(
                side_effect=RuntimeError("pipeline down")
            )
            resp = client.get("/api/v1/coin/BTC/risk")
        assert "detail" in resp.json()
