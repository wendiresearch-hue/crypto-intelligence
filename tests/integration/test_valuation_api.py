"""Integration tests for the valuation API endpoint.

GET /api/v1/coin/{symbol}/valuation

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
    nvt_signal: float = 65.0,
    mvrv_zscore: float = 1.2,
) -> CoinAnalysis:
    return CoinAnalysis(
        symbol=symbol,
        timestamp=datetime.now(timezone.utc),
        price_usd=price,
        market_cap=market_cap,
        rsi_14=62.0,
        macd_signal="bullish_cross",
        bb_position=0.7,
        volume_zscore=1.5,
        nvt_signal=nvt_signal,
        mvrv_zscore=mvrv_zscore,
        sentiment_composite=0.4,
        confidence=0.7,
        recommendation="buy",
    )


# ---------------------------------------------------------------------------
# Happy-path tests
# ---------------------------------------------------------------------------


class TestValuationEndpointSuccess:
    def test_returns_200(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/valuation")
        assert resp.status_code == 200

    def test_response_contains_symbol(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis("ETH")])
            resp = client.get("/api/v1/coin/ETH/valuation")
        assert resp.json()["symbol"] == "ETH"

    def test_response_contains_price_usd(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(
                return_value=[_analysis(price=40_000.0)]
            )
            resp = client.get("/api/v1/coin/BTC/valuation")
        assert resp.json()["price_usd"] == pytest.approx(40_000.0)

    def test_response_contains_market_cap(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(
                return_value=[_analysis(market_cap=800e9)]
            )
            resp = client.get("/api/v1/coin/BTC/valuation")
        assert resp.json()["market_cap"] == pytest.approx(800e9)

    def test_symbol_uppercased_in_response(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis("BTC")])
            resp = client.get("/api/v1/coin/btc/valuation")
        assert resp.json()["symbol"] == "BTC"

    def test_nvt_ratio_present(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/valuation")
        assert "nvt_ratio" in resp.json()

    def test_mvrv_ratio_present(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/valuation")
        assert "mvrv_ratio" in resp.json()

    def test_ps_ratio_present(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/valuation")
        assert "ps_ratio" in resp.json()

    def test_overall_assessment_is_valid_label(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/valuation")
        assert resp.json()["overall_assessment"] in {"undervalued", "fair", "overvalued"}

    def test_confidence_between_0_and_1(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/valuation")
        confidence = resp.json()["confidence"]
        assert 0.0 <= confidence <= 1.0

    def test_fair_value_range_is_two_element_list(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/valuation")
        fvr = resp.json()["fair_value_range"]
        assert isinstance(fvr, list)
        assert len(fvr) == 2

    def test_fair_value_range_ordered(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/valuation")
        lo, hi = resp.json()["fair_value_range"]
        assert lo <= hi

    def test_nvt_assessment_valid_label(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/valuation")
        assert resp.json()["nvt_assessment"] in {"undervalued", "fair", "overvalued"}

    def test_mvrv_assessment_valid_label(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/valuation")
        assert resp.json()["mvrv_assessment"] in {"undervalued", "fair", "overvalued"}

    def test_price_percentile_in_range(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            resp = client.get("/api/v1/coin/BTC/valuation")
        pp = resp.json()["price_percentile"]
        assert 0.0 <= pp <= 1.0


# ---------------------------------------------------------------------------
# Error-handling tests
# ---------------------------------------------------------------------------


class TestValuationEndpointErrors:
    def test_empty_pipeline_returns_404(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[])
            resp = client.get("/api/v1/coin/UNKNOWN/valuation")
        assert resp.status_code == 404

    def test_404_body_has_detail(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[])
            resp = client.get("/api/v1/coin/INVALID/valuation")
        assert "detail" in resp.json()

    def test_pipeline_exception_returns_500(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(
                side_effect=RuntimeError("pipeline down")
            )
            resp = client.get("/api/v1/coin/BTC/valuation")
        assert resp.status_code == 500

    def test_500_body_has_detail(self, client):
        with patch("output.api.routes.valuation.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(
                side_effect=RuntimeError("pipeline down")
            )
            resp = client.get("/api/v1/coin/BTC/valuation")
        assert "detail" in resp.json()
