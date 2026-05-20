"""Integration tests for /api/v1 analysis routes and async storage."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from core.types import CoinAnalysis
from output.api.app import create_app


def _analysis(**kwargs: Any) -> CoinAnalysis:
    """Build a minimal CoinAnalysis with safe defaults."""
    defaults: dict[str, Any] = dict(
        symbol="BTC",
        timestamp=datetime.now(timezone.utc),
        price_usd=65000.0,
        market_cap=1.2e12,
        rsi_14=55.0,
        macd_signal="neutral",
        bb_position=0.5,
        volume_zscore=0.2,
        nvt_signal=65.0,
        mvrv_zscore=1.8,
        active_addresses_7d=900_000,
        whale_accumulation=False,
        sentiment_composite=0.2,
        social_volume_24h=15_000,
        news_sentiment=0.1,
        github_commits_30d=200,
        dev_activity_score=8.0,
        tokenomics_score=9.0,
        research_summary="BTC performing well",
        bull_thesis="Institutional demand rising",
        bear_thesis="DXY headwinds remain",
        confidence=0.75,
        recommendation="buy",
        timeframe="1w",
    )
    defaults.update(kwargs)
    return CoinAnalysis(**defaults)


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


# ---------------------------------------------------------------------------
# GET /api/v1/coin/{symbol}/analysis
# ---------------------------------------------------------------------------


class TestCoinAnalysisRoute:
    def test_returns_200_on_success(self, client: TestClient) -> None:
        with patch(
            "processing.pipeline.Pipeline.run",
            new_callable=AsyncMock,
            return_value=[_analysis()],
        ):
            r = client.get("/api/v1/coin/BTC/analysis")
        assert r.status_code == 200

    def test_returns_404_when_no_data(self, client: TestClient) -> None:
        with patch(
            "processing.pipeline.Pipeline.run",
            new_callable=AsyncMock,
            return_value=[],
        ):
            r = client.get("/api/v1/coin/BTC/analysis")
        assert r.status_code == 404

    def test_symbol_uppercased_in_response(self, client: TestClient) -> None:
        with patch(
            "processing.pipeline.Pipeline.run",
            new_callable=AsyncMock,
            return_value=[_analysis(symbol="ETH")],
        ):
            r = client.get("/api/v1/coin/eth/analysis")
        assert r.status_code == 200
        assert r.json()["symbol"] == "ETH"

    def test_response_has_required_fields(self, client: TestClient) -> None:
        with patch(
            "processing.pipeline.Pipeline.run",
            new_callable=AsyncMock,
            return_value=[_analysis()],
        ):
            r = client.get("/api/v1/coin/BTC/analysis")
        data = r.json()
        for field in (
            "symbol",
            "price_usd",
            "market_cap",
            "rsi_14",
            "confidence",
            "recommendation",
            "timestamp",
        ):
            assert field in data, f"missing field: {field}"

    def test_price_matches_input(self, client: TestClient) -> None:
        with patch(
            "processing.pipeline.Pipeline.run",
            new_callable=AsyncMock,
            return_value=[_analysis(price_usd=70_000.0)],
        ):
            r = client.get("/api/v1/coin/BTC/analysis")
        assert r.json()["price_usd"] == pytest.approx(70_000.0)

    def test_returns_500_on_pipeline_error(self, client: TestClient) -> None:
        with patch(
            "processing.pipeline.Pipeline.run",
            new_callable=AsyncMock,
            side_effect=RuntimeError("pipeline exploded"),
        ):
            r = client.get("/api/v1/coin/BTC/analysis")
        assert r.status_code == 500


# ---------------------------------------------------------------------------
# POST /api/v1/analysis/batch
# ---------------------------------------------------------------------------


class TestBatchAnalysisRoute:
    def test_returns_200(self, client: TestClient) -> None:
        with patch(
            "processing.pipeline.Pipeline.run",
            new_callable=AsyncMock,
            return_value=[_analysis()],
        ):
            r = client.post("/api/v1/analysis/batch", json={"symbols": ["BTC"]})
        assert r.status_code == 200

    def test_returns_list(self, client: TestClient) -> None:
        with patch(
            "processing.pipeline.Pipeline.run",
            new_callable=AsyncMock,
            return_value=[_analysis()],
        ):
            r = client.post("/api/v1/analysis/batch", json={"symbols": ["BTC"]})
        assert isinstance(r.json(), list)

    def test_result_contains_symbol(self, client: TestClient) -> None:
        with patch(
            "processing.pipeline.Pipeline.run",
            new_callable=AsyncMock,
            return_value=[_analysis(symbol="SOL")],
        ):
            r = client.post("/api/v1/analysis/batch", json={"symbols": ["SOL"]})
        assert r.json()[0]["symbol"] == "SOL"

    def test_result_has_summary_fields(self, client: TestClient) -> None:
        with patch(
            "processing.pipeline.Pipeline.run",
            new_callable=AsyncMock,
            return_value=[_analysis()],
        ):
            r = client.post("/api/v1/analysis/batch", json={"symbols": ["BTC"]})
        data = r.json()[0]
        for field in ("symbol", "recommendation", "confidence", "price_usd", "rsi_14"):
            assert field in data

    def test_empty_symbols_returns_422(self, client: TestClient) -> None:
        r = client.post("/api/v1/analysis/batch", json={"symbols": []})
        assert r.status_code == 422

    def test_too_many_symbols_returns_422(self, client: TestClient) -> None:
        r = client.post(
            "/api/v1/analysis/batch",
            json={"symbols": [f"COIN{i}" for i in range(25)]},
        )
        assert r.status_code == 422

    def test_empty_pipeline_result_returns_empty_list(self, client: TestClient) -> None:
        with patch(
            "processing.pipeline.Pipeline.run",
            new_callable=AsyncMock,
            return_value=[],
        ):
            r = client.post("/api/v1/analysis/batch", json={"symbols": ["BTC"]})
        assert r.status_code == 200
        assert r.json() == []

    def test_pipeline_error_returns_500(self, client: TestClient) -> None:
        with patch(
            "processing.pipeline.Pipeline.run",
            new_callable=AsyncMock,
            side_effect=RuntimeError("pipeline error"),
        ):
            r = client.post("/api/v1/analysis/batch", json={"symbols": ["BTC"]})
        assert r.status_code == 500

    def test_multi_coin_batch(self, client: TestClient) -> None:
        batch = [_analysis(symbol="BTC"), _analysis(symbol="ETH")]
        with patch(
            "processing.pipeline.Pipeline.run",
            new_callable=AsyncMock,
            return_value=batch,
        ):
            r = client.post("/api/v1/analysis/batch", json={"symbols": ["BTC", "ETH"]})
        assert len(r.json()) == 2


# ---------------------------------------------------------------------------
# Async TimeSeriesDB methods
# ---------------------------------------------------------------------------


class TestTimeSeriesDBAsync:
    async def test_insert_ohlcv_async_returns_count(self) -> None:
        from storage.timeseries_db import TimeSeriesDB

        db = TimeSeriesDB(db_path=":memory:")
        row = dict(
            symbol="BTC",
            open_time="2024-01-01T00:00:00",
            open=42_000.0,
            high=43_000.0,
            low=41_500.0,
            close=42_500.0,
            volume=1_000.0,
        )
        n = await db.insert_ohlcv_async([row])
        assert n == 1
        db.close()

    async def test_query_ohlcv_async_returns_inserted_rows(self) -> None:
        from storage.timeseries_db import TimeSeriesDB

        db = TimeSeriesDB(db_path=":memory:")
        row = dict(
            symbol="ETH",
            open_time="2024-01-01T00:00:00",
            open=2_000.0,
            high=2_100.0,
            low=1_950.0,
            close=2_050.0,
            volume=500.0,
        )
        await db.insert_ohlcv_async([row])
        result = await db.query_ohlcv_async("ETH")
        assert len(result) == 1
        db.close()

    async def test_get_latest_price_async(self) -> None:
        from storage.timeseries_db import TimeSeriesDB

        db = TimeSeriesDB(db_path=":memory:")
        row = dict(
            symbol="BTC",
            open_time="2024-01-01T00:00:00",
            open=40_000.0,
            high=41_000.0,
            low=39_500.0,
            close=40_500.0,
            volume=1_000.0,
        )
        await db.insert_ohlcv_async([row])
        price = await db.get_latest_price_async("BTC")
        assert price == pytest.approx(40_500.0)
        db.close()

    async def test_get_latest_price_async_none_when_empty(self) -> None:
        from storage.timeseries_db import TimeSeriesDB

        db = TimeSeriesDB(db_path=":memory:")
        price = await db.get_latest_price_async("UNKNOWN")
        assert price is None
        db.close()

    async def test_get_symbols_async(self) -> None:
        from storage.timeseries_db import TimeSeriesDB

        db = TimeSeriesDB(db_path=":memory:")
        for sym in ("BTC", "ETH"):
            row = dict(
                symbol=sym,
                open_time="2024-01-01T00:00:00",
                open=1.0,
                high=2.0,
                low=0.5,
                close=1.5,
                volume=100.0,
            )
            await db.insert_ohlcv_async([row])
        syms = await db.get_symbols_async()
        assert "BTC" in syms
        assert "ETH" in syms
        db.close()

    async def test_insert_signals_async(self) -> None:
        from storage.timeseries_db import TimeSeriesDB

        db = TimeSeriesDB(db_path=":memory:")
        record = dict(
            symbol="BTC",
            timestamp="2024-01-01T00:00:00",
            rsi_14=55.0,
            macd="neutral",
            bb_pos=0.5,
            vol_zscore=0.2,
        )
        n = await db.insert_signals_async([record])
        assert n == 1
        db.close()

    async def test_query_signals_async(self) -> None:
        from storage.timeseries_db import TimeSeriesDB

        db = TimeSeriesDB(db_path=":memory:")
        record = dict(
            symbol="SOL",
            timestamp="2024-01-01T00:00:00",
            rsi_14=62.0,
            macd="bullish_cross",
            bb_pos=0.7,
            vol_zscore=1.1,
        )
        await db.insert_signals_async([record])
        rows = await db.query_signals_async("SOL")
        assert len(rows) == 1
        assert rows[0]["symbol"] == "SOL"
        db.close()


# ---------------------------------------------------------------------------
# Async DocumentStore methods
# ---------------------------------------------------------------------------


class TestDocumentStoreAsync:
    async def test_save_and_get_report_async(self) -> None:
        from storage.document_store import DocumentStore

        store = DocumentStore(db_url="sqlite:///:memory:")
        await store.save_report_async("r1", "daily_brief", "content body", coin="BTC")
        result = await store.get_report_async("r1")
        assert result is not None
        assert result["id"] == "r1"
        store.close()

    async def test_get_report_async_none_when_missing(self) -> None:
        from storage.document_store import DocumentStore

        store = DocumentStore(db_url="sqlite:///:memory:")
        result = await store.get_report_async("nonexistent")
        assert result is None
        store.close()

    async def test_list_reports_async(self) -> None:
        from storage.document_store import DocumentStore

        store = DocumentStore(db_url="sqlite:///:memory:")
        await store.save_report_async("r1", "daily_brief", "body1")
        await store.save_report_async("r2", "deep_dive", "body2")
        reports = await store.list_reports_async()
        assert len(reports) == 2
        store.close()

    async def test_list_reports_async_type_filter(self) -> None:
        from storage.document_store import DocumentStore

        store = DocumentStore(db_url="sqlite:///:memory:")
        await store.save_report_async("r1", "daily_brief", "body1")
        await store.save_report_async("r2", "deep_dive", "body2")
        reports = await store.list_reports_async(report_type="deep_dive")
        assert len(reports) == 1
        store.close()

    async def test_mark_alert_delivered_async(self) -> None:
        from core.types import Alert
        from storage.document_store import DocumentStore

        store = DocumentStore(db_url="sqlite:///:memory:")
        alert = Alert(
            id="a1",
            coin="BTC",
            alert_type="price_move",
            severity="high",
            trigger_value=65_000.0,
            threshold=60_000.0,
            message="New ATH",
            ai_context="",
            timestamp=datetime.now(timezone.utc),
            delivered=False,
        )
        await store.save_alert_async(alert)
        updated = await store.mark_alert_delivered("a1")
        assert updated is True
        row = await store.get_alert_async("a1")
        assert row is not None
        assert bool(row["delivered"]) is True
        store.close()

    async def test_list_alerts_async(self) -> None:
        from core.types import Alert
        from storage.document_store import DocumentStore

        store = DocumentStore(db_url="sqlite:///:memory:")
        alert = Alert(
            id="a2",
            coin="ETH",
            alert_type="whale_tx",
            severity="medium",
            trigger_value=1_000.0,
            threshold=500.0,
            message="Whale moved 1k ETH",
            ai_context="",
            timestamp=datetime.now(timezone.utc),
            delivered=False,
        )
        await store.save_alert_async(alert)
        rows = await store.list_alerts_async(coin="ETH")
        assert len(rows) == 1
        store.close()

    async def test_get_alerts_range(self) -> None:
        from core.types import Alert
        from storage.document_store import DocumentStore

        store = DocumentStore(db_url="sqlite:///:memory:")
        alert = Alert(
            id="a3",
            coin="BTC",
            alert_type="sentiment_spike",
            severity="low",
            trigger_value=0.9,
            threshold=0.8,
            message="Sentiment spike",
            ai_context="",
            timestamp=datetime.now(timezone.utc),
            delivered=False,
        )
        await store.save_alert_async(alert)
        rows = await store.get_alerts_range(
            "BTC", "2020-01-01T00:00:00Z", "2030-01-01T00:00:00Z"
        )
        assert len(rows) == 1
        store.close()

    async def test_update_alert_delivered_async(self) -> None:
        from core.types import Alert
        from storage.document_store import DocumentStore

        store = DocumentStore(db_url="sqlite:///:memory:")
        alert = Alert(
            id="a4",
            coin="SOL",
            alert_type="price_move",
            severity="critical",
            trigger_value=200.0,
            threshold=150.0,
            message="SOL breakout",
            ai_context="",
            timestamp=datetime.now(timezone.utc),
            delivered=False,
        )
        await store.save_alert_async(alert)
        updated = await store.update_alert_delivered_async("a4")
        assert updated is True
        store.close()
