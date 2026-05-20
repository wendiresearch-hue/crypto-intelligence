"""Unit tests for processing/pipeline.py — tests _process_bundle synchronously."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.types import CoinAnalysis
from ingestion.manager import IngestionBundle
from processing.pipeline import Pipeline
from tests.fixtures.market_data import make_ohlcv_result

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_bundle(
    symbol: str = "BTC",
    price: float = 40500.0,
    n_candles: int = 50,
) -> IngestionBundle:
    """Build a populated IngestionBundle without hitting any API."""
    ohlcv = make_ohlcv_result(symbol, n=n_candles)
    market = {
        "symbol": symbol,
        "name": symbol,
        "price_usd": price,
        "market_cap": 800e9,
        "volume_24h": 25e9,
        "price_change_24h_pct": 1.25,
        "circulating_supply": 19_500_000,
        "fetched_at": "2024-01-01T00:00:00+00:00",
    }
    bundle = IngestionBundle(symbols=[symbol])
    bundle.market[symbol] = market
    bundle.ohlcv[symbol] = ohlcv
    return bundle


# ---------------------------------------------------------------------------
# Pipeline._process_bundle (synchronous — no mocking needed)
# ---------------------------------------------------------------------------


class TestProcessBundle:
    def test_returns_list_of_coin_analysis(self):
        pipeline = Pipeline.__new__(Pipeline)  # skip __init__
        bundle = _make_bundle("BTC")
        results = pipeline._process_bundle(bundle)
        assert len(results) == 1
        assert isinstance(results[0], CoinAnalysis)

    def test_price_usd_populated_correctly(self):
        pipeline = Pipeline.__new__(Pipeline)
        bundle = _make_bundle("BTC", price=45000.0)
        result = pipeline._process_bundle(bundle)[0]
        assert result.price_usd == 45000.0

    def test_symbol_uppercase(self):
        pipeline = Pipeline.__new__(Pipeline)
        bundle = _make_bundle("btc")
        result = pipeline._process_bundle(bundle)[0]
        assert result.symbol == "BTC"

    def test_ta_computed_with_enough_candles(self):
        pipeline = Pipeline.__new__(Pipeline)
        bundle = _make_bundle("BTC", n_candles=50)
        result = pipeline._process_bundle(bundle)[0]
        # With 50 candles TA should run; RSI must be in valid range
        assert 0.0 <= result.rsi_14 <= 100.0

    def test_ta_defaults_with_few_candles(self):
        pipeline = Pipeline.__new__(Pipeline)
        bundle = _make_bundle("ETH", n_candles=10)
        result = pipeline._process_bundle(bundle)[0]
        assert result.rsi_14 == 50.0  # default
        assert result.macd_signal == "neutral"

    def test_missing_market_data_still_produces_record(self):
        """Symbol in bundle.symbols but no entry in bundle.market → price = 0."""
        pipeline = Pipeline.__new__(Pipeline)
        bundle = IngestionBundle(symbols=["XRP"])
        bundle.ohlcv["XRP"] = make_ohlcv_result("XRP", n=20)
        # No bundle.market["XRP"]
        results = pipeline._process_bundle(bundle)
        assert len(results) == 1
        assert results[0].price_usd == 0.0

    def test_missing_ohlcv_still_produces_record(self):
        """Symbol with market data but no OHLCV → TA defaults."""
        pipeline = Pipeline.__new__(Pipeline)
        bundle = IngestionBundle(symbols=["BTC"])
        bundle.market["BTC"] = {
            "symbol": "BTC",
            "price_usd": 40500.0,
            "market_cap": 800e9,
        }
        results = pipeline._process_bundle(bundle)
        assert len(results) == 1
        assert results[0].price_usd == 40500.0
        assert results[0].rsi_14 == 50.0

    def test_multiple_symbols(self):
        pipeline = Pipeline.__new__(Pipeline)
        bundle = IngestionBundle(symbols=["BTC", "ETH", "SOL"])
        for sym, price in [("BTC", 40500.0), ("ETH", 2500.0), ("SOL", 120.0)]:
            bundle.market[sym] = {"symbol": sym, "price_usd": price, "market_cap": 1e9}
            bundle.ohlcv[sym] = make_ohlcv_result(sym, n=10)
        results = pipeline._process_bundle(bundle)
        assert len(results) == 3
        symbols = {r.symbol for r in results}
        assert symbols == {"BTC", "ETH", "SOL"}

    def test_exception_in_one_symbol_does_not_abort_others(self):
        """If build_coin_analysis raises for one coin, others still complete."""
        pipeline = Pipeline.__new__(Pipeline)
        bundle = IngestionBundle(symbols=["BTC", "ETH"])
        bundle.market["BTC"] = {
            "symbol": "BTC",
            "price_usd": 40500.0,
            "market_cap": 800e9,
        }
        bundle.ohlcv["BTC"] = make_ohlcv_result("BTC", n=10)
        # ETH has malformed OHLCV that will cause SchemaValidationError
        bundle.market["ETH"] = {
            "symbol": "ETH",
            "price_usd": 2500.0,
            "market_cap": 300e9,
        }
        bundle.ohlcv["ETH"] = [{"open": "bad_data"}]  # missing required fields

        results = pipeline._process_bundle(bundle)
        # BTC should still succeed
        assert any(r.symbol == "BTC" for r in results)


# ---------------------------------------------------------------------------
# Pipeline.run (async — mocks IngestionManager.collect)
# ---------------------------------------------------------------------------


class TestPipelineRun:
    @pytest.mark.asyncio
    async def test_run_calls_ingestion_manager(self):
        bundle = _make_bundle("BTC", price=40500.0, n_candles=50)
        with patch.object(
            Pipeline, "__init__", lambda self: setattr(self, "_manager", MagicMock())
        ):
            pipeline = Pipeline()
            pipeline._manager.collect = AsyncMock(return_value=bundle)
            results = await pipeline.run(["BTC"])

        pipeline._manager.collect.assert_called_once()
        assert len(results) == 1
        assert results[0].symbol == "BTC"

    @pytest.mark.asyncio
    async def test_run_uppercases_symbols(self):
        bundle = _make_bundle("BTC", n_candles=10)
        with patch.object(
            Pipeline, "__init__", lambda self: setattr(self, "_manager", MagicMock())
        ):
            pipeline = Pipeline()
            pipeline._manager.collect = AsyncMock(return_value=bundle)
            await pipeline.run(["btc"])

        call_args = pipeline._manager.collect.call_args
        symbols_passed = call_args[0][0]
        assert symbols_passed == ["BTC"]

    @pytest.mark.asyncio
    async def test_run_returns_empty_on_manager_failure(self):
        with patch.object(
            Pipeline, "__init__", lambda self: setattr(self, "_manager", MagicMock())
        ):
            pipeline = Pipeline()
            pipeline._manager.collect = AsyncMock(
                return_value=IngestionBundle(symbols=["BTC"])  # empty bundle
            )
            results = await pipeline.run(["BTC"])

        # Empty bundle → no market data → price=0, still one result
        assert len(results) == 1
        assert results[0].price_usd == 0.0
