"""Unit tests for ingestion layer collectors.

All external HTTP calls are mocked with unittest.mock so tests run offline.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.config import Config
from core.exceptions import IngestionError, RateLimitError
from core.rate_limiter import RateLimiterRegistry
from core.types import CollectionResult
from tests.fixtures.market_data import (
    binance_funding_raw,
    binance_klines_raw,
    binance_orderbook_raw,
    binance_ticker_24hr_raw,
    coingecko_global_raw,
    coingecko_markets_raw,
    coingecko_ohlcv_raw,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    RateLimiterRegistry.reset()
    yield
    RateLimiterRegistry.reset()


@pytest.fixture
def mock_config() -> Config:
    cfg = Config()
    cfg.market.binance_api_key = "test_key"
    cfg.market.binance_secret = "test_secret"
    cfg.market.coingecko_api_key = "test_cg_key"
    return cfg


def _mock_response(status: int, json_data) -> MagicMock:
    """Build a fake aiohttp response context manager."""
    resp = MagicMock()
    resp.status = status
    resp.json = AsyncMock(return_value=json_data)

    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=resp)
    cm.__aexit__ = AsyncMock(return_value=False)
    return cm


def _mock_session(response_cm) -> MagicMock:
    """Build a fake aiohttp.ClientSession context manager."""
    session = MagicMock()
    session.get = MagicMock(return_value=response_cm)
    session.post = MagicMock(return_value=response_cm)

    session_cm = MagicMock()
    session_cm.__aenter__ = AsyncMock(return_value=session)
    session_cm.__aexit__ = AsyncMock(return_value=False)
    return session_cm


# ---------------------------------------------------------------------------
# BinanceCollector
# ---------------------------------------------------------------------------


class TestBinanceCollector:
    """Tests for ingestion/market/binance.py."""

    @pytest.mark.asyncio
    async def test_fetch_klines_success(self, mock_config):
        from ingestion.market.binance import BinanceCollector

        collector = BinanceCollector(mock_config)

        raw = binance_klines_raw("BTCUSDT", n=5)
        resp_cm = _mock_response(200, raw)
        session_cm = _mock_session(resp_cm)

        with patch("aiohttp.ClientSession", return_value=session_cm):
            result = await collector.fetch(symbol="BTCUSDT", timeframe="1h", limit=5)

        assert isinstance(result, CollectionResult)
        assert len(result.data) == 5
        assert not result.errors
        candle = result.data[0]
        assert candle["symbol"] == "BTCUSDT"
        assert isinstance(candle["open_time"], datetime)
        assert candle["open_time"].tzinfo == timezone.utc
        assert candle["volume"] == 1000.5

    @pytest.mark.asyncio
    async def test_fetch_klines_invalid_timeframe(self, mock_config):
        from ingestion.market.binance import BinanceCollector

        collector = BinanceCollector(mock_config)
        result = await collector.fetch(symbol="BTCUSDT", timeframe="invalid")
        assert result.errors
        assert "Invalid timeframe" in result.errors[0]

    @pytest.mark.asyncio
    async def test_fetch_klines_rate_limit_error(self, mock_config):
        from ingestion.market.binance import BinanceCollector

        collector = BinanceCollector(mock_config)

        resp_cm = _mock_response(429, {"msg": "Too many requests"})
        session_cm = _mock_session(resp_cm)

        with patch("aiohttp.ClientSession", return_value=session_cm):
            with patch.object(collector, "_retry", side_effect=RateLimitError("429")):
                result = await collector.fetch()

        assert result.errors

    @pytest.mark.asyncio
    async def test_fetch_24hr_ticker(self, mock_config):
        from ingestion.market.binance import BinanceCollector

        collector = BinanceCollector(mock_config)

        raw = binance_ticker_24hr_raw("BTCUSDT")
        resp_cm = _mock_response(200, raw)
        session_cm = _mock_session(resp_cm)

        with patch("aiohttp.ClientSession", return_value=session_cm):
            result = await collector.fetch_24hr_ticker(symbol="BTCUSDT")

        assert len(result.data) == 1
        ticker = result.data[0]
        assert ticker["symbol"] == "BTCUSDT"
        assert ticker["price_change_pct"] == 1.25
        assert ticker["volume"] == 25000.0

    @pytest.mark.asyncio
    async def test_fetch_funding_rate(self, mock_config):
        from ingestion.market.binance import BinanceCollector

        collector = BinanceCollector(mock_config)

        raw = binance_funding_raw("BTCUSDT", n=3)
        resp_cm = _mock_response(200, raw)
        session_cm = _mock_session(resp_cm)

        with patch("aiohttp.ClientSession", return_value=session_cm):
            result = await collector.fetch_funding_rate(symbol="BTCUSDT", limit=3)

        assert len(result.data) == 3
        assert "current_funding_rate" in result.metadata
        record = result.data[0]
        assert "funding_rate" in record
        assert isinstance(record["funding_time"], datetime)

    @pytest.mark.asyncio
    async def test_fetch_orderbook(self, mock_config):
        from ingestion.market.binance import BinanceCollector

        collector = BinanceCollector(mock_config)

        raw = binance_orderbook_raw("BTCUSDT")
        resp_cm = _mock_response(200, raw)
        session_cm = _mock_session(resp_cm)

        with patch("aiohttp.ClientSession", return_value=session_cm):
            result = await collector.fetch_orderbook(symbol="BTCUSDT", depth=20)

        assert len(result.data) == 1
        book = result.data[0]
        assert len(book["bids"]) == 3
        assert len(book["asks"]) == 3
        assert book["mid_price"] > 0
        assert book["spread"] > 0

    @pytest.mark.asyncio
    async def test_fetch_klines_http_error_returns_error_result(self, mock_config):
        from ingestion.market.binance import BinanceCollector

        collector = BinanceCollector(mock_config)

        with patch.object(collector, "_retry", side_effect=IngestionError("HTTP 503")):
            result = await collector.fetch(symbol="BTCUSDT")

        assert result.errors
        assert not result.data


# ---------------------------------------------------------------------------
# CoinGeckoCollector
# ---------------------------------------------------------------------------


class TestCoinGeckoCollector:
    """Tests for ingestion/market/coingecko.py."""

    @pytest.mark.asyncio
    async def test_fetch_markets_success(self, mock_config):
        from ingestion.market.coingecko import CoinGeckoCollector

        collector = CoinGeckoCollector(mock_config)

        raw = coingecko_markets_raw("bitcoin")
        resp_cm = _mock_response(200, raw)
        session_cm = _mock_session(resp_cm)

        with patch("aiohttp.ClientSession", return_value=session_cm):
            result = await collector.fetch(coin_ids=["bitcoin"])

        assert len(result.data) == 1
        coin = result.data[0]
        assert coin["symbol"] == "BTC"
        assert coin["price_usd"] == 40_500.0
        assert coin["market_cap"] == 800_000_000_000

    @pytest.mark.asyncio
    async def test_fetch_ohlcv(self, mock_config):
        from ingestion.market.coingecko import CoinGeckoCollector

        collector = CoinGeckoCollector(mock_config)

        raw = coingecko_ohlcv_raw("bitcoin", n=5)
        resp_cm = _mock_response(200, raw)
        session_cm = _mock_session(resp_cm)

        with patch("aiohttp.ClientSession", return_value=session_cm):
            result = await collector.fetch_ohlcv(coin_id="bitcoin", days=5)

        assert len(result.data) == 5
        candle = result.data[0]
        assert "open" in candle
        assert "high" in candle
        assert "low" in candle
        assert "close" in candle
        assert isinstance(candle["timestamp"], datetime)

    @pytest.mark.asyncio
    async def test_fetch_global(self, mock_config):
        from ingestion.market.coingecko import CoinGeckoCollector

        collector = CoinGeckoCollector(mock_config)

        raw = coingecko_global_raw()
        resp_cm = _mock_response(200, raw)
        session_cm = _mock_session(resp_cm)

        with patch("aiohttp.ClientSession", return_value=session_cm):
            result = await collector.fetch_global()

        assert len(result.data) == 1
        data = result.data[0]
        assert data["btc_dominance_pct"] == 50.5
        assert data["total_market_cap_usd"] == 1_600_000_000_000

    @pytest.mark.asyncio
    async def test_fetch_rate_limit_returns_error(self, mock_config):
        from ingestion.market.coingecko import CoinGeckoCollector

        collector = CoinGeckoCollector(mock_config)

        with patch.object(collector, "_retry", side_effect=RateLimitError("429")):
            result = await collector.fetch(coin_ids=["bitcoin"])

        assert result.errors

    @pytest.mark.asyncio
    async def test_fetch_defaults_to_three_coins(self, mock_config):
        from ingestion.market.coingecko import CoinGeckoCollector

        collector = CoinGeckoCollector(mock_config)

        # Return empty list — we're testing params, not parsing
        resp_cm = _mock_response(200, [])
        session_cm = _mock_session(resp_cm)

        with patch("aiohttp.ClientSession", return_value=session_cm):
            await collector.fetch()  # no coin_ids arg

        # Verify default IDs were used
        call_kwargs = session_cm.__aenter__.return_value.get.call_args
        params = call_kwargs[1].get("params", {})
        assert "bitcoin" in params.get("ids", "")


# ---------------------------------------------------------------------------
# BaseCollector
# ---------------------------------------------------------------------------


class TestBaseCollector:
    """Tests for ingestion/base.py helpers."""

    def test_make_cache_key_is_deterministic(self):
        from ingestion.base import BaseCollector

        k1 = BaseCollector.make_cache_key("binance", symbol="BTC", timeframe="1h")
        k2 = BaseCollector.make_cache_key("binance", symbol="BTC", timeframe="1h")
        assert k1 == k2

    def test_make_cache_key_differs_for_different_params(self):
        from ingestion.base import BaseCollector

        k1 = BaseCollector.make_cache_key("binance", symbol="BTC")
        k2 = BaseCollector.make_cache_key("binance", symbol="ETH")
        assert k1 != k2

    def test_make_cache_key_has_source_prefix(self):
        from ingestion.base import BaseCollector

        key = BaseCollector.make_cache_key("coingecko", coin="bitcoin")
        assert key.startswith("ci:coingecko:")

    @pytest.mark.asyncio
    async def test_source_key_registers_rate_limiter(self, mock_config):
        """Collector with _source_key should have a limiter attached."""
        from ingestion.market.binance import BinanceCollector

        collector = BinanceCollector(mock_config)
        assert collector._limiter is not None

    @pytest.mark.asyncio
    async def test_no_source_key_no_limiter(self, mock_config):
        """Collector without _source_key should have no limiter."""
        from core.types import CollectionResult
        from ingestion.base import BaseCollector

        class NakedCollector(BaseCollector):
            async def fetch(self, **kwargs):
                return CollectionResult()

        collector = NakedCollector(mock_config)
        assert collector._limiter is None
