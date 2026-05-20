"""Unit tests for processing/normalizer.py."""

from datetime import datetime, timezone

import pytest

from core.exceptions import SchemaValidationError
from processing.normalizer import _to_utc, normalize_market_data, normalize_ohlcv

# ---------------------------------------------------------------------------
# normalize_ohlcv
# ---------------------------------------------------------------------------


class TestNormalizeOhlcv:
    def _valid_record(self, **overrides) -> dict:
        base = {
            "symbol": "btcusdt",
            "open_time": datetime(2024, 1, 1, tzinfo=timezone.utc),
            "open": 40000.0,
            "high": 41000.0,
            "low": 39000.0,
            "close": 40500.0,
            "volume": 1000.5,
        }
        base.update(overrides)
        return base

    def test_returns_uppercase_symbol(self):
        result = normalize_ohlcv([self._valid_record(symbol="btcusdt")])
        assert result[0]["symbol"] == "BTCUSDT"

    def test_converts_datetime_open_time_to_iso_string(self):
        dt = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
        result = normalize_ohlcv([self._valid_record(open_time=dt)])
        assert result[0]["open_time"] == "2024-01-01T12:00:00+00:00"

    def test_converts_unix_seconds_open_time(self):
        # 2024-01-01 00:00:00 UTC as a Unix seconds integer.
        # BinanceCollector converts ms→datetime before returning; _to_utc() receives seconds here.
        ts_sec = 1704067200
        result = normalize_ohlcv([self._valid_record(open_time=ts_sec)])
        assert "2024-01-01" in result[0]["open_time"]

    def test_converts_numeric_strings_to_float(self):
        result = normalize_ohlcv([self._valid_record(open="39000.5", close="40500.5")])
        assert result[0]["open"] == 39000.5
        assert result[0]["close"] == 40500.5

    def test_optional_fields_default_correctly(self):
        result = normalize_ohlcv([self._valid_record()])
        assert result[0]["quote_volume"] == 0.0
        assert result[0]["trades"] == 0

    def test_optional_fields_preserved_when_present(self):
        result = normalize_ohlcv(
            [self._valid_record(quote_volume=5_000_000, trades=999)]
        )
        assert result[0]["quote_volume"] == 5_000_000.0
        assert result[0]["trades"] == 999

    def test_missing_required_field_raises(self):
        rec = self._valid_record()
        del rec["close"]
        with pytest.raises(SchemaValidationError, match="close"):
            normalize_ohlcv([rec])

    def test_error_message_contains_index(self):
        valid = self._valid_record()
        invalid = self._valid_record()
        del invalid["volume"]
        with pytest.raises(SchemaValidationError, match=r"record\[1\]"):
            normalize_ohlcv([valid, invalid])

    def test_empty_input_returns_empty_list(self):
        assert normalize_ohlcv([]) == []

    def test_multiple_records(self):
        records = [self._valid_record(open=float(40000 + i)) for i in range(5)]
        result = normalize_ohlcv(records)
        assert len(result) == 5
        assert result[4]["open"] == 40004.0

    def test_naive_datetime_assumed_utc(self):
        naive_dt = datetime(2024, 1, 1, 0, 0)
        result = normalize_ohlcv([self._valid_record(open_time=naive_dt)])
        assert "+00:00" in result[0]["open_time"]


# ---------------------------------------------------------------------------
# normalize_market_data — three input shapes
# ---------------------------------------------------------------------------


class TestNormalizeMarketData:
    """Covers the pre-normalized, raw CoinGecko, and raw CMC shapes."""

    def test_pre_normalized_shape(self):
        """CoinGeckoCollector._normalize_market() output — must not lose price."""
        rec = {
            "symbol": "BTC",
            "name": "Bitcoin",
            "price_usd": 40500.0,
            "market_cap": 800e9,
            "volume_24h": 25e9,
            "price_change_24h_pct": 1.25,
            "circulating_supply": 19_500_000,
        }
        result = normalize_market_data([rec])[0]
        assert result["price_usd"] == 40500.0
        assert result["market_cap"] == 800e9

    def test_raw_coingecko_shape(self):
        """Raw CoinGecko API format with current_price key."""
        rec = {
            "symbol": "eth",
            "name": "Ethereum",
            "current_price": 2500.0,
            "market_cap": 300e9,
            "total_volume": 15e9,
            "price_change_percentage_24h": -0.5,
            "circulating_supply": 120_000_000,
        }
        result = normalize_market_data([rec])[0]
        assert result["symbol"] == "ETH"
        assert result["price_usd"] == 2500.0
        assert result["volume_24h"] == 15e9

    def test_raw_cmc_shape(self):
        """Raw CMC API format with nested quote.USD."""
        rec = {
            "symbol": "SOL",
            "name": "Solana",
            "circulating_supply": 430_000_000,
            "quote": {
                "USD": {
                    "price": 120.0,
                    "market_cap": 51e9,
                    "volume_24h": 2e9,
                    "percent_change_24h": 3.2,
                }
            },
        }
        result = normalize_market_data([rec])[0]
        assert result["price_usd"] == 120.0
        assert result["market_cap"] == 51e9

    def test_idempotent_on_pre_normalized(self):
        """Passing pre-normalized data through twice must not change values."""
        rec = {
            "symbol": "BTC",
            "price_usd": 40500.0,
            "market_cap": 800e9,
            "volume_24h": 25e9,
            "price_change_24h_pct": 1.25,
        }
        r1 = normalize_market_data([rec])[0]
        r2 = normalize_market_data([r1])[0]
        assert r1["price_usd"] == r2["price_usd"] == 40500.0
        assert r1["market_cap"] == r2["market_cap"]

    def test_symbol_uppercased(self):
        rec = {"symbol": "btc", "price_usd": 40500.0}
        result = normalize_market_data([rec])[0]
        assert result["symbol"] == "BTC"

    def test_none_values_default_to_zero(self):
        rec = {"symbol": "BTC", "market_cap": None, "circulating_supply": None}
        result = normalize_market_data([rec])[0]
        assert result["price_usd"] == 0.0
        assert result["market_cap"] == 0.0

    def test_fetched_at_is_iso_string(self):
        result = normalize_market_data([{"symbol": "BTC"}])[0]
        assert "T" in result["fetched_at"]

    def test_empty_input_returns_empty(self):
        assert normalize_market_data([]) == []


# ---------------------------------------------------------------------------
# _to_utc helper
# ---------------------------------------------------------------------------


class TestToUtc:
    def test_aware_datetime_unchanged(self):
        dt = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
        result = _to_utc(dt)
        assert result == "2024-06-01T12:00:00+00:00"

    def test_naive_datetime_gets_utc(self):
        dt = datetime(2024, 6, 1, 12, 0)
        result = _to_utc(dt)
        assert "+00:00" in result

    def test_unix_timestamp_int(self):
        result = _to_utc(0)
        assert "1970-01-01" in result

    def test_unix_timestamp_float(self):
        result = _to_utc(1_704_067_200.0)
        assert "2024-01-01" in result

    def test_string_passthrough(self):
        s = "2024-01-01T00:00:00+00:00"
        assert _to_utc(s) == s
