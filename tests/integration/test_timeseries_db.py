"""Integration tests for TimeSeriesDB — edge cases not covered in test_storage.py.

Focuses on: timestamp coercion, end_time filter, combined range filters,
symbol case-normalization, multi-symbol isolation, field precision,
and signal boundary values.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from storage.timeseries_db import TimeSeriesDB

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db():
    """Fresh in-memory DuckDB instance per test."""
    instance = TimeSeriesDB(db_path=":memory:")
    yield instance
    instance.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_BASE_TS = 1_700_000_000  # 2023-11-14 22:13:20 UTC


def _row(symbol: str = "BTC", offset_hours: int = 0, close: float = 40000.0) -> dict:
    return {
        "symbol": symbol,
        "open_time": datetime.fromtimestamp(
            _BASE_TS + offset_hours * 3600, tz=timezone.utc
        ),
        "open": close - 100,
        "high": close + 200,
        "low": close - 200,
        "close": close,
        "volume": 500.0,
        "quote_volume": 20_000_000.0,
        "trades": 250,
    }


def _sig(symbol: str = "BTC", offset_hours: int = 0, rsi: float = 50.0) -> dict:
    return {
        "symbol": symbol,
        "timestamp": datetime.fromtimestamp(
            _BASE_TS + offset_hours * 3600, tz=timezone.utc
        ),
        "rsi_14": rsi,
        "macd": "neutral",
        "bb_pos": 0.5,
        "vol_zscore": 0.0,
    }


# ---------------------------------------------------------------------------
# Symbol case normalization
# ---------------------------------------------------------------------------


class TestSymbolNormalization:
    def test_insert_lowercase_queryable_as_uppercase(self, db):
        row = _row("btc")
        row["symbol"] = "btc"
        db.insert_ohlcv([row])
        rows = db.query_ohlcv("BTC")
        assert len(rows) == 1

    def test_query_lowercase_returns_uppercase_data(self, db):
        db.insert_ohlcv([_row("ETH")])
        rows = db.query_ohlcv("eth")
        assert len(rows) == 1
        assert rows[0]["symbol"] == "ETH"

    def test_count_lowercase_symbol(self, db):
        db.insert_ohlcv([_row("SOL"), _row("SOL", offset_hours=1)])
        assert db.count_ohlcv("sol") == 2

    def test_delete_before_lowercase_symbol(self, db):
        db.insert_ohlcv([_row("sol", offset_hours=0), _row("sol", offset_hours=2)])
        cutoff = datetime.fromtimestamp(_BASE_TS + 3600, tz=timezone.utc)
        deleted = db.delete_before("sol", cutoff)
        assert deleted == 1


# ---------------------------------------------------------------------------
# Timestamp coercion — insert accepts multiple input types
# ---------------------------------------------------------------------------


class TestTimestampCoercion:
    def test_unix_int_timestamp(self, db):
        row = _row("BTC")
        row["open_time"] = _BASE_TS  # int
        count = db.insert_ohlcv([row])
        assert count == 1
        assert db.count_ohlcv("BTC") == 1

    def test_unix_float_timestamp(self, db):
        row = _row("BTC")
        row["open_time"] = float(_BASE_TS)
        db.insert_ohlcv([row])
        assert db.count_ohlcv("BTC") == 1

    def test_iso_string_timestamp(self, db):
        row = _row("BTC")
        row["open_time"] = "2023-11-14T22:13:20+00:00"
        db.insert_ohlcv([row])
        assert db.count_ohlcv("BTC") == 1

    def test_naive_datetime_accepted(self, db):
        row = _row("BTC")
        row["open_time"] = datetime(2023, 11, 14, 22, 13, 20)  # no tzinfo
        db.insert_ohlcv([row])
        assert db.count_ohlcv("BTC") == 1


# ---------------------------------------------------------------------------
# end_time and combined range filter on query_ohlcv
# ---------------------------------------------------------------------------


class TestOhlcvRangeFilter:
    def _seed(self, db, n: int = 6) -> None:
        db.insert_ohlcv([_row("BTC", offset_hours=i) for i in range(n)])

    def test_end_time_filter_excludes_newer_rows(self, db):
        self._seed(db)
        end = datetime.fromtimestamp(_BASE_TS + 2 * 3600, tz=timezone.utc)
        rows = db.query_ohlcv("BTC", limit=100, end_time=end)
        # Should return hours 0, 1, 2 only (3 rows)
        assert len(rows) == 3

    def test_combined_start_end_filter(self, db):
        self._seed(db)
        start = datetime.fromtimestamp(_BASE_TS + 1 * 3600, tz=timezone.utc)
        end = datetime.fromtimestamp(_BASE_TS + 3 * 3600, tz=timezone.utc)
        rows = db.query_ohlcv("BTC", limit=100, start_time=start, end_time=end)
        assert len(rows) == 3  # hours 1, 2, 3

    def test_range_filter_returns_empty_when_no_match(self, db):
        self._seed(db)
        future = datetime.fromtimestamp(_BASE_TS + 100 * 3600, tz=timezone.utc)
        rows = db.query_ohlcv("BTC", limit=100, start_time=future)
        assert rows == []

    def test_end_time_inclusive(self, db):
        self._seed(db, n=3)
        # end_time exactly equals the last candle's open_time
        end = datetime.fromtimestamp(_BASE_TS + 2 * 3600, tz=timezone.utc)
        rows = db.query_ohlcv("BTC", limit=100, end_time=end)
        assert len(rows) == 3  # all included (end is inclusive)


# ---------------------------------------------------------------------------
# Multi-symbol isolation
# ---------------------------------------------------------------------------


class TestMultiSymbol:
    def test_two_symbols_do_not_interfere(self, db):
        db.insert_ohlcv([_row("BTC", i) for i in range(5)])
        db.insert_ohlcv([_row("ETH", i, close=3000.0) for i in range(3)])
        assert db.count_ohlcv("BTC") == 5
        assert db.count_ohlcv("ETH") == 3

    def test_get_symbols_lists_all_inserted(self, db):
        db.insert_ohlcv([_row("BTC")])
        db.insert_ohlcv([_row("ETH", base_ts := 1)])
        db.insert_ohlcv([_row("SOL", base_ts)])
        symbols = db.get_symbols()
        assert set(symbols) == {"BTC", "ETH", "SOL"}

    def test_get_latest_price_per_symbol_independent(self, db):
        db.insert_ohlcv([_row("BTC", close=50000.0)])
        db.insert_ohlcv([_row("ETH", close=3000.0)])
        assert db.get_latest_price("BTC") == pytest.approx(50000.0)
        assert db.get_latest_price("ETH") == pytest.approx(3000.0)

    def test_mixed_symbol_batch_insert(self, db):
        batch = [_row("BTC", i) for i in range(3)] + [
            _row("ETH", i, close=2000.0) for i in range(2)
        ]
        db.insert_ohlcv(batch)
        assert db.count_ohlcv("BTC") == 3
        assert db.count_ohlcv("ETH") == 2


# ---------------------------------------------------------------------------
# Field precision and defaults
# ---------------------------------------------------------------------------


class TestFieldIntegrity:
    def test_ohlc_values_stored_precisely(self, db):
        row = _row("BTC")
        row.update(
            {"open": 12345.678, "high": 12400.001, "low": 12300.999, "close": 12350.5}
        )
        db.insert_ohlcv([row])
        stored = db.query_ohlcv("BTC")[0]
        assert stored["open"] == pytest.approx(12345.678, rel=1e-6)
        assert stored["high"] == pytest.approx(12400.001, rel=1e-6)
        assert stored["low"] == pytest.approx(12300.999, rel=1e-6)
        assert stored["close"] == pytest.approx(12350.5, rel=1e-6)

    def test_quote_volume_and_trades_default_zero(self, db):
        row = {
            "symbol": "BTC",
            "open_time": datetime.fromtimestamp(_BASE_TS, tz=timezone.utc),
            "open": 100.0,
            "high": 110.0,
            "low": 90.0,
            "close": 105.0,
            "volume": 10.0,
        }
        db.insert_ohlcv([row])
        stored = db.query_ohlcv("BTC")[0]
        assert stored["quote_volume"] == pytest.approx(0.0)
        assert stored["trades"] == 0

    def test_query_returns_expected_keys(self, db):
        db.insert_ohlcv([_row("BTC")])
        stored = db.query_ohlcv("BTC")[0]
        expected = {
            "symbol",
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "trades",
        }
        assert set(stored.keys()) == expected

    def test_count_after_partial_delete(self, db):
        db.insert_ohlcv([_row("BTC", i) for i in range(10)])
        cutoff = datetime.fromtimestamp(_BASE_TS + 5 * 3600, tz=timezone.utc)
        db.delete_before("BTC", cutoff)
        assert db.count_ohlcv("BTC") == 5


# ---------------------------------------------------------------------------
# Signals — boundary values and field completeness
# ---------------------------------------------------------------------------


class TestSignalBoundaries:
    def test_rsi_zero_boundary(self, db):
        db.insert_signals([_sig("BTC", rsi=0.0)])
        result = db.query_signals("BTC")
        assert result[0]["rsi_14"] == pytest.approx(0.0)

    def test_rsi_hundred_boundary(self, db):
        db.insert_signals([_sig("BTC", rsi=100.0)])
        result = db.query_signals("BTC")
        assert result[0]["rsi_14"] == pytest.approx(100.0)

    def test_bb_pos_zero(self, db):
        sig = _sig("BTC")
        sig["bb_pos"] = 0.0
        db.insert_signals([sig])
        assert db.query_signals("BTC")[0]["bb_pos"] == pytest.approx(0.0)

    def test_bb_pos_one(self, db):
        sig = _sig("BTC")
        sig["bb_pos"] = 1.0
        db.insert_signals([sig])
        assert db.query_signals("BTC")[0]["bb_pos"] == pytest.approx(1.0)

    def test_macd_string_values_preserved(self, db):
        for label in ("bullish_cross", "bearish_cross", "neutral"):
            sig = _sig(
                "BTC",
                offset_hours=("bullish_cross", "bearish_cross", "neutral").index(label),
            )
            sig["macd"] = label
            db.insert_signals([sig])
        results = {r["macd"] for r in db.query_signals("BTC")}
        assert results == {"bullish_cross", "bearish_cross", "neutral"}

    def test_signal_query_returns_expected_keys(self, db):
        db.insert_signals([_sig("ETH")])
        row = db.query_signals("ETH")[0]
        expected = {"symbol", "timestamp", "rsi_14", "macd", "bb_pos", "vol_zscore"}
        assert set(row.keys()) == expected

    def test_empty_signal_insert_returns_zero(self, db):
        assert db.insert_signals([]) == 0
