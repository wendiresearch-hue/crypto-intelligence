"""Integration tests for the storage layer.

All tests use in-process databases (:memory: for DuckDB and SQLite) so they
require no external services and leave no files on disk.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

import pytest

from core.types import Alert

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tsdb():
    """In-memory DuckDB TimeSeriesDB."""
    from storage.timeseries_db import TimeSeriesDB

    db = TimeSeriesDB(db_path=":memory:")
    yield db
    db.close()


@pytest.fixture
def docstore():
    """In-memory SQLite DocumentStore."""
    from storage.document_store import DocumentStore

    store = DocumentStore(db_url="sqlite:///:memory:")
    yield store
    store.close()


@pytest.fixture
def cache():
    """SimpleCache with short default TTL for expiry tests."""
    from storage.cache import SimpleCache

    return SimpleCache(default_ttl=60)


def _ohlcv(symbol: str = "BTC", n: int = 5, base_ts: int = 1_700_000_000) -> list[dict]:
    return [
        {
            "symbol": symbol,
            "open_time": datetime.fromtimestamp(base_ts + i * 3600, tz=timezone.utc),
            "open": 40000.0 + i * 10,
            "high": 40050.0 + i * 10,
            "low": 39950.0 + i * 10,
            "close": 40020.0 + i * 10,
            "volume": 1000.0 + i * 5,
            "quote_volume": 40_000_000.0,
            "trades": 500,
        }
        for i in range(n)
    ]


def _alert(coin: str = "BTC", severity: str = "medium") -> Alert:
    return Alert(
        id=str(uuid.uuid4()),
        coin=coin,
        alert_type="rsi_overbought",
        severity=severity,
        trigger_value=75.0,
        threshold=70.0,
        message=f"{coin} RSI triggered",
        ai_context="Test context",
        timestamp=datetime.now(timezone.utc),
    )


# ---------------------------------------------------------------------------
# TimeSeriesDB — OHLCV
# ---------------------------------------------------------------------------


class TestTimeSeriesDBOhlcv:
    def test_insert_returns_count(self, tsdb):
        records = _ohlcv("BTC", n=5)
        result = tsdb.insert_ohlcv(records)
        assert result == 5

    def test_insert_empty_returns_zero(self, tsdb):
        assert tsdb.insert_ohlcv([]) == 0

    def test_query_returns_oldest_to_newest(self, tsdb):
        tsdb.insert_ohlcv(_ohlcv("BTC", n=3))
        rows = tsdb.query_ohlcv("BTC", limit=10)
        assert len(rows) == 3
        assert rows[0]["open"] < rows[-1]["open"]

    def test_query_respects_limit(self, tsdb):
        tsdb.insert_ohlcv(_ohlcv("BTC", n=10))
        rows = tsdb.query_ohlcv("BTC", limit=3)
        assert len(rows) == 3

    def test_query_unknown_symbol_returns_empty(self, tsdb):
        assert tsdb.query_ohlcv("UNKNOWN") == []

    def test_insert_deduplicates_on_conflict(self, tsdb):
        records = _ohlcv("BTC", n=3)
        tsdb.insert_ohlcv(records)
        tsdb.insert_ohlcv(records)  # second insert — all duplicates
        assert tsdb.count_ohlcv("BTC") == 3

    def test_count_ohlcv(self, tsdb):
        tsdb.insert_ohlcv(_ohlcv("ETH", n=7))
        assert tsdb.count_ohlcv("ETH") == 7

    def test_count_unknown_symbol(self, tsdb):
        assert tsdb.count_ohlcv("MISSING") == 0

    def test_get_latest_price(self, tsdb):
        tsdb.insert_ohlcv(_ohlcv("BTC", n=5))
        price = tsdb.get_latest_price("BTC")
        assert price is not None
        # Last candle close = 40020 + 4*10 = 40060
        assert price == pytest.approx(40060.0)

    def test_get_latest_price_unknown_returns_none(self, tsdb):
        assert tsdb.get_latest_price("MISSING") is None

    def test_get_symbols_empty(self, tsdb):
        assert tsdb.get_symbols() == []

    def test_get_symbols_after_insert(self, tsdb):
        tsdb.insert_ohlcv(_ohlcv("BTC", n=2))
        tsdb.insert_ohlcv(_ohlcv("ETH", n=2, base_ts=1_700_100_000))
        symbols = tsdb.get_symbols()
        assert "BTC" in symbols
        assert "ETH" in symbols
        assert symbols == sorted(symbols)

    def test_delete_before_removes_old_rows(self, tsdb):
        records = _ohlcv("BTC", n=6, base_ts=1_700_000_000)
        tsdb.insert_ohlcv(records)
        # Delete rows before hour 3 (first 3 rows)
        cutoff = datetime.fromtimestamp(1_700_000_000 + 3 * 3600, tz=timezone.utc)
        deleted = tsdb.delete_before("BTC", cutoff)
        assert deleted == 3
        assert tsdb.count_ohlcv("BTC") == 3

    def test_delete_before_unknown_symbol_returns_zero(self, tsdb):
        cutoff = datetime.now(timezone.utc)
        assert tsdb.delete_before("GHOST", cutoff) == 0

    def test_query_with_start_time_filter(self, tsdb):
        tsdb.insert_ohlcv(_ohlcv("BTC", n=5, base_ts=1_700_000_000))
        start = datetime.fromtimestamp(1_700_000_000 + 2 * 3600, tz=timezone.utc)
        rows = tsdb.query_ohlcv("BTC", limit=10, start_time=start)
        # DuckDB TIMESTAMP returns naive datetimes; compare as ISO strings.
        start_str = start.replace(tzinfo=None).isoformat()
        for r in rows:
            ts = r["open_time"]
            ts_str = ts.isoformat() if isinstance(ts, datetime) else str(ts)
            assert (
                ts_str >= start_str
            ), f"Row timestamp {ts_str!r} is before start {start_str!r}"

    def test_close_and_reopen(self, tsdb):
        # :memory: DuckDB loses data on close — this tests that close() is idempotent
        # and _get_conn() recreates a valid (empty) connection after reopening.
        tsdb.insert_ohlcv(_ohlcv("BTC", n=3))
        assert tsdb.count_ohlcv("BTC") == 3
        tsdb.close()
        assert tsdb._conn is None
        # After close, reopening gives a clean in-memory DB
        assert tsdb.count_ohlcv("BTC") == 0  # data gone — expected for :memory:


# ---------------------------------------------------------------------------
# TimeSeriesDB — Signals
# ---------------------------------------------------------------------------


class TestTimeSeriesDBSignals:
    def _signal(self, symbol: str, ts_offset: int = 0) -> dict:
        return {
            "symbol": symbol,
            "timestamp": datetime.fromtimestamp(
                1_700_000_000 + ts_offset, tz=timezone.utc
            ),
            "rsi_14": 62.5,
            "macd": "bullish_cross",
            "bb_pos": 0.7,
            "vol_zscore": 1.2,
        }

    def test_insert_signals(self, tsdb):
        rows = [self._signal("BTC", i * 3600) for i in range(3)]
        assert tsdb.insert_signals(rows) == 3

    def test_insert_signals_deduplicates(self, tsdb):
        rows = [self._signal("ETH", i * 3600) for i in range(3)]
        tsdb.insert_signals(rows)
        tsdb.insert_signals(rows)
        results = tsdb.query_signals("ETH", limit=10)
        assert len(results) == 3

    def test_query_signals_ordered(self, tsdb):
        rows = [self._signal("BTC", i * 3600) for i in range(4)]
        tsdb.insert_signals(rows)
        results = tsdb.query_signals("BTC", limit=10)
        assert len(results) == 4
        timestamps = [str(r["timestamp"]) for r in results]
        assert timestamps == sorted(timestamps)

    def test_query_signals_limit(self, tsdb):
        rows = [self._signal("SOL", i * 3600) for i in range(10)]
        tsdb.insert_signals(rows)
        results = tsdb.query_signals("SOL", limit=3)
        assert len(results) == 3

    def test_query_signals_unknown_returns_empty(self, tsdb):
        assert tsdb.query_signals("GHOST") == []


# ---------------------------------------------------------------------------
# DocumentStore — Reports
# ---------------------------------------------------------------------------


class TestDocumentStoreReports:
    def test_save_and_get_report(self, docstore):
        docstore.save_report(
            "r1", "daily_brief", "Content here", coin="BTC", confidence=0.8
        )
        row = docstore.get_report("r1")
        assert row is not None
        assert row["content"] == "Content here"
        assert row["confidence"] == pytest.approx(0.8)

    def test_get_report_not_found(self, docstore):
        assert docstore.get_report("nonexistent") is None

    def test_save_report_upserts(self, docstore):
        docstore.save_report("r1", "daily_brief", "v1")
        docstore.save_report("r1", "daily_brief", "v2")
        row = docstore.get_report("r1")
        assert row["content"] == "v2"

    def test_list_reports_empty(self, docstore):
        assert docstore.list_reports() == []

    def test_list_reports_limit(self, docstore):
        for i in range(5):
            docstore.save_report(f"r{i}", "daily_brief", f"content {i}")
        rows = docstore.list_reports(limit=3)
        assert len(rows) == 3

    def test_list_reports_filter_by_type(self, docstore):
        docstore.save_report("brief1", "daily_brief", "brief content")
        docstore.save_report("dive1", "deep_dive", "dive content", coin="ETH")
        rows = docstore.list_reports(report_type="deep_dive")
        assert len(rows) == 1
        assert rows[0]["id"] == "dive1"

    def test_list_reports_filter_by_coin(self, docstore):
        docstore.save_report("r1", "deep_dive", "btc report", coin="BTC")
        docstore.save_report("r2", "deep_dive", "eth report", coin="ETH")
        rows = docstore.list_reports(coin="BTC")
        assert all(r["coin"] == "BTC" for r in rows)


# ---------------------------------------------------------------------------
# DocumentStore — Alerts
# ---------------------------------------------------------------------------


class TestDocumentStoreAlerts:
    def test_save_and_get_alert(self, docstore):
        alert = _alert("BTC", "high")
        docstore.save_alert(alert)
        row = docstore.get_alert(alert.id)
        assert row is not None
        assert row["coin"] == "BTC"
        assert row["severity"] == "high"

    def test_get_alert_not_found(self, docstore):
        assert docstore.get_alert("nonexistent-uuid") is None

    def test_list_alerts_empty(self, docstore):
        assert docstore.list_alerts() == []

    def test_list_alerts_filter_by_coin(self, docstore):
        docstore.save_alert(_alert("BTC"))
        docstore.save_alert(_alert("ETH"))
        rows = docstore.list_alerts(coin="BTC")
        assert len(rows) == 1
        assert rows[0]["coin"] == "BTC"

    def test_list_alerts_filter_by_severity(self, docstore):
        docstore.save_alert(_alert(severity="low"))
        docstore.save_alert(_alert(severity="critical"))
        rows = docstore.list_alerts(severity="critical")
        assert all(r["severity"] == "critical" for r in rows)

    def test_list_alerts_filter_delivered_false(self, docstore):
        a = _alert()
        docstore.save_alert(a)
        rows = docstore.list_alerts(delivered=False)
        assert len(rows) == 1

    def test_update_alert_delivered(self, docstore):
        a = _alert()
        docstore.save_alert(a)
        updated = docstore.update_alert_delivered(a.id)
        assert updated is True
        row = docstore.get_alert(a.id)
        assert bool(row["delivered"]) is True

    def test_update_alert_delivered_unknown(self, docstore):
        assert docstore.update_alert_delivered("ghost-id") is False

    def test_list_alerts_filter_delivered_true(self, docstore):
        a = _alert()
        docstore.save_alert(a)
        docstore.update_alert_delivered(a.id)
        rows = docstore.list_alerts(delivered=True)
        assert len(rows) == 1


# ---------------------------------------------------------------------------
# DocumentStore — Jobs
# ---------------------------------------------------------------------------


class TestDocumentStoreJobs:
    def test_save_and_update_job_completed(self, docstore):
        docstore.save_job("job1", "pipeline")
        docstore.update_job("job1", "completed")
        rows = docstore.list_jobs(status="completed")
        assert any(r["id"] == "job1" for r in rows)

    def test_save_and_update_job_failed(self, docstore):
        docstore.save_job("job2", "daily_brief")
        docstore.update_job("job2", "failed", error="Timeout")
        rows = docstore.get_failed_jobs(hours=24)
        assert any(r["id"] == "job2" for r in rows)

    def test_get_failed_jobs_empty(self, docstore):
        assert docstore.get_failed_jobs() == []

    def test_list_jobs_filter_status(self, docstore):
        docstore.save_job("j1", "pipeline")
        docstore.save_job("j2", "pipeline")
        docstore.update_job("j1", "completed")
        running = docstore.list_jobs(status="running")
        assert any(r["id"] == "j2" for r in running)
        assert not any(r["id"] == "j1" for r in running)


# ---------------------------------------------------------------------------
# SimpleCache
# ---------------------------------------------------------------------------


class TestSimpleCache:
    def test_get_missing_returns_none(self, cache):
        assert cache.get("nonexistent") is None

    def test_set_and_get(self, cache):
        cache.set("k", {"price": 42.0})
        assert cache.get("k") == {"price": 42.0}

    def test_set_overwrite(self, cache):
        cache.set("k", "old")
        cache.set("k", "new")
        assert cache.get("k") == "new"

    def test_delete(self, cache):
        cache.set("k", "value")
        cache.delete("k")
        assert cache.get("k") is None

    def test_delete_nonexistent_is_safe(self, cache):
        cache.delete("ghost")  # should not raise

    def test_exists_true(self, cache):
        cache.set("k", 1)
        assert cache.exists("k") is True

    def test_exists_false(self, cache):
        assert cache.exists("missing") is False

    def test_ttl_expiry(self, cache):
        cache.set("k", "expires", ttl_seconds=1)
        assert cache.get("k") == "expires"
        time.sleep(1.1)
        assert cache.get("k") is None

    def test_clear(self, cache):
        cache.set("a", 1)
        cache.set("b", 2)
        cache.clear()
        assert cache.get("a") is None
        assert cache.get("b") is None

    def test_len(self, cache):
        cache.set("x", 1)
        cache.set("y", 2)
        assert len(cache) == 2

    def test_various_value_types(self, cache):
        cache.set("int", 42)
        cache.set("list", [1, 2, 3])
        cache.set("dict", {"a": "b"})
        assert cache.get("int") == 42
        assert cache.get("list") == [1, 2, 3]
        assert cache.get("dict") == {"a": "b"}
