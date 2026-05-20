"""DuckDB time-series storage for OHLCV data and computed signals.

DuckDB is embedded (no server required) and columnar, making it ideal for
time-series range queries and aggregations over large OHLCV datasets.

Notes:
- DuckDB 1.x uses ``ON CONFLICT DO NOTHING`` not ``INSERT OR IGNORE`` (SQLite syntax).
- Pass ``db_path=':memory:'`` for in-process testing.
- All timestamps stored as TIMESTAMP and returned as ISO-8601 strings.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import get_config
from core.exceptions import StorageError
from core.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

_CREATE_OHLCV = """
CREATE TABLE IF NOT EXISTS ohlcv (
    symbol       VARCHAR      NOT NULL,
    open_time    TIMESTAMP  NOT NULL,
    open         DOUBLE       NOT NULL,
    high         DOUBLE       NOT NULL,
    low          DOUBLE       NOT NULL,
    close        DOUBLE       NOT NULL,
    volume       DOUBLE       NOT NULL,
    quote_volume DOUBLE       DEFAULT 0,
    trades       INTEGER      DEFAULT 0,
    PRIMARY KEY (symbol, open_time)
)
"""

_CREATE_SIGNALS = """
CREATE TABLE IF NOT EXISTS signals (
    symbol     VARCHAR      NOT NULL,
    timestamp  TIMESTAMP  NOT NULL,
    rsi_14     DOUBLE,
    macd       VARCHAR,
    bb_pos     DOUBLE,
    vol_zscore DOUBLE,
    PRIMARY KEY (symbol, timestamp)
)
"""

_OHLCV_COLS = [
    "symbol",
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
]
_SIGNAL_COLS = ["symbol", "timestamp", "rsi_14", "macd", "bb_pos", "vol_zscore"]


class TimeSeriesDB:
    """DuckDB wrapper for OHLCV and computed signal storage."""

    def __init__(self, db_path: str | None = None) -> None:
        cfg = get_config()
        self.db_path = db_path or cfg.storage.duckdb_path
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = None

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def _get_conn(self):
        """Return an open DuckDB connection, creating it on first call."""
        if self._conn is None:
            try:
                import duckdb
            except ImportError as exc:
                raise StorageError(
                    "duckdb not installed — run: pip install duckdb"
                ) from exc
            self._conn = duckdb.connect(self.db_path)
            self._conn.execute(_CREATE_OHLCV)
            self._conn.execute(_CREATE_SIGNALS)
            logger.info("DuckDB connected: %s", self.db_path)
        return self._conn

    def close(self) -> None:
        """Close the DuckDB connection and release resources."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------
    # OHLCV — write
    # ------------------------------------------------------------------

    def insert_ohlcv(self, records: list[dict[str, Any]]) -> int:
        """Insert OHLCV records, silently skipping duplicates.

        Uses ``ON CONFLICT DO NOTHING`` (DuckDB 1.x syntax) to skip
        records whose ``(symbol, open_time)`` primary key already exists.

        Args:
            records: Normalized OHLCV dicts — must contain the required
                     fields: symbol, open_time, open, high, low, close, volume.

        Returns:
            Number of rows passed to the insert (not de-duped count).

        Raises:
            StorageError: On any database error.
        """
        if not records:
            return 0
        conn = self._get_conn()
        try:
            params = [
                (
                    str(r["symbol"]).upper(),
                    _ensure_dt(r["open_time"]),
                    float(r["open"]),
                    float(r["high"]),
                    float(r["low"]),
                    float(r["close"]),
                    float(r["volume"]),
                    float(r.get("quote_volume", 0)),
                    int(r.get("trades", 0)),
                )
                for r in records
            ]
            conn.executemany(
                """
                INSERT INTO ohlcv
                    (symbol, open_time, open, high, low, close, volume, quote_volume, trades)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT DO NOTHING
                """,
                params,
            )
            logger.debug(
                "insert_ohlcv: %d rows submitted for %s",
                len(records),
                records[0].get("symbol", "?"),
            )
            return len(records)
        except Exception as exc:
            raise StorageError(f"insert_ohlcv failed: {exc}") from exc

    # ------------------------------------------------------------------
    # OHLCV — read
    # ------------------------------------------------------------------

    def query_ohlcv(
        self,
        symbol: str,
        limit: int = 200,
        start_time: datetime | str | None = None,
        end_time: datetime | str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch OHLCV records for a symbol, oldest → newest.

        Args:
            symbol: Ticker (e.g. ``"BTC"``).
            limit: Maximum number of rows to return.
            start_time: Optional lower bound (inclusive).
            end_time: Optional upper bound (inclusive).

        Returns:
            List of OHLCV dicts with ISO-8601 ``open_time`` strings.
        """
        conn = self._get_conn()
        sql = "SELECT * FROM ohlcv WHERE symbol = ?"
        params: list[Any] = [symbol.upper()]

        if start_time is not None:
            sql += " AND open_time >= ?"
            params.append(_ensure_dt(start_time))
        if end_time is not None:
            sql += " AND open_time <= ?"
            params.append(_ensure_dt(end_time))

        sql += " ORDER BY open_time DESC LIMIT ?"
        params.append(limit)

        rows = conn.execute(sql, params).fetchall()
        return [dict(zip(_OHLCV_COLS, row)) for row in reversed(rows)]

    def get_latest_price(self, symbol: str) -> float | None:
        """Return the most recent closing price for a symbol.

        Args:
            symbol: Ticker symbol.

        Returns:
            Latest close price, or ``None`` if no data exists.
        """
        conn = self._get_conn()
        row = conn.execute(
            "SELECT close FROM ohlcv WHERE symbol = ? ORDER BY open_time DESC LIMIT 1",
            [symbol.upper()],
        ).fetchone()
        return float(row[0]) if row else None

    def get_symbols(self) -> list[str]:
        """Return all distinct symbols stored in the OHLCV table.

        Returns:
            Sorted list of uppercase ticker symbols.
        """
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT DISTINCT symbol FROM ohlcv ORDER BY symbol"
        ).fetchall()
        return [r[0] for r in rows]

    def count_ohlcv(self, symbol: str) -> int:
        """Return the total number of OHLCV rows for a symbol.

        Args:
            symbol: Ticker symbol.

        Returns:
            Row count (0 if symbol is unknown).
        """
        conn = self._get_conn()
        row = conn.execute(
            "SELECT COUNT(*) FROM ohlcv WHERE symbol = ?",
            [symbol.upper()],
        ).fetchone()
        return int(row[0]) if row else 0

    def delete_before(self, symbol: str, cutoff: datetime | str) -> int:
        """Delete OHLCV rows older than a cutoff timestamp.

        Useful for enforcing data-retention policies.

        Args:
            symbol: Ticker symbol.
            cutoff: Delete rows with ``open_time < cutoff``.

        Returns:
            Number of rows deleted.
        """
        conn = self._get_conn()
        before = self.count_ohlcv(symbol)
        conn.execute(
            "DELETE FROM ohlcv WHERE symbol = ? AND open_time < ?",
            [symbol.upper(), _ensure_dt(cutoff)],
        )
        after = self.count_ohlcv(symbol)
        deleted = before - after
        logger.debug("delete_before: removed %d rows for %s", deleted, symbol)
        return deleted

    # ------------------------------------------------------------------
    # Signals — write / read
    # ------------------------------------------------------------------

    def insert_signals(self, records: list[dict[str, Any]]) -> int:
        """Insert computed signal snapshots, skipping duplicates.

        Args:
            records: Dicts with keys: symbol, timestamp, rsi_14, macd,
                     bb_pos, vol_zscore.

        Returns:
            Number of rows submitted.

        Raises:
            StorageError: On any database error.
        """
        if not records:
            return 0
        conn = self._get_conn()
        try:
            params = [
                (
                    str(r["symbol"]).upper(),
                    _ensure_dt(r["timestamp"]),
                    float(r.get("rsi_14", 0)),
                    str(r.get("macd", "neutral")),
                    float(r.get("bb_pos", 0.5)),
                    float(r.get("vol_zscore", 0)),
                )
                for r in records
            ]
            conn.executemany(
                """
                INSERT INTO signals
                    (symbol, timestamp, rsi_14, macd, bb_pos, vol_zscore)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT DO NOTHING
                """,
                params,
            )
            return len(records)
        except Exception as exc:
            raise StorageError(f"insert_signals failed: {exc}") from exc

    def query_signals(
        self,
        symbol: str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Fetch signal snapshots for a symbol, oldest → newest.

        Args:
            symbol: Ticker symbol.
            limit: Maximum rows to return.

        Returns:
            List of signal dicts.
        """
        conn = self._get_conn()
        rows = conn.execute(
            """SELECT * FROM signals WHERE symbol = ?
               ORDER BY timestamp DESC LIMIT ?""",
            [symbol.upper(), limit],
        ).fetchall()
        return [dict(zip(_SIGNAL_COLS, row)) for row in reversed(rows)]

    # ------------------------------------------------------------------
    # Async interface — thin wrappers using asyncio.to_thread
    # ------------------------------------------------------------------

    async def insert_ohlcv_async(self, records: list[dict[str, Any]]) -> int:
        """Async variant of :meth:`insert_ohlcv`.

        Args:
            records: Normalized OHLCV dicts.

        Returns:
            Number of rows submitted.
        """
        return await asyncio.to_thread(self.insert_ohlcv, records)

    async def query_ohlcv_async(
        self,
        symbol: str,
        limit: int = 200,
        start_time: datetime | str | None = None,
        end_time: datetime | str | None = None,
    ) -> list[dict[str, Any]]:
        """Async variant of :meth:`query_ohlcv`.

        Args:
            symbol: Ticker symbol.
            limit: Maximum rows to return.
            start_time: Optional lower bound.
            end_time: Optional upper bound.

        Returns:
            List of OHLCV dicts.
        """
        return await asyncio.to_thread(
            self.query_ohlcv, symbol, limit, start_time, end_time
        )

    async def get_latest_price_async(self, symbol: str) -> float | None:
        """Async variant of :meth:`get_latest_price`.

        Args:
            symbol: Ticker symbol.

        Returns:
            Latest close price or ``None``.
        """
        return await asyncio.to_thread(self.get_latest_price, symbol)

    async def get_symbols_async(self) -> list[str]:
        """Async variant of :meth:`get_symbols`.

        Returns:
            Sorted list of uppercase ticker symbols.
        """
        return await asyncio.to_thread(self.get_symbols)

    async def insert_signals_async(self, records: list[dict[str, Any]]) -> int:
        """Async variant of :meth:`insert_signals`.

        Args:
            records: Signal dicts.

        Returns:
            Number of rows submitted.
        """
        return await asyncio.to_thread(self.insert_signals, records)

    async def query_signals_async(
        self, symbol: str, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Async variant of :meth:`query_signals`.

        Args:
            symbol: Ticker symbol.
            limit: Maximum rows to return.

        Returns:
            List of signal dicts.
        """
        return await asyncio.to_thread(self.query_signals, symbol, limit)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _ensure_dt(value: Any) -> datetime:
    """Coerce a value to a timezone-aware datetime for DuckDB insertion.

    Accepts: datetime, ISO-8601 string, or Unix seconds float/int.

    Args:
        value: Input timestamp in any supported form.

    Returns:
        UTC-aware :class:`datetime`.

    Raises:
        StorageError: If the value cannot be parsed.
    """
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    raise StorageError(f"Cannot parse timestamp: {value!r}")
