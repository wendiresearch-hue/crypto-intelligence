"""Data normalizer — enforce schema and clean raw ingestion output.

All normalizers are idempotent: passing already-normalized data through a
second time produces the same output.  This avoids silent corruption when
upstream collectors pre-normalize (e.g. CoinGeckoCollector._normalize_market).
"""

from datetime import datetime, timezone
from typing import Any

from core.exceptions import SchemaValidationError
from core.logger import get_logger

logger = get_logger(__name__)

_REQUIRED_OHLCV_FIELDS = {
    "symbol",
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
}


def normalize_ohlcv(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate and normalize OHLCV records.

    Args:
        records: Raw OHLCV dicts from a market collector.

    Returns:
        Cleaned list with consistent types and field names.

    Raises:
        SchemaValidationError: If a required field is missing from any record.
    """
    normalized: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        missing = _REQUIRED_OHLCV_FIELDS - rec.keys()
        if missing:
            raise SchemaValidationError(f"OHLCV record[{i}] missing fields: {missing}")

        normalized.append(
            {
                "symbol": str(rec["symbol"]).upper(),
                "open_time": _to_utc(rec["open_time"]),
                "open": float(rec["open"]),
                "high": float(rec["high"]),
                "low": float(rec["low"]),
                "close": float(rec["close"]),
                "volume": float(rec["volume"]),
                "quote_volume": float(rec.get("quote_volume", 0.0)),
                "trades": int(rec.get("trades", 0)),
            }
        )
    return normalized


def normalize_market_data(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize market data records into a canonical schema.

    Accepts three input shapes:
    - **Pre-normalized** (from CoinGeckoCollector): has ``price_usd`` key.
    - **Raw CoinGecko API**: has ``current_price`` key.
    - **Raw CMC API**: has nested ``quote.USD.price`` key.

    The function is idempotent — re-normalizing already-normalized data is safe.

    Args:
        records: Market data dicts in any of the three shapes above.

    Returns:
        List of dicts with canonical keys:
        ``symbol``, ``name``, ``price_usd``, ``market_cap``,
        ``volume_24h``, ``price_change_24h_pct``, ``circulating_supply``,
        ``fetched_at``.
    """
    normalized: list[dict[str, Any]] = []
    for rec in records:
        # Priority: pre-normalized key → raw CG key → raw CMC nested key → 0
        price_usd = float(
            rec.get("price_usd")  # pre-normalized
            or rec.get("current_price")  # raw CoinGecko
            or (rec.get("quote") or {}).get("USD", {}).get("price", 0)  # raw CMC
            or 0
        )
        # market_cap: CG pre-normalized uses "market_cap"; raw CG also "market_cap"; CMC uses quote.USD.market_cap
        market_cap = float(
            rec.get("market_cap")
            or (rec.get("quote") or {}).get("USD", {}).get("market_cap", 0)
            or 0
        )
        # volume: pre-normalized uses "volume_24h"; raw CG uses "total_volume"; raw CMC uses quote.USD.volume_24h
        volume_24h = float(
            rec.get("volume_24h")
            or rec.get("total_volume")
            or (rec.get("quote") or {}).get("USD", {}).get("volume_24h", 0)
            or 0
        )
        # price_change: pre-normalized uses "price_change_24h_pct"; raw CG uses "price_change_percentage_24h"
        price_change = float(
            rec.get("price_change_24h_pct")
            or rec.get("price_change_percentage_24h")
            or 0
        )
        normalized.append(
            {
                "symbol": str(rec.get("symbol", "")).upper(),
                "name": rec.get("name", ""),
                "price_usd": price_usd,
                "market_cap": market_cap,
                "volume_24h": volume_24h,
                "price_change_24h_pct": price_change,
                "circulating_supply": float(rec.get("circulating_supply", 0) or 0),
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    return normalized


def _to_utc(value: Any) -> str:
    """Convert a datetime or timestamp to ISO-8601 UTC string.

    Args:
        value: A :class:`datetime`, Unix timestamp (int/float), or ISO string.

    Returns:
        ISO-8601 UTC string.
    """
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()
    return str(value)
