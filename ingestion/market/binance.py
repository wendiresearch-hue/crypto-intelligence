"""Binance collector — OHLCV, order book, funding rates, and 24h ticker.

Public endpoints (klines, depth, ticker) work without credentials.
Private endpoints (account info) require BINANCE_API_KEY + BINANCE_SECRET.

Rate limit: 1200 weight-points per minute.
  - klines:     weight 2
  - depth:      weight 1–50 (depends on limit)
  - 24h ticker: weight 1 (single symbol) / 40 (all symbols)
  - funding:    weight 1
"""

from __future__ import annotations

import hashlib
import hmac
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlencode

import aiohttp

from core.exceptions import APIAuthError, IngestionError, RateLimitError
from core.types import CollectionResult
from ingestion.base import BaseCollector

_BASE_URL = "https://api.binance.com/api/v3"
_FAPI_URL = "https://fapi.binance.com/fapi/v1"  # USD-M Futures
_SAPI_URL = "https://api.binance.com/sapi/v1"  # Savings / wallet

# Binance kline interval strings
VALID_INTERVALS = {
    "1m",
    "3m",
    "5m",
    "15m",
    "30m",
    "1h",
    "2h",
    "4h",
    "6h",
    "8h",
    "12h",
    "1d",
    "3d",
    "1w",
    "1M",
}


class BinanceCollector(BaseCollector):
    """Fetches market data from Binance REST API.

    Rate limit: 1200 weight-points / min (public).
    Sign requests with HMAC-SHA256 for private endpoints.
    """

    _source_key = "binance"

    # ------------------------------------------------------------------
    # Public market data
    # ------------------------------------------------------------------

    async def fetch(
        self,
        symbol: str = "BTCUSDT",
        timeframe: str = "1h",
        limit: int = 200,
        **kwargs: Any,
    ) -> CollectionResult:
        """Fetch OHLCV candlestick data (klines).

        Weight cost: 2 per request.

        Args:
            symbol: Trading pair, e.g. ``"BTCUSDT"``.
            timeframe: Kline interval (``"1m"`` – ``"1M"``).
            limit: Candles to return (1–1000, default 200).

        Returns:
            CollectionResult with list of OHLCV dicts.
        """
        if timeframe not in VALID_INTERVALS:
            return CollectionResult(
                errors=[f"Invalid timeframe '{timeframe}'. Valid: {VALID_INTERVALS}"]
            )
        limit = max(1, min(1000, limit))
        url = f"{_BASE_URL}/klines"
        params: dict[str, str | int] = {
            "symbol": symbol.upper(),
            "interval": timeframe,
            "limit": limit,
        }

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as resp:
                    _raise_for_status(resp.status, "klines")
                    raw: list = await resp.json()
            return [
                {
                    "symbol": symbol.upper(),
                    "open_time": datetime.fromtimestamp(c[0] / 1000, tz=timezone.utc),
                    "open": float(c[1]),
                    "high": float(c[2]),
                    "low": float(c[3]),
                    "close": float(c[4]),
                    "volume": float(c[5]),
                    "close_time": datetime.fromtimestamp(c[6] / 1000, tz=timezone.utc),
                    "quote_volume": float(c[7]),
                    "trades": int(c[8]),
                    "taker_buy_base": float(c[9]),
                    "taker_buy_quote": float(c[10]),
                }
                for c in raw
            ]

        try:
            # weight = 2 for klines
            data = await self._retry(lambda: _get())
            self.logger.info(
                "Binance klines: %d candles %s/%s", len(data), symbol.upper(), timeframe
            )
            return CollectionResult(
                data=data,
                metadata={
                    "symbol": symbol.upper(),
                    "timeframe": timeframe,
                    "limit": limit,
                    "source": "binance",
                },
            )
        except Exception as exc:
            self.logger.error("BinanceCollector.fetch failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    async def fetch_orderbook(
        self,
        symbol: str = "BTCUSDT",
        depth: int = 20,
    ) -> CollectionResult:
        """Fetch top-of-book bid/ask price levels.

        Weight cost: 1 for depth ≤ 100, higher for larger snapshots.

        Args:
            symbol: Trading pair.
            depth: Price levels to return (5/10/20/50/100/500/1000).

        Returns:
            CollectionResult with ``bids``, ``asks``, ``lastUpdateId``.
        """
        valid_depths = {5, 10, 20, 50, 100, 500, 1000}
        if depth not in valid_depths:
            depth = min(valid_depths, key=lambda x: abs(x - depth))

        url = f"{_BASE_URL}/depth"
        params: dict[str, str | int] = {"symbol": symbol.upper(), "limit": depth}

        async def _get() -> dict:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as resp:
                    _raise_for_status(resp.status, "orderbook")
                    return await resp.json()

        try:
            raw = await self._retry(lambda: _get())
            # Enrich raw snapshot with computed mid-price
            bids = [[float(p), float(q)] for p, q in raw.get("bids", [])]
            asks = [[float(p), float(q)] for p, q in raw.get("asks", [])]
            mid = (bids[0][0] + asks[0][0]) / 2 if bids and asks else 0.0
            data = {
                "symbol": symbol.upper(),
                "lastUpdateId": raw.get("lastUpdateId"),
                "bids": bids,
                "asks": asks,
                "mid_price": mid,
                "spread": asks[0][0] - bids[0][0] if bids and asks else 0.0,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
            return CollectionResult(
                data=[data], metadata={"symbol": symbol.upper(), "depth": depth}
            )
        except Exception as exc:
            self.logger.error("BinanceCollector.fetch_orderbook failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    async def fetch_24hr_ticker(self, symbol: str | None = None) -> CollectionResult:
        """Fetch 24-hour rolling-window price statistics.

        Weight: 1 (single symbol) / 40 (all symbols).

        Args:
            symbol: Trading pair. If ``None``, returns data for all pairs.

        Returns:
            CollectionResult with 24h stats dicts.
        """
        url = f"{_BASE_URL}/ticker/24hr"
        params = {"symbol": symbol.upper()} if symbol else {}

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as resp:
                    _raise_for_status(resp.status, "24hr ticker")
                    raw = await resp.json()
            items = raw if isinstance(raw, list) else [raw]
            return [
                {
                    "symbol": item["symbol"],
                    "price_change": float(item["priceChange"]),
                    "price_change_pct": float(item["priceChangePercent"]),
                    "last_price": float(item["lastPrice"]),
                    "volume": float(item["volume"]),
                    "quote_volume": float(item["quoteVolume"]),
                    "high_24h": float(item["highPrice"]),
                    "low_24h": float(item["lowPrice"]),
                    "open_price": float(item["openPrice"]),
                    "trades": int(item["count"]),
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                }
                for item in items
            ]

        try:
            data = await self._retry(lambda: _get())
            self.logger.info("Binance 24hr: %d symbols", len(data))
            return CollectionResult(
                data=data, metadata={"symbol": symbol, "source": "binance"}
            )
        except Exception as exc:
            self.logger.error("BinanceCollector.fetch_24hr_ticker failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    async def fetch_current_price(self, symbol: str = "BTCUSDT") -> CollectionResult:
        """Fetch the latest trade price for a symbol.

        Weight: 1.

        Args:
            symbol: Trading pair.

        Returns:
            CollectionResult with ``{"symbol": ..., "price": float}`` dict.
        """
        url = f"{_BASE_URL}/ticker/price"
        params = {"symbol": symbol.upper()}

        async def _get() -> dict:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as resp:
                    _raise_for_status(resp.status, "ticker/price")
                    raw = await resp.json()
            return {
                "symbol": raw["symbol"],
                "price": float(raw["price"]),
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }

        try:
            data = await self._retry(lambda: _get())
            return CollectionResult(data=[data], metadata={"symbol": symbol.upper()})
        except Exception as exc:
            self.logger.error("BinanceCollector.fetch_current_price failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    # ------------------------------------------------------------------
    # Futures endpoints (funding rates)
    # ------------------------------------------------------------------

    async def fetch_funding_rate(
        self,
        symbol: str = "BTCUSDT",
        limit: int = 100,
    ) -> CollectionResult:
        """Fetch historical funding rates from Binance USD-M Futures.

        Funding rate is charged every 8 hours. Positive rate = longs pay shorts;
        negative rate = shorts pay longs.

        Weight: 1.

        Args:
            symbol: Perpetual futures symbol (e.g. ``"BTCUSDT"``).
            limit: Number of funding records to return (max 1000).

        Returns:
            CollectionResult with funding rate history dicts.
        """
        url = f"{_FAPI_URL}/fundingRate"
        params: dict[str, str | int] = {
            "symbol": symbol.upper(),
            "limit": min(1000, limit),
        }

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as resp:
                    _raise_for_status(resp.status, "fundingRate")
                    raw: list = await resp.json()
            return [
                {
                    "symbol": r["symbol"],
                    "funding_rate": float(r["fundingRate"]),
                    "funding_time": datetime.fromtimestamp(
                        r["fundingTime"] / 1000, tz=timezone.utc
                    ),
                    "mark_price": float(r.get("markPrice", 0)),
                }
                for r in raw
            ]

        try:
            data = await self._retry(lambda: _get())
            if data:
                current_rate = data[-1]["funding_rate"]
                self.logger.info(
                    "Binance funding %s: current=%.4f%%",
                    symbol.upper(),
                    current_rate * 100,
                )
            return CollectionResult(
                data=data,
                metadata={
                    "symbol": symbol.upper(),
                    "current_funding_rate": data[-1]["funding_rate"] if data else None,
                    "source": "binance_futures",
                },
            )
        except Exception as exc:
            self.logger.error("BinanceCollector.fetch_funding_rate failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    async def fetch_open_interest(self, symbol: str = "BTCUSDT") -> CollectionResult:
        """Fetch current open interest for a futures symbol.

        Weight: 1.

        Args:
            symbol: Perpetual futures symbol.

        Returns:
            CollectionResult with open interest dict.
        """
        url = f"{_FAPI_URL}/openInterest"
        params = {"symbol": symbol.upper()}

        async def _get() -> dict:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as resp:
                    _raise_for_status(resp.status, "openInterest")
                    raw = await resp.json()
            return {
                "symbol": raw["symbol"],
                "open_interest": float(raw["openInterest"]),
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }

        try:
            data = await self._retry(lambda: _get())
            return CollectionResult(data=[data], metadata={"symbol": symbol.upper()})
        except Exception as exc:
            self.logger.error("BinanceCollector.fetch_open_interest failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    # ------------------------------------------------------------------
    # Private / signed endpoints
    # ------------------------------------------------------------------

    def _sign(self, params: dict[str, Any]) -> dict[str, Any]:
        """Add timestamp and HMAC-SHA256 signature to a parameter dict.

        Args:
            params: Request parameters to sign.

        Returns:
            Params dict with ``timestamp`` and ``signature`` added.

        Raises:
            APIAuthError: If BINANCE_SECRET is not configured.
        """
        secret = self.config.market.binance_secret
        if not secret:
            raise APIAuthError("BINANCE_SECRET is not configured")
        params["timestamp"] = int(time.time() * 1000)
        query = urlencode(params)
        sig = hmac.new(secret.encode(), query.encode(), hashlib.sha256).hexdigest()
        params["signature"] = sig
        return params

    def _auth_headers(self) -> dict[str, str]:
        api_key = self.config.market.binance_api_key
        if not api_key:
            raise APIAuthError("BINANCE_API_KEY is not configured")
        return {"X-MBX-APIKEY": api_key}

    async def fetch_account_balances(self) -> CollectionResult:
        """Fetch spot account balances (requires API key + secret).

        Returns:
            CollectionResult with non-zero balance dicts.
        """
        url = f"{_BASE_URL}/account"
        params = self._sign({})

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession(headers=self._auth_headers()) as session:
                async with session.get(url, params=params) as resp:
                    _raise_for_status(resp.status, "account")
                    raw = await resp.json()
            return [
                {
                    "asset": b["asset"],
                    "free": float(b["free"]),
                    "locked": float(b["locked"]),
                    "total": float(b["free"]) + float(b["locked"]),
                }
                for b in raw.get("balances", [])
                if float(b["free"]) + float(b["locked"]) > 0
            ]

        try:
            data = await self._retry(lambda: _get())
            self.logger.info("Binance account: %d non-zero balances", len(data))
            return CollectionResult(data=data, metadata={"source": "binance_account"})
        except Exception as exc:
            self.logger.error("BinanceCollector.fetch_account_balances failed: %s", exc)
            return CollectionResult(errors=[str(exc)])


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _raise_for_status(status: int, endpoint: str) -> None:
    """Raise the appropriate exception for non-200 Binance responses.

    Args:
        status: HTTP status code.
        endpoint: Short label for the endpoint (used in error messages).
    """
    if status == 429:
        raise RateLimitError(f"Binance rate limit exceeded on {endpoint}")
    if status == 418:
        raise RateLimitError(f"Binance IP banned (418) on {endpoint}")
    if status in (401, 403):
        raise APIAuthError(f"Binance auth failed on {endpoint} (HTTP {status})")
    if status != 200:
        raise IngestionError(f"Binance {endpoint} returned HTTP {status}")
