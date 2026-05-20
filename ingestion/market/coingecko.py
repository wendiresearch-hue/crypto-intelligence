"""CoinGecko collector — prices, market cap, OHLCV history, and trending.

Rate limit: 50 req/min (free Demo tier), 500 req/min (Pro).
All responses are cached for 5 minutes by default via BaseCollector.fetch_cached().
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import aiohttp

from core.exceptions import IngestionError, RateLimitError
from core.types import CollectionResult
from ingestion.base import BaseCollector

_BASE_URL = "https://api.coingecko.com/api/v3"


class CoinGeckoCollector(BaseCollector):
    """Fetches market data from CoinGecko API v3."""

    _source_key = "coingecko"

    def _headers(self) -> dict[str, str]:
        key = self.config.market.coingecko_api_key
        if key:
            return {"x-cg-demo-api-key": key}
        return {}

    # ------------------------------------------------------------------
    # Core price / market data
    # ------------------------------------------------------------------

    async def fetch(
        self,
        coin_ids: list[str] | None = None,
        vs_currency: str = "usd",
        **kwargs: Any,
    ) -> CollectionResult:
        """Fetch current prices and market data for a list of coins.

        Args:
            coin_ids: CoinGecko IDs, e.g. ``["bitcoin", "ethereum"]``.
                      Defaults to ``["bitcoin", "ethereum", "solana"]``.
            vs_currency: Quote currency (default ``"usd"``).

        Returns:
            CollectionResult with market data dicts.
        """
        if not coin_ids:
            coin_ids = ["bitcoin", "ethereum", "solana"]

        url = f"{_BASE_URL}/coins/markets"
        params: dict[str, Any] = {
            "vs_currency": vs_currency,
            "ids": ",".join(coin_ids),
            "order": "market_cap_desc",
            "per_page": len(coin_ids),
            "page": 1,
            "sparkline": False,
            "price_change_percentage": "1h,24h,7d,30d",
            "locale": "en",
        }

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession(headers=self._headers()) as session:
                async with session.get(url, params=params) as resp:
                    _raise_for_status(resp.status)
                    return await resp.json()

        try:
            raw: list[dict] = await self._retry(lambda: _get())
            data = [_normalize_market(r, vs_currency) for r in raw]
            self.logger.info(
                "CoinGecko markets: %d coins fetched (vs %s)", len(data), vs_currency
            )
            return CollectionResult(
                data=data,
                metadata={"vs_currency": vs_currency, "coin_ids": coin_ids},
            )
        except Exception as exc:
            self.logger.error("CoinGeckoCollector.fetch failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    # ------------------------------------------------------------------
    # Historical OHLCV
    # ------------------------------------------------------------------

    async def fetch_ohlcv(
        self,
        coin_id: str = "bitcoin",
        vs_currency: str = "usd",
        days: int = 30,
    ) -> CollectionResult:
        """Fetch OHLCV candlestick data from CoinGecko.

        Granularity is auto-selected by CoinGecko:
        - 1 day:   hourly
        - 2–90 days: daily
        - 91+ days: weekly

        Args:
            coin_id: CoinGecko coin ID (e.g. ``"solana"``).
            vs_currency: Quote currency.
            days: Number of days of history (1–max).

        Returns:
            CollectionResult with list of OHLCV dicts.
        """
        url = f"{_BASE_URL}/coins/{coin_id}/ohlc"
        params: dict[str, str | int] = {"vs_currency": vs_currency, "days": days}

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession(headers=self._headers()) as session:
                async with session.get(url, params=params) as resp:
                    _raise_for_status(resp.status)
                    raw: list[list] = await resp.json()
            return [
                {
                    "coin_id": coin_id,
                    "timestamp": datetime.fromtimestamp(c[0] / 1000, tz=timezone.utc),
                    "open": float(c[1]),
                    "high": float(c[2]),
                    "low": float(c[3]),
                    "close": float(c[4]),
                }
                for c in raw
            ]

        try:
            data = await self._retry(lambda: _get())
            self.logger.info(
                "CoinGecko OHLCV %s/%s: %d candles (%d days)",
                coin_id,
                vs_currency,
                len(data),
                days,
            )
            return CollectionResult(
                data=data,
                metadata={"coin_id": coin_id, "vs_currency": vs_currency, "days": days},
            )
        except Exception as exc:
            self.logger.error("CoinGeckoCollector.fetch_ohlcv failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    async def fetch_market_chart(
        self,
        coin_id: str = "bitcoin",
        vs_currency: str = "usd",
        days: int = 30,
    ) -> CollectionResult:
        """Fetch price, market cap, and volume over time.

        Args:
            coin_id: CoinGecko coin ID.
            vs_currency: Quote currency.
            days: Days of history.

        Returns:
            CollectionResult with ``prices``, ``market_caps``, ``volumes`` lists.
        """
        url = f"{_BASE_URL}/coins/{coin_id}/market_chart"
        params: dict[str, str | int] = {"vs_currency": vs_currency, "days": days}

        async def _get() -> dict:
            async with aiohttp.ClientSession(headers=self._headers()) as session:
                async with session.get(url, params=params) as resp:
                    _raise_for_status(resp.status)
                    return await resp.json()

        try:
            raw = await self._retry(lambda: _get())

            # Convert to timestamped dicts
            def _ts(pairs: list) -> list[dict]:
                return [
                    {
                        "timestamp": datetime.fromtimestamp(
                            p[0] / 1000, tz=timezone.utc
                        ).isoformat(),
                        "value": float(p[1]),
                    }
                    for p in pairs
                ]

            data = {
                "coin_id": coin_id,
                "vs_currency": vs_currency,
                "prices": _ts(raw.get("prices", [])),
                "market_caps": _ts(raw.get("market_caps", [])),
                "volumes": _ts(raw.get("total_volumes", [])),
            }
            self.logger.info(
                "CoinGecko chart %s: %d price points", coin_id, len(data["prices"])
            )
            return CollectionResult(
                data=[data], metadata={"coin_id": coin_id, "days": days}
            )
        except Exception as exc:
            self.logger.error("CoinGeckoCollector.fetch_market_chart failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    # ------------------------------------------------------------------
    # Coin detail & metadata
    # ------------------------------------------------------------------

    async def fetch_coin_detail(self, coin_id: str) -> CollectionResult:
        """Fetch full coin metadata including links, description, and categories.

        Args:
            coin_id: CoinGecko coin ID.

        Returns:
            CollectionResult with coin detail dict.
        """
        url = f"{_BASE_URL}/coins/{coin_id}"
        params = {
            "localization": False,
            "tickers": False,
            "market_data": True,
            "community_data": True,
            "developer_data": True,
        }

        async def _get() -> dict:
            async with aiohttp.ClientSession(headers=self._headers()) as session:
                async with session.get(url, params=params) as resp:
                    _raise_for_status(resp.status)
                    return await resp.json()

        try:
            raw = await self._retry(lambda: _get())
            md = raw.get("market_data", {})
            dd = raw.get("developer_data", {})
            data = {
                "coin_id": coin_id,
                "symbol": raw.get("symbol", "").upper(),
                "name": raw.get("name", ""),
                "categories": raw.get("categories", []),
                "description": (raw.get("description", {}) or {}).get("en", "")[:500],
                "homepage": ((raw.get("links", {}) or {}).get("homepage", []) or [""])[
                    0
                ],
                "github_repo": (
                    (raw.get("links", {}) or {}).get("repos_url", {}).get("github", [])
                    or [""]
                )[0],
                "price_usd": float((md.get("current_price") or {}).get("usd", 0)),
                "market_cap_usd": float((md.get("market_cap") or {}).get("usd", 0)),
                "total_supply": md.get("total_supply"),
                "max_supply": md.get("max_supply"),
                "circulating_supply": md.get("circulating_supply"),
                "github_stars": dd.get("stars", 0),
                "github_forks": dd.get("forks", 0),
                "github_commits_4w": dd.get("commit_count_4_weeks", 0),
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
            return CollectionResult(data=[data], metadata={"coin_id": coin_id})
        except Exception as exc:
            self.logger.error("CoinGeckoCollector.fetch_coin_detail failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    # ------------------------------------------------------------------
    # Trending
    # ------------------------------------------------------------------

    async def fetch_trending(self) -> CollectionResult:
        """Fetch currently trending coins on CoinGecko (top 7).

        Returns:
            CollectionResult with trending coin list.
        """
        url = f"{_BASE_URL}/search/trending"

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession(headers=self._headers()) as session:
                async with session.get(url) as resp:
                    _raise_for_status(resp.status)
                    raw = await resp.json()
            return [
                {
                    "rank": item["item"]["score"],
                    "coin_id": item["item"]["id"],
                    "symbol": item["item"]["symbol"].upper(),
                    "name": item["item"]["name"],
                    "market_cap_rank": item["item"].get("market_cap_rank"),
                    "price_btc": float(item["item"].get("price_btc", 0)),
                }
                for item in raw.get("coins", [])
            ]

        try:
            data = await self._retry(lambda: _get())
            self.logger.info("CoinGecko trending: %d coins", len(data))
            return CollectionResult(
                data=data, metadata={"source": "coingecko_trending"}
            )
        except Exception as exc:
            self.logger.error("CoinGeckoCollector.fetch_trending failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    # ------------------------------------------------------------------
    # Global market overview
    # ------------------------------------------------------------------

    async def fetch_global(self) -> CollectionResult:
        """Fetch global cryptocurrency market stats (BTC dominance, total MCap, etc.).

        Returns:
            CollectionResult with global market data dict.
        """
        url = f"{_BASE_URL}/global"

        async def _get() -> dict:
            async with aiohttp.ClientSession(headers=self._headers()) as session:
                async with session.get(url) as resp:
                    _raise_for_status(resp.status)
                    raw = await resp.json()
            d = raw.get("data", {})
            return {
                "active_cryptocurrencies": d.get("active_cryptocurrencies"),
                "total_market_cap_usd": float(
                    (d.get("total_market_cap") or {}).get("usd", 0)
                ),
                "total_volume_24h_usd": float(
                    (d.get("total_volume") or {}).get("usd", 0)
                ),
                "btc_dominance_pct": float(
                    (d.get("market_cap_percentage") or {}).get("btc", 0)
                ),
                "eth_dominance_pct": float(
                    (d.get("market_cap_percentage") or {}).get("eth", 0)
                ),
                "market_cap_change_24h_pct": float(
                    d.get("market_cap_change_percentage_24h_usd", 0) or 0
                ),
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }

        try:
            data = await self._retry(lambda: _get())
            self.logger.info(
                "CoinGecko global: BTC dominance=%.1f%%",
                data.get("btc_dominance_pct", 0),
            )
            return CollectionResult(
                data=[data], metadata={"source": "coingecko_global"}
            )
        except Exception as exc:
            self.logger.error("CoinGeckoCollector.fetch_global failed: %s", exc)
            return CollectionResult(errors=[str(exc)])


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _raise_for_status(status: int) -> None:
    if status == 429:
        raise RateLimitError("CoinGecko rate limit exceeded (429)")
    if status == 404:
        raise IngestionError("CoinGecko: coin not found (404)")
    if status != 200:
        raise IngestionError(f"CoinGecko returned HTTP {status}")


def _normalize_market(r: dict, vs_currency: str) -> dict:
    """Flatten a raw CoinGecko markets record to a consistent schema."""
    return {
        "coin_id": r.get("id", ""),
        "symbol": str(r.get("symbol", "")).upper(),
        "name": r.get("name", ""),
        "price_usd": float(r.get("current_price", 0) or 0),
        "market_cap": float(r.get("market_cap", 0) or 0),
        "market_cap_rank": r.get("market_cap_rank"),
        "volume_24h": float(r.get("total_volume", 0) or 0),
        "price_change_1h_pct": float(
            r.get("price_change_percentage_1h_in_currency", 0) or 0
        ),
        "price_change_24h_pct": float(r.get("price_change_percentage_24h", 0) or 0),
        "price_change_7d_pct": float(
            r.get("price_change_percentage_7d_in_currency", 0) or 0
        ),
        "price_change_30d_pct": float(
            r.get("price_change_percentage_30d_in_currency", 0) or 0
        ),
        "ath": float(r.get("ath", 0) or 0),
        "ath_change_pct": float(r.get("ath_change_percentage", 0) or 0),
        "circulating_supply": r.get("circulating_supply"),
        "total_supply": r.get("total_supply"),
        "max_supply": r.get("max_supply"),
        "vs_currency": vs_currency,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
