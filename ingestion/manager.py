"""Ingestion Manager — parallel orchestration of all data collectors.

Entry point for Layer 1 of the system.  Callers request a ``IngestionBundle``
for one or more coins; the manager fires the appropriate collectors concurrently
and returns a single consolidated result.

Usage::

    manager = IngestionManager()
    bundle = await manager.collect(["BTC", "ETH", "SOL"])
    # bundle.market["BTC"]  → normalized CoinGecko/CMC market data
    # bundle.ohlcv["BTC"]   → list of Binance OHLCV dicts
    # bundle.global_data    → BTC dominance, total market cap, etc.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from core.config import get_config
from core.logger import get_logger
from core.types import CollectionResult
from ingestion import ticker_to_cg_id
from ingestion.market.binance import BinanceCollector
from ingestion.market.coingecko import CoinGeckoCollector
from ingestion.market.coinmarketcap import CoinMarketCapCollector

logger = get_logger(__name__)


@dataclass
class IngestionBundle:
    """Consolidated result from one full ingestion cycle.

    All dicts are keyed by uppercase ticker symbol (e.g. ``"BTC"``).
    """

    symbols: list[str]
    market: dict[str, dict[str, Any]] = field(default_factory=dict)
    ohlcv: dict[str, list[dict]] = field(default_factory=dict)
    ticker_24h: dict[str, dict[str, Any]] = field(default_factory=dict)
    funding_rates: dict[str, list[dict]] = field(default_factory=dict)
    global_data: dict[str, Any] = field(default_factory=dict)
    errors: dict[str, list[str]] = field(default_factory=dict)

    def has_errors(self) -> bool:
        return any(self.errors.values())

    def summary(self) -> str:
        ok = [s for s in self.symbols if s not in self.errors]
        fail = [s for s in self.symbols if s in self.errors]
        return (
            f"IngestionBundle: {len(self.symbols)} symbols "
            f"| ok={ok} | failed={fail}"
        )


class IngestionManager:
    """Coordinates all collectors and returns a consolidated IngestionBundle."""

    def __init__(self) -> None:
        cfg = get_config()
        self.binance = BinanceCollector(cfg)
        self.coingecko = CoinGeckoCollector(cfg)
        self.cmc = CoinMarketCapCollector(cfg)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    async def collect(
        self,
        symbols: list[str],
        timeframe: str = "1h",
        ohlcv_limit: int = 200,
        include_funding: bool = True,
        include_global: bool = True,
    ) -> IngestionBundle:
        """Run all collectors in parallel for a list of coin symbols.

        Args:
            symbols: Ticker symbols (e.g. ``["BTC", "ETH", "SOL"]``).
            timeframe: Kline interval for OHLCV (default ``"1h"``).
            ohlcv_limit: Number of OHLCV candles to fetch.
            include_funding: Whether to fetch futures funding rates.
            include_global: Whether to fetch global market stats.

        Returns:
            :class:`IngestionBundle` with all collected data.
        """
        symbols = [s.upper() for s in symbols]
        bundle = IngestionBundle(symbols=symbols)

        logger.info("IngestionManager: collecting %s", symbols)

        # --- Fire all tasks concurrently ---
        tasks: dict[str, asyncio.Task] = {}

        # CoinGecko market data (one call covers all coins)
        cg_ids = [ticker_to_cg_id(s) for s in symbols]
        tasks["cg_markets"] = asyncio.create_task(self.coingecko.fetch(coin_ids=cg_ids))

        # Global market stats
        if include_global:
            tasks["cg_global"] = asyncio.create_task(self.coingecko.fetch_global())

        # Per-coin tasks
        for sym in symbols:
            tasks[f"ohlcv_{sym}"] = asyncio.create_task(
                self.binance.fetch(
                    symbol=f"{sym}USDT",
                    timeframe=timeframe,
                    limit=ohlcv_limit,
                )
            )
            tasks[f"ticker_{sym}"] = asyncio.create_task(
                self.binance.fetch_24hr_ticker(symbol=f"{sym}USDT")
            )
            if include_funding:
                tasks[f"funding_{sym}"] = asyncio.create_task(
                    self.binance.fetch_funding_rate(symbol=f"{sym}USDT", limit=10)
                )

        # --- Gather results ---
        results = await asyncio.gather(*tasks.values(), return_exceptions=True)
        task_results: dict[str, Any] = dict(zip(tasks.keys(), results))

        # --- Process CoinGecko markets ---
        cg_result = task_results.get("cg_markets")
        if isinstance(cg_result, CollectionResult) and cg_result.data:
            for item in cg_result.data:
                sym = item.get("symbol", "")
                if sym:
                    bundle.market[sym] = item
        elif isinstance(cg_result, Exception):
            logger.error("CoinGecko markets failed: %s", cg_result)

        # --- Process global data ---
        if include_global:
            glob = task_results.get("cg_global")
            if isinstance(glob, CollectionResult) and glob.data:
                bundle.global_data = glob.data[0]

        # --- Process per-coin results ---
        for sym in symbols:
            bundle.errors[sym] = []

            # OHLCV
            ohlcv = task_results.get(f"ohlcv_{sym}")
            if isinstance(ohlcv, CollectionResult):
                if ohlcv.data:
                    bundle.ohlcv[sym] = ohlcv.data
                if ohlcv.errors:
                    bundle.errors[sym].extend(ohlcv.errors)
            elif isinstance(ohlcv, Exception):
                bundle.errors[sym].append(f"OHLCV: {ohlcv}")

            # 24h ticker
            ticker = task_results.get(f"ticker_{sym}")
            if isinstance(ticker, CollectionResult) and ticker.data:
                bundle.ticker_24h[sym] = ticker.data[0]
            elif isinstance(ticker, Exception):
                bundle.errors[sym].append(f"ticker_24h: {ticker}")

            # Funding
            if include_funding:
                funding = task_results.get(f"funding_{sym}")
                if isinstance(funding, CollectionResult) and funding.data:
                    bundle.funding_rates[sym] = funding.data
                elif isinstance(funding, Exception):
                    # Futures symbols may not exist (e.g. some small caps)
                    logger.debug("Funding rate unavailable for %s: %s", sym, funding)

            # Clean empty error lists
            if not bundle.errors[sym]:
                del bundle.errors[sym]

        logger.info("IngestionManager: %s", bundle.summary())
        return bundle

    # ------------------------------------------------------------------
    # Convenience wrappers
    # ------------------------------------------------------------------

    async def collect_market_only(self, symbols: list[str]) -> IngestionBundle:
        """Light-weight collection — prices only, no OHLCV or funding.

        Useful for frequent polling without heavy API load.

        Args:
            symbols: Ticker symbols.

        Returns:
            IngestionBundle with market and global data only.
        """
        return await self.collect(
            symbols,
            include_funding=False,
            ohlcv_limit=0,
        )

    async def collect_single(
        self,
        symbol: str,
        timeframe: str = "4h",
        ohlcv_limit: int = 200,
    ) -> IngestionBundle:
        """Full collection for a single coin — convenience wrapper.

        Args:
            symbol: Ticker symbol.
            timeframe: OHLCV timeframe.
            ohlcv_limit: Number of candles.

        Returns:
            IngestionBundle for the single coin.
        """
        return await self.collect(
            [symbol],
            timeframe=timeframe,
            ohlcv_limit=ohlcv_limit,
        )
