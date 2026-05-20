"""Ingestion tasks — collect market, on-chain, and sentiment data.

Three task classes are provided:

- :class:`MarketIngestionTask`    — OHLCV from Binance / CoinGecko (60s)
- :class:`OnchainIngestionTask`   — TVL / DeFi metrics from DeFiLlama (5min)
- :class:`SentimentIngestionTask` — social sentiment from News / Twitter (10min)

All tasks extend :class:`~orchestration.tasks.base_task.BaseTask` so every
execution is recorded in DocumentStore and the scheduler never crashes on failure.
"""

from __future__ import annotations

import asyncio

from core.logger import get_logger
from ingestion.manager import IngestionManager
from orchestration.tasks.base_task import BaseTask, TaskResult
from processing.normalizer import normalize_ohlcv
from storage.timeseries_db import TimeSeriesDB

logger = get_logger(__name__)


class MarketIngestionTask(BaseTask):
    """Fetches market data for a list of symbols and writes to DuckDB."""

    async def run(self, symbols: list[str]) -> TaskResult:
        """Execute a single market ingestion cycle.

        Args:
            symbols: Uppercase ticker list (e.g. ``["BTC", "ETH", "SOL"]``).

        Returns:
            :class:`~orchestration.tasks.base_task.TaskResult` with
            ``items_processed`` = total OHLCV rows written to DuckDB.
        """
        return await self._tracked_run(
            "market_ingestion",
            self._collect(symbols),
        )

    async def _collect(self, symbols: list[str]) -> int:
        manager = IngestionManager()
        bundle = await manager.collect(
            symbols,
            timeframe="1h",
            ohlcv_limit=200,
            include_funding=False,
            include_global=True,
        )

        db = TimeSeriesDB()
        total_written = 0

        try:
            for sym, ohlcv_list in bundle.ohlcv.items():
                if not ohlcv_list:
                    continue
                try:
                    normalized = normalize_ohlcv(ohlcv_list)
                    written = db.insert_ohlcv(normalized)
                    total_written += written
                    logger.debug(
                        "MarketIngestionTask: wrote %d candles for %s", written, sym
                    )
                except Exception as exc:
                    logger.warning(
                        "MarketIngestionTask: failed to write %s OHLCV: %s", sym, exc
                    )
        finally:
            db.close()

        # Log summary
        error_count = len(bundle.errors)
        if error_count:
            logger.warning(
                "MarketIngestionTask: %d symbol(s) had collection errors: %s",
                error_count,
                list(bundle.errors.keys()),
            )
        logger.info(
            "MarketIngestionTask: %d symbols processed, %d candles written",
            len(symbols),
            total_written,
        )
        return total_written


class OnchainIngestionTask(BaseTask):
    """Fetches on-chain / DeFi metrics from DeFiLlama (no API key required).

    Runs every 5 minutes.  Collects global TVL and per-symbol protocol data
    where a matching DeFiLlama slug exists.  Failures per symbol are logged
    and skipped so one bad slug never aborts the whole batch.
    """

    async def run(self, symbols: list[str]) -> TaskResult:
        """Execute one on-chain ingestion cycle.

        Args:
            symbols: Uppercase ticker list.

        Returns:
            :class:`~orchestration.tasks.base_task.TaskResult` with
            ``items_processed`` = total TVL data points collected.
        """
        return await self._tracked_run(
            "onchain_ingestion",
            self._collect(symbols),
        )

    async def _collect(self, symbols: list[str]) -> int:
        from ingestion.onchain.defillama import DefiLlamaCollector

        collector = DefiLlamaCollector()
        total = 0

        # Global TVL snapshot (always attempt)
        try:
            result = await collector.fetch_global_tvl()
            if not result.errors:
                total += len(result.data)
                logger.debug("OnchainIngestionTask: global TVL fetched")
        except Exception as exc:
            logger.warning("OnchainIngestionTask: global TVL failed: %s", exc)

        # Per-symbol protocol data (best-effort slug mapping)
        slug_map: dict[str, str] = {
            "ETH": "ethereum",
            "BNB": "binance",
            "SOL": "solana",
            "AVAX": "avalanche",
            "MATIC": "polygon",
        }
        for sym in symbols:
            slug = slug_map.get(sym.upper(), sym.lower())
            try:
                result = await collector.fetch_protocol(slug)
                if not result.errors:
                    total += len(result.data)
                    logger.debug(
                        "OnchainIngestionTask: %d items for %s (slug=%s)",
                        len(result.data),
                        sym,
                        slug,
                    )
            except Exception as exc:
                logger.debug("OnchainIngestionTask: %s skipped: %s", sym, exc)

        logger.info(
            "OnchainIngestionTask: %d on-chain data points collected for %d symbols",
            total,
            len(symbols),
        )
        return total


class SentimentIngestionTask(BaseTask):
    """Collects social sentiment from NewsAPI and Twitter/X.

    Runs every 10 minutes.  Gracefully skips any source whose API key is not
    configured — the task reports partial results rather than failing.
    """

    async def run(self, symbols: list[str]) -> TaskResult:
        """Execute one sentiment ingestion cycle.

        Args:
            symbols: Uppercase ticker list to search for.

        Returns:
            :class:`~orchestration.tasks.base_task.TaskResult` with
            ``items_processed`` = total sentiment items collected.
        """
        return await self._tracked_run(
            "sentiment_ingestion",
            self._collect(symbols),
        )

    async def _collect(self, symbols: list[str]) -> int:
        from ingestion.sentiment.news import NewsCollector
        from ingestion.sentiment.twitter import TwitterCollector

        total = 0

        for sym in symbols:
            query = f"{sym} cryptocurrency"
            tasks_coros = []

            try:
                news = NewsCollector()
                tasks_coros.append(news.fetch(query=query))
            except Exception as exc:
                logger.debug("SentimentIngestionTask: news init failed: %s", exc)

            try:
                twitter = TwitterCollector()
                tasks_coros.append(twitter.fetch(query=sym))
            except Exception as exc:
                logger.debug("SentimentIngestionTask: twitter init failed: %s", exc)

            if not tasks_coros:
                continue

            results = await asyncio.gather(*tasks_coros, return_exceptions=True)
            for r in results:
                if isinstance(r, Exception):
                    logger.debug("SentimentIngestionTask: source error for %s: %s", sym, r)
                    continue
                if hasattr(r, "data"):
                    total += len(r.data)

        logger.info(
            "SentimentIngestionTask: %d sentiment items for %d symbols",
            total,
            len(symbols),
        )
        return total
