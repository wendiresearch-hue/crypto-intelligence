"""Market ingestion task — collect OHLCV data and persist to DuckDB.

Runs on a 60-second interval.  Fetches live data from Binance and
CoinGecko via IngestionManager, normalises it, and writes to the
TimeSeriesDB.  The global market snapshot (BTC dominance, total MCap)
is also collected so the daily brief always has fresh macro context.
"""

from __future__ import annotations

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
