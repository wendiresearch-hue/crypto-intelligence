"""Analysis task — run the processing pipeline and persist computed signals.

Produces CoinAnalysis records (RSI, MACD, BB, sentiment, …) and writes
the TA signal snapshots to DuckDB so the REST API can serve them without
re-running the pipeline on every request.
"""

from __future__ import annotations

from core.logger import get_logger
from orchestration.tasks.base_task import BaseTask, TaskResult
from processing.pipeline import Pipeline
from storage.timeseries_db import TimeSeriesDB

logger = get_logger(__name__)


class AnalysisTask(BaseTask):
    """Runs the ETL pipeline and stores computed signals in DuckDB."""

    async def run(self, symbols: list[str]) -> TaskResult:
        """Execute a full analysis cycle for all symbols.

        Args:
            symbols: Uppercase ticker list.

        Returns:
            :class:`~orchestration.tasks.base_task.TaskResult` with
            ``items_processed`` = number of CoinAnalysis records produced.
        """
        return await self._tracked_run(
            "analysis",
            self._analyse(symbols),
        )

    async def _analyse(self, symbols: list[str]) -> int:
        pipeline = Pipeline()
        analyses = await pipeline.run(symbols)

        if not analyses:
            logger.warning("AnalysisTask: pipeline returned no results")
            return 0

        # Persist TA signal snapshots
        db = TimeSeriesDB()
        try:
            signal_records = [
                {
                    "symbol": a.symbol,
                    "timestamp": a.timestamp,
                    "rsi_14": a.rsi_14,
                    "macd": a.macd_signal,
                    "bb_pos": a.bb_position,
                    "vol_zscore": a.volume_zscore,
                }
                for a in analyses
            ]
            db.insert_signals(signal_records)
            logger.debug(
                "AnalysisTask: stored %d signal snapshots", len(signal_records)
            )
        except Exception as exc:
            logger.warning("AnalysisTask: signal storage failed: %s", exc)
        finally:
            db.close()

        logger.info("AnalysisTask: analysed %d symbols", len(analyses))
        return len(analyses)
