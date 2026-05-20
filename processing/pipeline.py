"""Main ETL pipeline orchestrator — ingestion → normalize → enrich.

The pipeline delegates data collection entirely to IngestionManager so that
rate limiting, error handling, and ticker mapping live in one place.
"""

from __future__ import annotations

from typing import Sequence

from core.logger import get_logger
from core.types import CoinAnalysis
from ingestion.manager import IngestionBundle, IngestionManager
from processing.enricher import build_coin_analysis
from processing.normalizer import normalize_market_data, normalize_ohlcv

logger = get_logger(__name__)


class Pipeline:
    """Orchestrates the full ingest → normalize → enrich ETL cycle."""

    def __init__(self) -> None:
        self._manager = IngestionManager()

    async def run(
        self,
        symbols: Sequence[str],
        timeframe: str = "1h",
        ohlcv_limit: int = 200,
    ) -> list[CoinAnalysis]:
        """Run the full pipeline for a list of coin symbols.

        Delegates collection to :class:`~ingestion.manager.IngestionManager`,
        then normalizes and enriches each coin into a typed
        :class:`~core.types.CoinAnalysis`.

        Args:
            symbols: Ticker symbols (e.g. ``["BTC", "ETH", "SOL"]``).
            timeframe: OHLCV kline interval forwarded to Binance.
            ohlcv_limit: Number of OHLCV candles to request.

        Returns:
            List of enriched :class:`~core.types.CoinAnalysis` records,
            one per symbol that completed without error.
        """
        symbols = [s.upper() for s in symbols]
        logger.info("Pipeline starting for: %s", symbols)

        bundle: IngestionBundle = await self._manager.collect(
            symbols,
            timeframe=timeframe,
            ohlcv_limit=ohlcv_limit,
            include_funding=False,  # not needed for basic TA pipeline
            include_global=True,
        )

        return self._process_bundle(bundle)

    def _process_bundle(self, bundle: IngestionBundle) -> list[CoinAnalysis]:
        """Convert an IngestionBundle into a list of CoinAnalysis records.

        Separated from :meth:`run` so it can be tested synchronously.

        Args:
            bundle: Populated :class:`~ingestion.manager.IngestionBundle`.

        Returns:
            List of enriched :class:`~core.types.CoinAnalysis` records.
        """
        results: list[CoinAnalysis] = []

        for symbol in bundle.symbols:
            try:
                # Market data — already normalized by CoinGeckoCollector
                raw_market = bundle.market.get(symbol, {})
                market_data = (
                    normalize_market_data([raw_market])[0] if raw_market else {}
                )

                # OHLCV — raw from Binance, normalize here
                raw_ohlcv = bundle.ohlcv.get(symbol, [])
                ohlcv_data = normalize_ohlcv(raw_ohlcv) if raw_ohlcv else []

                analysis = build_coin_analysis(
                    symbol=symbol,
                    market_data=market_data,
                    ohlcv_data=ohlcv_data,
                )
                results.append(analysis)
                logger.info(
                    "Pipeline: %s price=$%.2f rsi=%.1f",
                    symbol,
                    analysis.price_usd,
                    analysis.rsi_14,
                )
            except Exception as exc:
                logger.error("Pipeline failed for %s: %s", symbol, exc)

        return results
