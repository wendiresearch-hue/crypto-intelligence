"""Analysis routes mounted at ``/api/v1``.

Mirrors the ``/v1/coins`` routes but under the ``/api/v1`` prefix, matching
the Phase 5A spec interface.

Endpoints
---------
GET  /api/v1/coin/{symbol}/analysis  Full pipeline analysis for one coin.
POST /api/v1/analysis/batch          Batch analysis for multiple coins.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from core.logger import get_logger
from output.api.schemas import AnalyzeRequest, CoinAnalysisResponse, CoinSummary
from processing.pipeline import Pipeline

router = APIRouter()
logger = get_logger(__name__)


@router.get("/coin/{symbol}/analysis", response_model=CoinAnalysisResponse)
async def get_coin_analysis(symbol: str) -> CoinAnalysisResponse:
    """Run the live processing pipeline for a single coin.

    Args:
        symbol: Ticker symbol (e.g. ``BTC``, ``ETH``).

    Returns:
        Full :class:`~output.api.schemas.CoinAnalysisResponse`.

    Raises:
        404: Pipeline returned no data for the symbol.
        500: Unexpected pipeline errors.
    """
    try:
        pipeline = Pipeline()
        results = await pipeline.run([symbol.upper()])
        if not results:
            raise HTTPException(
                status_code=404,
                detail=f"No data available for {symbol.upper()}",
            )
        a = results[0]
        return CoinAnalysisResponse(
            symbol=a.symbol,
            timestamp=a.timestamp.isoformat(),
            price_usd=a.price_usd,
            market_cap=a.market_cap,
            rsi_14=a.rsi_14,
            macd_signal=a.macd_signal,
            bb_position=a.bb_position,
            volume_zscore=a.volume_zscore,
            nvt_signal=a.nvt_signal,
            mvrv_zscore=a.mvrv_zscore,
            active_addresses_7d=a.active_addresses_7d,
            whale_accumulation=a.whale_accumulation,
            sentiment_composite=a.sentiment_composite,
            social_volume_24h=a.social_volume_24h,
            news_sentiment=a.news_sentiment,
            github_commits_30d=a.github_commits_30d,
            dev_activity_score=a.dev_activity_score,
            tokenomics_score=a.tokenomics_score,
            research_summary=a.research_summary,
            bull_thesis=a.bull_thesis,
            bear_thesis=a.bear_thesis,
            confidence=a.confidence,
            recommendation=a.recommendation,
            timeframe=a.timeframe,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("GET /api/v1/coin/%s/analysis failed: %s", symbol, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/analysis/batch", response_model=list[CoinSummary])
async def batch_analysis(body: AnalyzeRequest) -> list[CoinSummary]:
    """Run the processing pipeline for multiple coins simultaneously.

    Args:
        body: JSON body with ``symbols`` list (1–20 tickers).

    Returns:
        List of :class:`~output.api.schemas.CoinSummary` objects.

    Raises:
        422: Invalid request body (symbols empty or > 20).
        500: Pipeline errors.
    """
    try:
        pipeline = Pipeline()
        results = await pipeline.run(
            body.symbols,
            timeframe=body.timeframe,
            ohlcv_limit=body.ohlcv_limit,
        )
        return [
            CoinSummary(
                symbol=a.symbol,
                recommendation=a.recommendation,
                confidence=a.confidence,
                price_usd=a.price_usd,
                rsi_14=a.rsi_14,
            )
            for a in results
        ]
    except Exception as exc:
        logger.error("POST /api/v1/analysis/batch failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
