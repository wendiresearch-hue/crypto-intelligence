"""Coin analysis API routes.

Endpoints
---------
GET  /v1/coins/{symbol}          Live pipeline analysis for a single coin
GET  /v1/coins/{symbol}/history  Historical OHLCV from DuckDB
GET  /v1/coins/{symbol}/signals  Computed TA signals from DuckDB
POST /v1/coins/analyze           Batch analysis for multiple coins
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from core.logger import get_logger
from output.api.schemas import (
    AnalyzeRequest,
    CoinAnalysisResponse,
    CoinSummary,
    OHLCVBar,
    SignalSnapshot,
)
from processing.pipeline import Pipeline
from storage.timeseries_db import TimeSeriesDB

router = APIRouter()
logger = get_logger(__name__)


@router.get("/{symbol}", response_model=CoinAnalysisResponse)
async def get_coin_analysis(symbol: str) -> CoinAnalysisResponse:
    """Run the live processing pipeline for a single coin.

    Args:
        symbol: Ticker (e.g. ``BTC``, ``ETH``).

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
                status_code=404, detail=f"No data available for {symbol.upper()}"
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
        logger.error("GET /coins/%s failed: %s", symbol, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/{symbol}/history", response_model=list[OHLCVBar])
async def get_ohlcv_history(
    symbol: str,
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
) -> list[OHLCVBar]:
    """Return stored OHLCV candles for a symbol from DuckDB.

    Args:
        symbol: Ticker symbol.
        limit: Max candles to return (default 200, max 1000).

    Returns:
        List of :class:`~output.api.schemas.OHLCVBar`, oldest → newest.

    Raises:
        404: No data stored for this symbol.
        500: Storage errors.
    """
    try:
        db = TimeSeriesDB()
        rows = db.query_ohlcv(symbol.upper(), limit=limit)
        db.close()
        if not rows:
            raise HTTPException(
                status_code=404, detail=f"No OHLCV data stored for {symbol.upper()}"
            )
        return [
            OHLCVBar(
                symbol=r["symbol"],
                open_time=str(r["open_time"]),
                open=float(r["open"]),
                high=float(r["high"]),
                low=float(r["low"]),
                close=float(r["close"]),
                volume=float(r["volume"]),
                quote_volume=float(r.get("quote_volume", 0)),
                trades=int(r.get("trades", 0)),
            )
            for r in rows
        ]
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("GET /coins/%s/history failed: %s", symbol, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/{symbol}/signals", response_model=list[SignalSnapshot])
async def get_signals(
    symbol: str,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[SignalSnapshot]:
    """Return stored TA signal snapshots from DuckDB.

    Args:
        symbol: Ticker symbol.
        limit: Max snapshots to return.

    Returns:
        List of :class:`~output.api.schemas.SignalSnapshot`, oldest → newest.

    Raises:
        404: No signals stored.
        500: Storage errors.
    """
    try:
        db = TimeSeriesDB()
        rows = db.query_signals(symbol.upper(), limit=limit)
        db.close()
        if not rows:
            raise HTTPException(
                status_code=404, detail=f"No signals stored for {symbol.upper()}"
            )
        return [
            SignalSnapshot(
                symbol=r["symbol"],
                timestamp=str(r["timestamp"]),
                rsi_14=float(r.get("rsi_14") or 0),
                macd=str(r.get("macd") or "neutral"),
                bb_pos=float(r.get("bb_pos") or 0.5),
                vol_zscore=float(r.get("vol_zscore") or 0),
            )
            for r in rows
        ]
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("GET /coins/%s/signals failed: %s", symbol, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/analyze", response_model=list[CoinSummary])
async def analyze_coins(body: AnalyzeRequest) -> list[CoinSummary]:
    """Run the processing pipeline for multiple coins simultaneously.

    Args:
        body: JSON body with ``symbols`` list (1–20 tickers).

    Returns:
        List of :class:`~output.api.schemas.CoinSummary`.

    Raises:
        422: Invalid request body.
        500: Pipeline errors.
    """
    try:
        pipeline = Pipeline()
        results = await pipeline.run(
            body.symbols, timeframe=body.timeframe, ohlcv_limit=body.ohlcv_limit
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
        logger.error("POST /coins/analyze failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
