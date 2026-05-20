"""Valuation routes mounted at ``/api/v1``.

Endpoints
---------
GET /api/v1/coin/{symbol}/valuation   Comprehensive valuation for one coin.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from core.logger import get_logger
from output.api.schemas import ValuationResponse
from processing.pipeline import Pipeline
from processing.signals.valuation import assess_valuation

router = APIRouter()
logger = get_logger(__name__)


@router.get("/coin/{symbol}/valuation", response_model=ValuationResponse)
async def get_coin_valuation(symbol: str) -> ValuationResponse:
    """Return a comprehensive valuation assessment for a single coin.

    Runs the live processing pipeline to obtain up-to-date market data, then
    computes NVT, MVRV, and P/S ratios alongside a weighted overall verdict.

    When on-chain data (``transaction_volume``, ``realized_cap``) is not
    available through the pipeline, those metrics fall back to sensible
    defaults and the ``confidence`` score is reduced accordingly.

    Args:
        symbol: Ticker symbol (e.g. ``BTC``, ``eth``).  Case-insensitive.

    Returns:
        :class:`~output.api.schemas.ValuationResponse` with all valuation
        fields populated.

    Raises:
        404: No market data available for the given symbol.
        500: Unexpected pipeline or valuation error.
    """
    sym = symbol.upper()
    try:
        pipeline = Pipeline()
        results = await pipeline.run([sym])
        if not results:
            raise HTTPException(
                status_code=404,
                detail=f"No data available for {sym}",
            )

        a = results[0]

        # Derive on-chain inputs from CoinAnalysis where available.
        # nvt_signal stores the NVT ratio; back-calculate transaction volume
        # so assess_valuation() can re-derive it consistently.
        tx_vol = (a.market_cap / a.nvt_signal) if a.nvt_signal > 0 else 0.0

        assessment = assess_valuation(
            market_cap=a.market_cap,
            price=a.price_usd,
            volume_24h=0.0,       # raw 24-h volume not carried by CoinAnalysis
            transaction_volume=tx_vol,
            realized_cap=0.0,     # realized cap requires separate on-chain feed
        )

        return ValuationResponse(
            symbol=a.symbol,
            price_usd=a.price_usd,
            market_cap=a.market_cap,
            nvt_ratio=assessment["nvt_ratio"],
            nvt_assessment=assessment["nvt_assessment"],
            mvrv_ratio=assessment["mvrv_ratio"],
            mvrv_assessment=assessment["mvrv_assessment"],
            ps_ratio=assessment["ps_ratio"],
            ps_assessment=assessment["ps_assessment"],
            price_percentile=assessment["price_percentile"],
            overall_assessment=assessment["overall_assessment"],
            confidence=assessment["confidence"],
            fair_value_range=assessment["fair_value_range"],
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("GET /api/v1/coin/%s/valuation failed: %s", sym, exc)
        raise HTTPException(status_code=500, detail=str(exc))
