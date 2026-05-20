"""Risk routes mounted at ``/api/v1``.

Endpoints
---------
GET /api/v1/coin/{symbol}/risk   Five-dimension risk assessment for one coin.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from core.logger import get_logger
from output.api.schemas import RiskResponse
from processing.pipeline import Pipeline
from processing.signals.risk_scorer import assess_overall_risk

router = APIRouter()
logger = get_logger(__name__)


@router.get("/coin/{symbol}/risk", response_model=RiskResponse)
async def get_coin_risk(symbol: str) -> RiskResponse:
    """Return a five-dimension risk assessment for a single coin.

    Runs the live processing pipeline to obtain up-to-date market data, then
    computes technical, fundamental, market, liquidity, and regulatory risk
    scores on a 0–1 scale along with position-sizing recommendations.

    Args:
        symbol: Ticker symbol (e.g. ``BTC``, ``eth``).  Case-insensitive.

    Returns:
        :class:`~output.api.schemas.RiskResponse` with all risk fields populated.

    Raises:
        404: No market data available for the given symbol.
        500: Unexpected pipeline or risk-assessment error.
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

        coin_data = {
            "symbol": a.symbol,
            "rsi_14": a.rsi_14,
            "bb_position": a.bb_position,
            "volume_zscore": a.volume_zscore,
            "macd_signal": a.macd_signal,
            "market_cap": a.market_cap,
            "dev_activity_score": a.dev_activity_score,
            "tokenomics_score": a.tokenomics_score,
            "github_commits_30d": a.github_commits_30d,
            "whale_accumulation": a.whale_accumulation,
            "bull_thesis": a.bull_thesis,
            "bear_thesis": a.bear_thesis,
        }

        assessment = assess_overall_risk(coin_data)

        return RiskResponse(
            symbol=a.symbol,
            technical_risk=assessment["technical_risk"],
            fundamental_risk=assessment["fundamental_risk"],
            market_risk=assessment["market_risk"],
            liquidity_risk=assessment["liquidity_risk"],
            regulatory_risk=assessment["regulatory_risk"],
            overall_risk_score=assessment["overall_risk_score"],
            risk_level=assessment["risk_level"],
            risk_factors=assessment["risk_factors"],
            position_size_pct=assessment["position_size_pct"],
            stop_loss_pct=assessment["stop_loss_pct"],
            take_profit_pct=assessment["take_profit_pct"],
            confidence=assessment["confidence"],
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("GET /api/v1/coin/%s/risk failed: %s", sym, exc)
        raise HTTPException(status_code=500, detail=str(exc))
