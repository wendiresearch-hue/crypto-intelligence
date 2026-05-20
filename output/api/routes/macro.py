"""Macro routes mounted at ``/api/v1``.

Endpoints
---------
GET /api/v1/macro   Comprehensive macro market assessment.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from core.logger import get_logger
from output.api.schemas import MacroResponse
from processing.signals.macro_context import assess_macro_context, fetch_macro_data

router = APIRouter()
logger = get_logger(__name__)


@router.get("/macro", response_model=MacroResponse)
async def get_macro() -> MacroResponse:
    """Return a comprehensive macro market assessment.

    Fetches live macro data (BTC price, DXY, VIX, SPY via yfinance) and
    computes a 0–1 macro score, market cycle phase, DXY impact, BTC dominance
    trend, and actionable recommendations.

    When yfinance is unavailable the endpoint still returns a valid response
    populated with neutral defaults (``data_available=False``).

    Returns:
        :class:`~output.api.schemas.MacroResponse` with all macro fields.

    Raises:
        500: Unexpected macro assessment error.
    """
    try:
        market_data = fetch_macro_data()
        result = assess_macro_context(market_data)

        return MacroResponse(
            market_condition=str(result.get("market_condition", "transition")),
            conviction=float(result.get("conviction", 0.0)),
            macro_score=float(result.get("macro_score", 0.5)),
            risk_level=str(result.get("risk_level", "medium")),
            altseason_probability=float(result.get("altseason_probability", 0.5)),
            fed_policy_effect=str(result.get("fed_policy_effect", "")),
            dxy_impact=dict(result.get("dxy_impact", {})),
            btc_dominance_trend=dict(result.get("btc_dominance_trend", {})),
            tradfi_correlation=dict(result.get("tradfi_correlation", {})),
            market_cycle=dict(result.get("market_cycle", {})),
            recommendations=list(result.get("recommendations", [])),
            data_available=bool(market_data.get("data_available", False)),
            timestamp=str(result.get("timestamp", "")),
        )

    except Exception as exc:
        logger.error("GET /api/v1/macro failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
