"""Portfolio routes mounted at ``/api/v1``.

Endpoints
---------
POST /api/v1/portfolio/analyze   Build an optimised portfolio.
POST /api/v1/portfolio/rebalance Get rebalancing signals.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from core.logger import get_logger
from output.api.schemas import (
    PortfolioAnalyzeRequest,
    PortfolioMetrics,
    PortfolioPositionResponse,
    PortfolioResponse,
    RebalanceRequest,
    RebalanceResponse,
    RebalanceSignal,
)
from processing.portfolio.portfolio_builder import build_portfolio
from processing.portfolio.rebalancer import generate_rebalance_signals, should_rebalance

router = APIRouter()
logger = get_logger(__name__)

_VALID_TOLERANCES = {"low", "medium", "high"}
_VALID_OPTIMIZE_FOR = {"balanced", "growth", "conservative"}


@router.post("/portfolio/analyze", response_model=PortfolioResponse)
async def analyze_portfolio(request: PortfolioAnalyzeRequest) -> PortfolioResponse:
    """Build an optimised portfolio allocation across a set of coins.

    The ``optimize_for`` field adjusts the effective risk tolerance:

    - ``"conservative"`` → risk tolerance set to ``"low"``.
    - ``"growth"`` → risk tolerance set to ``"high"``.
    - ``"balanced"`` → uses the ``risk_tolerance`` field as-is.

    Request body:
        ``coins``: List of coins with symbol, risk_score, and price.
        ``account_size``: Total portfolio value in USD.
        ``risk_tolerance``: ``"low"``, ``"medium"``, or ``"high"``.
        ``optimize_for``: ``"balanced"``, ``"growth"``, or ``"conservative"``.

    Returns:
        :class:`~output.api.schemas.PortfolioResponse` with positions,
        metrics, rebalance signals, and recommendations.

    Raises:
        422: Invalid ``risk_tolerance`` or ``optimize_for`` value.
        500: Unexpected portfolio construction error.
    """
    tolerance = request.risk_tolerance.lower()
    if tolerance not in _VALID_TOLERANCES:
        raise HTTPException(
            status_code=422,
            detail=f"risk_tolerance must be one of {sorted(_VALID_TOLERANCES)}",
        )

    optimize = request.optimize_for.lower()
    if optimize not in _VALID_OPTIMIZE_FOR:
        raise HTTPException(
            status_code=422,
            detail=f"optimize_for must be one of {sorted(_VALID_OPTIMIZE_FOR)}",
        )

    # Translate optimize_for into effective risk tolerance
    effective_tolerance = {
        "conservative": "low",
        "growth": "high",
        "balanced": tolerance,
    }.get(optimize, tolerance)

    try:
        coins = [c.model_dump() for c in request.coins]
        portfolio = build_portfolio(
            coins=coins,
            account_size=request.account_size,
            risk_tolerance=effective_tolerance,
        )

        positions = [
            PortfolioPositionResponse(
                symbol=p["symbol"],
                allocation_pct=p["allocation_pct"],
                position_size_usd=p["position_size_usd"],
                entry_price=p["entry_price"],
                exit_targets=p["exit_targets"],
                stop_loss=p["stop_loss"],
                risk_score=p["risk_score"],
            )
            for p in portfolio["positions"]
        ]

        metrics = PortfolioMetrics(
            total_portfolio_risk=portfolio["total_portfolio_risk"],
            diversification_score=portfolio["diversification_score"],
            concentration_risk=portfolio["concentration_risk"],
            cash_allocation=portfolio["cash_allocation"],
            rebalance_needed=portfolio["rebalance_needed"],
        )

        recommendations: list[str] = list(portfolio["rebalance_signals"])
        if portfolio["diversification_score"] > 0.7:
            recommendations.append("Portfolio is well diversified")
        if portfolio["total_portfolio_risk"] > 0.7:
            recommendations.append("Overall portfolio risk is elevated — consider reducing position sizes")

        return PortfolioResponse(
            positions=positions,
            portfolio_metrics=metrics,
            rebalance_signals=portfolio["rebalance_signals"],
            recommendations=recommendations,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("POST /api/v1/portfolio/analyze failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/portfolio/rebalance", response_model=RebalanceResponse)
async def get_rebalance_signals(request: RebalanceRequest) -> RebalanceResponse:
    """Generate rebalancing signals based on drift from target allocation.

    For each coin that appears in either the current or target portfolio a
    signal is produced.  Signals with drift below ``threshold_pct`` are
    labelled ``"hold"``; those above are labelled ``"buy"`` or ``"sell"``.

    Request body:
        ``current_portfolio``: ``{symbol: current_pct}`` mapping.
        ``target_portfolio``: ``{symbol: target_pct}`` mapping.
        ``threshold_pct``: Minimum drift to trigger a buy/sell signal.

    Returns:
        :class:`~output.api.schemas.RebalanceResponse` with per-coin signals.

    Raises:
        500: Unexpected rebalancing error.
    """
    try:
        raw_signals = generate_rebalance_signals(
            current_portfolio=request.current_portfolio,
            target_portfolio=request.target_portfolio,
            threshold_pct=request.threshold_pct,
        )
        rebalance = should_rebalance(
            current_portfolio=request.current_portfolio,
            target_portfolio=request.target_portfolio,
            threshold_pct=request.threshold_pct,
        )

        signals = [
            RebalanceSignal(
                symbol=s["symbol"],
                action=s["action"],
                current_allocation=s["current_allocation"],
                target_allocation=s["target_allocation"],
                drift_pct=s["drift_pct"],
                recommended_action=s["recommended_action"],
            )
            for s in raw_signals
        ]

        return RebalanceResponse(
            signals=signals,
            rebalance_needed=rebalance,
            threshold_pct=request.threshold_pct,
        )

    except Exception as exc:
        logger.error("POST /api/v1/portfolio/rebalance failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
