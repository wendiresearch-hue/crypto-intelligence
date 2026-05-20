"""Portfolio optimizer — Sharpe-ratio optimization, max-return optimization,
diversification scoring, and concentration risk assessment.

All functions are pure and stateless.
"""

from __future__ import annotations

import math


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std_dev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    variance = sum((v - m) ** 2 for v in values) / len(values)
    return math.sqrt(variance)


def optimize_for_sharpe_ratio(
    coins: list[dict],
    historical_returns: dict,
    account_size: float,
) -> dict:
    """Optimize portfolio allocation to maximise the Sharpe ratio.

    For each coin the Sharpe ratio is computed as::

        sharpe = (mean_daily_return - daily_risk_free) / std_dev_daily_return

    Weights are proportional to positive Sharpe values.  Coins with zero or
    negative Sharpe receive no allocation.  Each position is capped at 20 %.

    Args:
        coins: List of coin dicts, each with at least ``"symbol"`` (str).
        historical_returns: ``{symbol: [daily_return, ...]}`` mapping.
        account_size: Total portfolio value in USD.

    Returns:
        Dictionary with keys:

        - ``"positions"`` (list[dict]) — symbol, allocation_pct, position_size_usd,
          sharpe_ratio.
        - ``"optimization_method"`` (str) — ``"sharpe_ratio"``.
        - ``"expected_sharpe"`` (float) — portfolio-level Sharpe estimate.
        - ``"cash_allocation"`` (float) — un-invested percentage.
    """
    account = max(0.0, float(account_size))
    risk_free_daily = 0.05 / 252  # 5 % annual → daily

    sharpes: dict[str, float] = {}
    for coin in coins:
        symbol = str(coin.get("symbol", "")).upper()
        returns = list(historical_returns.get(symbol, []))
        if len(returns) < 2:
            sharpes[symbol] = 0.0
            continue
        m = _mean(returns)
        sd = _std_dev(returns)
        sharpes[symbol] = (m - risk_free_daily) / sd if sd > 0 else 0.0

    positive = {s: max(0.0, v) for s, v in sharpes.items()}
    total_positive = sum(positive.values())

    n = len(coins)
    if total_positive == 0.0:
        weights = {str(c.get("symbol", "")).upper(): 1.0 / n for c in coins} if n > 0 else {}
    else:
        weights = {s: v / total_positive for s, v in positive.items()}

    positions: list[dict] = []
    for coin in coins:
        symbol = str(coin.get("symbol", "")).upper()
        weight = weights.get(symbol, 0.0)
        alloc_pct = min(weight * 100.0, 20.0)
        positions.append(
            {
                "symbol": symbol,
                "allocation_pct": round(alloc_pct, 4),
                "position_size_usd": round(account * alloc_pct / 100.0, 2),
                "sharpe_ratio": round(sharpes.get(symbol, 0.0), 4),
            }
        )

    total_allocated = sum(p["allocation_pct"] for p in positions)
    portfolio_sharpe = (
        sum(sharpes.values()) / len(sharpes) if sharpes else 0.0
    )

    return {
        "positions": positions,
        "optimization_method": "sharpe_ratio",
        "expected_sharpe": round(portfolio_sharpe, 4),
        "cash_allocation": round(100.0 - total_allocated, 4),
    }


def optimize_for_max_return(
    coins: list[dict],
    expected_returns: dict,
    account_size: float,
    max_risk_pct: float = 0.05,
) -> dict:
    """Maximise expected return within a portfolio risk budget.

    Coins are ordered by expected return (descending) and greedily allocated
    until the risk budget (``max_risk_pct``) is consumed.  Each coin's risk
    contribution is ``risk_score × 0.15`` (since 15 % is the max single
    position).

    Args:
        coins: List of coin dicts with ``"symbol"`` and ``"risk_score"`` keys.
        expected_returns: ``{symbol: expected_return}`` mapping (fraction,
            not %).
        account_size: Total portfolio value in USD.
        max_risk_pct: Maximum portfolio risk budget (0–1).

    Returns:
        Dictionary with keys:

        - ``"positions"`` (list[dict]) — symbol, allocation_pct,
          position_size_usd, expected_return.
        - ``"optimization_method"`` (str) — ``"max_return"``.
        - ``"total_expected_return"`` (float) — weighted expected return.
        - ``"cash_allocation"`` (float) — un-invested percentage.
    """
    account = max(0.0, float(account_size))
    risk_budget = float(max_risk_pct)

    sorted_coins = sorted(
        coins,
        key=lambda c: float(expected_returns.get(str(c.get("symbol", "")).upper(), 0.0)),
        reverse=True,
    )

    positions: list[dict] = []
    risk_used = 0.0
    total_allocated = 0.0

    for coin in sorted_coins:
        symbol = str(coin.get("symbol", "")).upper()
        risk_score = float(coin.get("risk_score", 0.5))
        exp_return = float(expected_returns.get(symbol, 0.0))

        if exp_return <= 0:
            continue

        coin_risk = risk_score * 0.15
        remaining_risk = risk_budget - risk_used

        if remaining_risk <= 0:
            break

        if coin_risk <= remaining_risk:
            alloc_pct = min(15.0, (1.0 - risk_score) * 20.0)
        else:
            alloc_pct = (remaining_risk / coin_risk) * min(15.0, (1.0 - risk_score) * 20.0)

        alloc_pct = min(alloc_pct, 100.0 - total_allocated)
        if alloc_pct <= 0:
            break

        positions.append(
            {
                "symbol": symbol,
                "allocation_pct": round(alloc_pct, 4),
                "position_size_usd": round(account * alloc_pct / 100.0, 2),
                "expected_return": round(exp_return, 4),
            }
        )
        risk_used += coin_risk
        total_allocated += alloc_pct

    total_exp_return = sum(
        p["expected_return"] * p["allocation_pct"] / 100.0 for p in positions
    )

    return {
        "positions": positions,
        "optimization_method": "max_return",
        "total_expected_return": round(total_exp_return, 4),
        "cash_allocation": round(100.0 - total_allocated, 4),
    }


def calculate_diversification_score(positions: dict) -> float:
    """Score portfolio diversification using the Herfindahl-Hirschman Index.

    The HHI measures market concentration; here it measures allocation
    concentration.  The score is the complement of the normalised HHI so
    that 1.0 means perfectly equal-weight and 0.0 means fully concentrated.

    Args:
        positions: ``{symbol: allocation_pct}`` mapping.  Values may be
            percentages or fractions — only their relative magnitudes matter.

    Returns:
        Diversification score in [0, 1].  Returns 0.0 for empty or
        single-asset portfolios.
    """
    if not positions:
        return 0.0
    total = sum(positions.values())
    if total <= 0:
        return 0.0

    weights = [v / total for v in positions.values()]
    n = len(weights)

    hhi = sum(w**2 for w in weights)
    min_hhi = 1.0 / n  # equal-weight lower bound

    if min_hhi >= 1.0:
        return 0.0  # single asset — fully concentrated

    normalised = (hhi - min_hhi) / (1.0 - min_hhi)
    return round(max(0.0, min(1.0, 1.0 - normalised)), 4)


def assess_concentration_risk(positions: dict) -> dict:
    """Assess portfolio concentration risk.

    Evaluates how much of the portfolio is held in the top 3 and top 5
    positions and assigns a risk tier.

    Args:
        positions: ``{symbol: allocation_pct}`` mapping.

    Returns:
        Dictionary with keys:

        - ``"top_3_pct"`` (float) — combined allocation of the 3 largest
          positions.
        - ``"top_5_pct"`` (float) — combined allocation of the 5 largest.
        - ``"risk_level"`` — ``"low"``, ``"medium"``, or ``"high"``.
        - ``"recommendations"`` (list[str]) — human-readable guidance.
    """
    if not positions:
        return {
            "top_3_pct": 0.0,
            "top_5_pct": 0.0,
            "risk_level": "low",
            "recommendations": ["No positions in portfolio"],
        }

    sorted_allocs = sorted(positions.values(), reverse=True)
    top_3 = sum(sorted_allocs[:3])
    top_5 = sum(sorted_allocs[:5])

    if top_3 >= 70.0:
        risk_level = "high"
    elif top_3 >= 50.0:
        risk_level = "medium"
    else:
        risk_level = "low"

    recommendations: list[str] = []
    if risk_level == "high":
        recommendations.append(
            "Top 3 assets represent >70 % of portfolio — reduce concentration"
        )
    if top_5 >= 90.0:
        recommendations.append(
            "Top 5 assets represent >90 % — add more assets for diversification"
        )
    if len(positions) < 3:
        recommendations.append(
            "Portfolio has fewer than 3 assets — consider adding more"
        )
    if not recommendations:
        recommendations.append("Concentration risk is acceptable")

    return {
        "top_3_pct": round(top_3, 4),
        "top_5_pct": round(top_5, 4),
        "risk_level": risk_level,
        "recommendations": recommendations,
    }
