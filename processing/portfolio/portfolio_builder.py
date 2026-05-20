"""Portfolio builder — risk-based position sizing and portfolio allocation.

All functions are pure and stateless so they can be tested in isolation and
called without any class instantiation.
"""

from __future__ import annotations


def calculate_position_size(
    account_size: float,
    coin_risk_score: float,
    portfolio_risk_tolerance: str = "medium",
    price: float = 0.0,
) -> dict:
    """Calculate position size for a single coin based on risk parameters.

    Risk-based sizing scales position down as coin risk increases.  The
    tolerance tier sets the maximum single-position cap.

    Position limits by tolerance:
    - ``"low"`` → max 10 % of account
    - ``"medium"`` → max 15 % of account
    - ``"high"`` → max 20 % of account

    The actual allocation is reduced proportionally by the coin's risk score
    so that a maximum-risk coin receives half the maximum allocation.

    Args:
        account_size: Total portfolio value in USD.
        coin_risk_score: Normalised risk of this coin (0–1; higher = riskier).
        portfolio_risk_tolerance: Investor risk appetite — ``"low"``,
            ``"medium"``, or ``"high"``.
        price: Current coin price in USD.  Used to compute units; defaults to
            1.0 when not provided so unit math remains valid.

    Returns:
        Dictionary with keys:

        - ``"position_size_usd"`` (float) — dollar value of the position.
        - ``"position_size_pct"`` (float) — allocation as a percentage of
          account (0–100).
        - ``"position_units"`` (float) — number of coins to purchase.
        - ``"entry_price"`` (float) — price used for calculations.
        - ``"exit_targets"`` (list[float]) — three take-profit price levels.
        - ``"stop_loss"`` (float) — suggested stop-loss price.
    """
    risk_score = max(0.0, min(1.0, float(coin_risk_score)))
    account = max(0.0, float(account_size))
    tolerance = portfolio_risk_tolerance.lower() if portfolio_risk_tolerance else "medium"

    max_pct = {"low": 10.0, "medium": 15.0, "high": 20.0}.get(tolerance, 15.0)

    # Scale down for riskier coins: risk=0 → max_pct, risk=1 → max_pct * 0.5
    risk_adjusted_pct = max_pct * (1.0 - risk_score * 0.5)
    position_size_usd = account * risk_adjusted_pct / 100.0

    # Stop loss widens with risk: 5 % (low risk) → 15 % (high risk)
    stop_loss_pct = 0.05 + risk_score * 0.10
    entry_price = float(price) if float(price) > 0 else 1.0
    stop_loss = entry_price * (1.0 - stop_loss_pct)

    # Exit targets scale up with risk (higher risk → higher reward targets)
    target_mult = 1.0 + risk_score * 0.5
    exit_targets = [
        entry_price * (1.0 + 0.10 * target_mult),
        entry_price * (1.0 + 0.20 * target_mult),
        entry_price * (1.0 + 0.30 * target_mult),
    ]

    position_units = position_size_usd / entry_price

    return {
        "position_size_usd": round(position_size_usd, 2),
        "position_size_pct": round(risk_adjusted_pct, 4),
        "position_units": round(position_units, 8),
        "entry_price": round(entry_price, 8),
        "exit_targets": [round(t, 8) for t in exit_targets],
        "stop_loss": round(stop_loss, 8),
    }


def build_portfolio(
    coins: list[dict],
    account_size: float,
    risk_tolerance: str = "medium",
    target_allocation: dict | None = None,
) -> dict:
    """Build an optimal portfolio allocation across a set of coins.

    Coins are prioritised by ascending risk score (safer assets allocated
    first).  Each position is capped so the total never exceeds 95 % of the
    account — the remaining 5 %+ is kept as a cash buffer.

    Args:
        coins: List of coin dicts.  Each should contain at minimum:

            - ``"symbol"`` (str) — ticker (uppercased internally).
            - ``"risk_score"`` (float 0–1) — normalised risk.
            - ``"price"`` (float) — current price in USD.

        account_size: Total portfolio value in USD.
        risk_tolerance: Investor risk appetite — ``"low"``, ``"medium"``,
            or ``"high"``.
        target_allocation: Optional ``{symbol: pct}`` override dict.
            When provided the corresponding coin skips the risk-sizing
            formula and uses the given percentage directly.

    Returns:
        Dictionary with keys:

        - ``"positions"`` (list[dict]) — per-coin allocation details.
        - ``"total_portfolio_risk"`` (float 0–1) — weighted-average risk.
        - ``"diversification_score"`` (float 0–1) — 1 = perfectly diverse.
        - ``"concentration_risk"`` (float 0–1) — top-3 pct normalised.
        - ``"cash_allocation"`` (float) — un-invested percentage.
        - ``"rebalance_needed"`` (bool).
        - ``"rebalance_signals"`` (list[str]) — human-readable actions.
    """
    from processing.portfolio.portfolio_optimizer import (
        assess_concentration_risk,
        calculate_diversification_score,
    )

    account = max(0.0, float(account_size))
    target = target_allocation or {}

    # Sort ascending by risk — safer coins allocated first
    sorted_coins = sorted(coins, key=lambda c: float(c.get("risk_score", 0.5)))

    positions: list[dict] = []
    total_allocated_pct = 0.0
    max_invested = 95.0  # keep ≥ 5 % cash

    for coin in sorted_coins:
        if total_allocated_pct >= max_invested:
            break

        symbol = str(coin.get("symbol", "UNKNOWN")).upper()
        risk_score = float(coin.get("risk_score", 0.5))
        price = float(coin.get("price", 0.0))

        if symbol in target:
            alloc_pct = float(target[symbol])
        else:
            sizing = calculate_position_size(account, risk_score, risk_tolerance, price)
            alloc_pct = sizing["position_size_pct"]

        remaining = max_invested - total_allocated_pct
        alloc_pct = min(alloc_pct, remaining)
        if alloc_pct <= 0:
            break

        sizing = calculate_position_size(account, risk_score, risk_tolerance, price)
        position_size_usd = account * alloc_pct / 100.0

        positions.append(
            {
                "symbol": symbol,
                "allocation_pct": round(alloc_pct, 4),
                "position_size_usd": round(position_size_usd, 2),
                "entry_price": float(price) if price > 0 else 1.0,
                "exit_targets": sizing["exit_targets"],
                "stop_loss": sizing["stop_loss"],
                "risk_score": risk_score,
            }
        )
        total_allocated_pct += alloc_pct

    cash_allocation = round(100.0 - total_allocated_pct, 4)
    positions_dict = {p["symbol"]: p["allocation_pct"] for p in positions}

    diversification_score = calculate_diversification_score(positions_dict)
    concentration = assess_concentration_risk(positions_dict)
    concentration_risk = round(float(concentration.get("top_3_pct", 0.0)) / 100.0, 4)

    total_portfolio_risk = round(
        sum(p["allocation_pct"] / 100.0 * p["risk_score"] for p in positions), 4
    ) if positions else 0.0

    rebalance_signals: list[str] = []
    if cash_allocation > 20.0:
        rebalance_signals.append("Excess cash: consider deploying into low-risk assets")
    if concentration["risk_level"] == "high":
        rebalance_signals.append("High concentration risk: diversify across more assets")
    if diversification_score < 0.4 and len(positions) > 1:
        rebalance_signals.append("Low diversification: add uncorrelated assets")

    return {
        "positions": positions,
        "total_portfolio_risk": total_portfolio_risk,
        "diversification_score": round(diversification_score, 4),
        "concentration_risk": concentration_risk,
        "cash_allocation": cash_allocation,
        "rebalance_needed": len(rebalance_signals) > 0,
        "rebalance_signals": rebalance_signals,
    }
