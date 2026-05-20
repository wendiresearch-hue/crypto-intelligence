"""Portfolio rebalancer — drift detection and rebalancing signal generation.

All functions are pure and stateless.
"""

from __future__ import annotations


def generate_rebalance_signals(
    current_portfolio: dict,
    target_portfolio: dict,
    threshold_pct: float = 5.0,
) -> list[dict]:
    """Generate per-coin rebalancing signals based on drift from target.

    A signal is generated for every coin that appears in either the current
    or target portfolio.  Coins that have drifted beyond ``threshold_pct``
    receive an actionable ``"buy"`` or ``"sell"`` signal; others are marked
    ``"hold"``.

    Args:
        current_portfolio: ``{symbol: current_allocation_pct}`` mapping.
        target_portfolio: ``{symbol: target_allocation_pct}`` mapping.
        threshold_pct: Minimum allocation drift (percentage points) before a
            buy/sell signal is issued.

    Returns:
        List of signal dicts, one per symbol, each containing:

        - ``"symbol"`` (str)
        - ``"action"`` — ``"buy"``, ``"sell"``, or ``"hold"``
        - ``"current_allocation"`` (float)
        - ``"target_allocation"`` (float)
        - ``"drift_pct"`` (float) — current minus target (positive = overweight)
        - ``"recommended_action"`` (str) — human-readable instruction
    """
    all_symbols = sorted(set(current_portfolio.keys()) | set(target_portfolio.keys()))
    threshold = float(threshold_pct)
    signals: list[dict] = []

    for symbol in all_symbols:
        current = float(current_portfolio.get(symbol, 0.0))
        target = float(target_portfolio.get(symbol, 0.0))
        drift = current - target

        if abs(drift) >= threshold:
            action = "sell" if drift > 0 else "buy"
        else:
            action = "hold"

        if action == "sell":
            recommended = (
                f"Reduce {symbol} by {abs(drift):.1f} pp "
                f"(current {current:.1f}% → target {target:.1f}%)"
            )
        elif action == "buy":
            recommended = (
                f"Increase {symbol} by {abs(drift):.1f} pp "
                f"(current {current:.1f}% → target {target:.1f}%)"
            )
        else:
            recommended = (
                f"Hold {symbol} — drift {abs(drift):.1f} pp within "
                f"{threshold:.1f} pp threshold"
            )

        signals.append(
            {
                "symbol": symbol,
                "action": action,
                "current_allocation": round(current, 4),
                "target_allocation": round(target, 4),
                "drift_pct": round(drift, 4),
                "recommended_action": recommended,
            }
        )

    return signals


def should_rebalance(
    current_portfolio: dict,
    target_portfolio: dict,
    threshold_pct: float = 5.0,
) -> bool:
    """Return ``True`` if any position has drifted beyond the threshold.

    Args:
        current_portfolio: ``{symbol: current_allocation_pct}`` mapping.
        target_portfolio: ``{symbol: target_allocation_pct}`` mapping.
        threshold_pct: Minimum drift (percentage points) to trigger rebalance.

    Returns:
        ``True`` when at least one position exceeds the drift threshold.
    """
    all_symbols = set(current_portfolio.keys()) | set(target_portfolio.keys())
    threshold = float(threshold_pct)
    for symbol in all_symbols:
        current = float(current_portfolio.get(symbol, 0.0))
        target = float(target_portfolio.get(symbol, 0.0))
        if abs(current - target) >= threshold:
            return True
    return False
