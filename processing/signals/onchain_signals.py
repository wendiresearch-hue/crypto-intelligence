"""On-chain signal computations — NVT, MVRV, SOPR, whale alerts."""

from __future__ import annotations

from typing import Sequence


def nvt_ratio(market_cap: float, transaction_volume_usd: float) -> float:
    """Compute Network Value to Transactions (NVT) ratio.

    NVT > 90  → overvalued (high NVT signal)
    NVT < 28  → undervalued (low NVT signal)

    Args:
        market_cap: Current network market cap in USD.
        transaction_volume_usd: 24-hour on-chain transaction volume in USD.

    Returns:
        NVT ratio, or 0.0 if transaction volume is zero.
    """
    if transaction_volume_usd == 0:
        return 0.0
    return market_cap / transaction_volume_usd


def mvrv_zscore(
    market_values: Sequence[float],
    realized_values: Sequence[float],
) -> float:
    """Compute MVRV Z-score — deviation of MV/RV ratio from its historical mean.

    Z-score > 7  → historically overheated (top territory)
    Z-score < 0  → historically undervalued (bottom territory)

    Args:
        market_values: Historical daily market cap values.
        realized_values: Historical daily realized cap values.

    Returns:
        Current MVRV Z-score.
    """
    import numpy as np

    mvrv = np.array(market_values) / np.array(realized_values)
    mean = float(np.mean(mvrv))
    std = float(np.std(mvrv, ddof=1))
    if std == 0:
        return 0.0
    return float((mvrv[-1] - mean) / std)


def sopr(
    spent_output_values: Sequence[float],
    created_output_values: Sequence[float],
) -> float:
    """Compute Spent Output Profit Ratio (SOPR).

    SOPR > 1  → coins moved at profit (selling pressure)
    SOPR < 1  → coins moved at loss (capitulation)
    SOPR = 1  → breakeven

    Args:
        spent_output_values: Values of outputs at time of spending.
        created_output_values: Values of outputs at time of creation.

    Returns:
        SOPR ratio.
    """
    total_spent = sum(spent_output_values)
    total_created = sum(created_output_values)
    if total_created == 0:
        return 1.0
    return total_spent / total_created


def detect_whale_accumulation(
    wallet_balances: list[dict],
    threshold_usd: float = 1_000_000,
    min_increase_pct: float = 5.0,
) -> bool:
    """Detect whether large wallets are accumulating.

    Args:
        wallet_balances: List of dicts with ``balance_usd`` and
            ``balance_change_7d_pct`` keys.
        threshold_usd: Minimum wallet size to qualify as a whale.
        min_increase_pct: Minimum 7-day balance increase to signal accumulation.

    Returns:
        True if the majority of qualifying whale wallets are accumulating.
    """
    whales = [w for w in wallet_balances if w.get("balance_usd", 0) >= threshold_usd]
    if not whales:
        return False

    accumulating = sum(
        1 for w in whales if w.get("balance_change_7d_pct", 0) >= min_increase_pct
    )
    return accumulating / len(whales) > 0.5
