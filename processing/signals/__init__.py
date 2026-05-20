"""Processing signals — technical analysis, on-chain, valuation, risk, narrative, and macro metrics."""

from processing.signals.macro_context import (
    assess_macro_context,
    calculate_btc_dominance_trend,
    calculate_correlation_with_tradfi,
    calculate_dxy_impact,
    detect_market_cycle,
    fetch_macro_data,
)
from processing.signals.narrative_scoring import (
    assess_narrative_durability,
    calculate_narrative_strength,
    calculate_narrative_velocity,
    map_narrative_to_coins,
)
from processing.signals.risk_scorer import (
    assess_overall_risk,
    calculate_fundamental_risk,
    calculate_liquidity_risk,
    calculate_market_risk,
    calculate_regulatory_risk,
    calculate_technical_risk,
)
from processing.signals.valuation import (
    assess_valuation,
    calculate_mvrv_ratio,
    calculate_nvt_ratio,
    calculate_ps_ratio,
)

__all__ = [
    # macro
    "assess_macro_context",
    "calculate_btc_dominance_trend",
    "calculate_correlation_with_tradfi",
    "calculate_dxy_impact",
    "detect_market_cycle",
    "fetch_macro_data",
    # narrative
    "assess_narrative_durability",
    "calculate_narrative_strength",
    "calculate_narrative_velocity",
    "map_narrative_to_coins",
    # valuation
    "assess_valuation",
    "calculate_mvrv_ratio",
    "calculate_nvt_ratio",
    "calculate_ps_ratio",
    # risk
    "assess_overall_risk",
    "calculate_fundamental_risk",
    "calculate_liquidity_risk",
    "calculate_market_risk",
    "calculate_regulatory_risk",
    "calculate_technical_risk",
]
