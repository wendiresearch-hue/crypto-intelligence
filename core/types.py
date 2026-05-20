"""Shared dataclasses and TypedDicts used across the entire system."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

# ---------------------------------------------------------------------------
# Core market / analysis types
# ---------------------------------------------------------------------------


@dataclass
class CoinAnalysis:
    symbol: str
    timestamp: datetime
    price_usd: float
    market_cap: float

    # Technical
    rsi_14: float = 0.0  # 0-100
    macd_signal: str = "neutral"  # "bullish_cross" | "bearish_cross" | "neutral"
    bb_position: float = 0.5  # 0=lower band, 1=upper band
    volume_zscore: float = 0.0  # standard deviations from mean

    # On-chain
    nvt_signal: float = 0.0  # NVT ratio
    mvrv_zscore: float = 0.0  # Market Value to Realized Value
    active_addresses_7d: int = 0
    whale_accumulation: bool = False

    # Sentiment
    sentiment_composite: float = 0.0  # -1 to +1
    social_volume_24h: int = 0
    news_sentiment: float = 0.0  # -1 to +1

    # Fundamental
    github_commits_30d: int = 0
    dev_activity_score: float = 0.0  # 0-10
    tokenomics_score: float = 0.0  # 0-10

    # AI-generated
    research_summary: str = ""
    bull_thesis: str = ""
    bear_thesis: str = ""
    confidence: float = 0.0  # 0-1
    recommendation: str = "hold"  # "strong_buy"|"buy"|"hold"|"sell"|"strong_sell"
    timeframe: str = "1d"  # "1d"|"1w"|"1m"


@dataclass
class Alert:
    id: str
    coin: str
    alert_type: str  # "price_move"|"whale_tx"|"sentiment_spike"|"pattern_match"
    severity: str  # "low"|"medium"|"high"|"critical"
    trigger_value: float
    threshold: float
    message: str
    ai_context: str
    timestamp: datetime
    delivered: bool = False


@dataclass
class CollectionResult:
    """Standardised envelope returned by every collector."""

    data: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class AgentOutput:
    """Standardised output produced by every intelligence agent."""

    agent_name: str
    timestamp: datetime
    content: dict = field(default_factory=dict)
    confidence: float = 0.0
    sources: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class SignalResult:
    signal: str
    direction: str  # "bullish"|"bearish"|"neutral"
    strength: float  # 0-1
    timeframe: str
    evidence: list[str] = field(default_factory=list)
    timestamp: Optional[datetime] = None


@dataclass
class ValuationAssessment:
    """Result of assess_valuation() — comprehensive crypto asset valuation.

    Attributes:
        nvt_ratio: Network Value to Transactions ratio.
        nvt_assessment: "undervalued" | "fair" | "overvalued"
        mvrv_ratio: Market Value to Realized Value ratio.
        mvrv_assessment: "undervalued" | "fair" | "overvalued"
        ps_ratio: Price-to-Sales ratio (market cap / 24-h volume).
        ps_assessment: "undervalued" | "fair" | "overvalued"
        price_percentile: Position within historical high/low range (0–1).
        overall_assessment: Weighted verdict across all metrics.
        confidence: Data completeness score (0–1).
        fair_value_range: Estimated fair-value price band [low_usd, high_usd].
    """

    nvt_ratio: float = 0.0
    nvt_assessment: str = "fair"
    mvrv_ratio: float = 1.0
    mvrv_assessment: str = "fair"
    ps_ratio: float = 0.0
    ps_assessment: str = "fair"
    price_percentile: float = 0.5
    overall_assessment: str = "fair"
    confidence: float = 0.0
    fair_value_range: list[float] = field(default_factory=lambda: [0.0, 0.0])


@dataclass
class Narrative:
    """A single trending market narrative with scoring metrics.

    Attributes:
        title: Short narrative name (≤ 8 words).
        description: What this narrative is and why it matters.
        trend: Overall directional bias — ``"bullish"``, ``"bearish"``, or ``"neutral"``.
        velocity: How fast the narrative is spreading (0–1).
        confidence: Data-completeness and signal quality score (0–1).
        strength: Overall market impact score (0–1).
        related_coins: Ticker symbols likely to benefit from this narrative.
        sources: Source identifiers used to detect the narrative.
        timeline: Human-readable age string (e.g. ``"3 days"``).
        investment_implication: Practical portfolio implication (1 sentence).
        sentiment_score: Composite sentiment of all sources (−1 to +1).
    """

    title: str
    description: str
    trend: str = "neutral"  # "bullish" | "bearish" | "neutral"
    velocity: float = 0.0
    confidence: float = 0.0
    strength: float = 0.0
    related_coins: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    timeline: str = ""
    investment_implication: str = ""
    sentiment_score: float = 0.0


@dataclass
class NarrativeAnalysis:
    """Aggregated narrative analysis result.

    Attributes:
        narratives: Ordered list of detected narratives (strongest first).
        market_sentiment: Dominant market tone — ``"bullish"``, ``"bearish"``,
            or ``"neutral"``.
        dominant_narrative: Title of the highest-strength narrative.
        altseason_probability: Estimated probability that alt-coins will
            outperform BTC in the near term (0–1).
        timestamp: ISO-8601 UTC string for when the analysis was produced.
    """

    narratives: list[Narrative] = field(default_factory=list)
    market_sentiment: str = "neutral"  # "bullish" | "bearish" | "neutral"
    dominant_narrative: str = ""
    altseason_probability: float = 0.3
    timestamp: str = ""


@dataclass
class RiskAssessment:
    """Result of assess_overall_risk() — five-dimension coin risk evaluation.

    All risk scores are normalised to [0, 1] (0 = minimal, 1 = maximum risk).

    Attributes:
        symbol: Uppercase ticker.
        technical_risk: Risk from RSI extremes, BB position, and volatility.
        fundamental_risk: Risk from developer activity and tokenomics.
        market_risk: Risk from market cap, sentiment, and BTC dominance.
        liquidity_risk: Risk from low volume/market-cap ratio and few exchanges.
        regulatory_risk: Estimated regulatory / compliance risk.
        overall_risk_score: Weighted composite score (0–1).
        risk_level: "low" | "medium" | "high" | "critical"
        risk_factors: List of dominant risk driver descriptions.
        position_size_pct: Recommended portfolio allocation (%).
        stop_loss_pct: Recommended stop-loss distance from entry (%).
        take_profit_pct: Recommended take-profit distance from entry (%).
        confidence: Data completeness score (0–1).
    """

    symbol: str = "UNKNOWN"
    technical_risk: float = 0.0
    fundamental_risk: float = 0.0
    market_risk: float = 0.0
    liquidity_risk: float = 0.0
    regulatory_risk: float = 0.0
    overall_risk_score: float = 0.0
    risk_level: str = "medium"
    risk_factors: list[str] = field(default_factory=list)
    position_size_pct: float = 5.0
    stop_loss_pct: float = 10.0
    take_profit_pct: float = 20.0
    confidence: float = 0.0


@dataclass
class MacroAssessment:
    """Result of assess_macro_context() — comprehensive macro market assessment.

    All numeric scores are normalised to [0, 1] unless stated otherwise.

    Attributes:
        market_condition: Regime label — ``"bull"``, ``"bear"``, or
            ``"transition"``.
        conviction: Confidence in the market condition (0–1).
        dxy_impact: DXY trend and crypto impact dict.
        btc_dominance_trend: BTC dominance direction and altseason probability.
        tradfi_correlation: Correlation of BTC with SPY, DXY, and Gold.
        market_cycle: Wyckoff-phase assessment dict.
        fed_policy_effect: Qualitative Fed-policy string.
        risk_level: ``"low"``, ``"medium"``, or ``"high"``.
        altseason_probability: Probability alts outperform BTC (0–1).
        macro_score: Composite bullishness score (0 = bear, 1 = bull).
        recommendations: Actionable macro portfolio recommendations.
        timestamp: ISO-8601 UTC string for when the assessment was produced.
    """

    market_condition: str = "transition"
    conviction: float = 0.0
    dxy_impact: dict = field(default_factory=dict)
    btc_dominance_trend: dict = field(default_factory=dict)
    tradfi_correlation: dict = field(default_factory=dict)
    market_cycle: dict = field(default_factory=dict)
    fed_policy_effect: str = ""
    risk_level: str = "medium"
    altseason_probability: float = 0.5
    macro_score: float = 0.5
    recommendations: list[str] = field(default_factory=list)
    timestamp: str = ""


@dataclass
class PortfolioPosition:
    """A single position within a constructed portfolio.

    Attributes:
        symbol: Uppercase ticker.
        allocation_pct: Percentage of total portfolio (0–100).
        position_size_usd: Dollar value of this position.
        entry_price: Price used for sizing calculations.
        exit_targets: Three take-profit price levels.
        stop_loss: Suggested stop-loss price.
        risk_score: Normalised risk of this coin (0–1).
    """

    symbol: str
    allocation_pct: float = 0.0
    position_size_usd: float = 0.0
    entry_price: float = 0.0
    exit_targets: list[float] = field(default_factory=list)
    stop_loss: float = 0.0
    risk_score: float = 0.0


@dataclass
class Portfolio:
    """Result of build_portfolio() — full portfolio allocation with metrics.

    Attributes:
        positions: Ordered list of portfolio positions.
        total_portfolio_risk: Weighted-average risk across all positions (0–1).
        diversification_score: HHI-based diversification measure (0–1).
        concentration_risk: Normalised top-3 concentration (0–1).
        cash_allocation: Un-invested percentage of account.
        rebalance_needed: Whether rebalancing is recommended.
        recommendations: Actionable portfolio recommendations.
    """

    positions: list[PortfolioPosition] = field(default_factory=list)
    total_portfolio_risk: float = 0.0
    diversification_score: float = 0.0
    concentration_risk: float = 0.0
    cash_allocation: float = 100.0
    rebalance_needed: bool = False
    recommendations: list[str] = field(default_factory=list)
