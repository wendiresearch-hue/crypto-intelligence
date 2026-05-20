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
