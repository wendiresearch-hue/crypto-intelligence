"""Pydantic v2 request and response models for the CryptoMind REST API.

All response models use ``model_config = ConfigDict(from_attributes=True)``
so they can be constructed directly from dataclass instances or ORM row dicts.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Shared / primitives
# ---------------------------------------------------------------------------


class HealthStorageDetail(BaseModel):
    service: str
    healthy: bool
    detail: str = ""


class HealthResponse(BaseModel):
    status: str  # "ok" | "degraded"
    version: str = "0.1.0"
    checks: list[HealthStorageDetail] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Coin / OHLCV
# ---------------------------------------------------------------------------


class OHLCVBar(BaseModel):
    """Single OHLCV candlestick."""

    symbol: str
    open_time: str  # ISO-8601 string
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float = 0.0
    trades: int = 0


class SignalSnapshot(BaseModel):
    """Computed TA signal snapshot stored in the signals table."""

    symbol: str
    timestamp: str
    rsi_14: float = 0.0
    macd: str = "neutral"
    bb_pos: float = 0.5
    vol_zscore: float = 0.0


class CoinAnalysisResponse(BaseModel):
    """Full CoinAnalysis response — returned from live pipeline runs."""

    model_config = ConfigDict(from_attributes=True)

    symbol: str
    timestamp: str
    price_usd: float
    market_cap: float
    # Technical
    rsi_14: float = 0.0
    macd_signal: str = "neutral"
    bb_position: float = 0.5
    volume_zscore: float = 0.0
    # On-chain
    nvt_signal: float = 0.0
    mvrv_zscore: float = 0.0
    active_addresses_7d: int = 0
    whale_accumulation: bool = False
    # Sentiment
    sentiment_composite: float = 0.0
    social_volume_24h: int = 0
    news_sentiment: float = 0.0
    # Fundamental
    github_commits_30d: int = 0
    dev_activity_score: float = 0.0
    tokenomics_score: float = 0.0
    # AI
    research_summary: str = ""
    bull_thesis: str = ""
    bear_thesis: str = ""
    confidence: float = 0.0
    recommendation: str = "hold"
    timeframe: str = "1d"

    @field_validator("timestamp", mode="before")
    @classmethod
    def coerce_timestamp(cls, v: Any) -> str:
        """Accept datetime objects and convert to ISO string."""
        if isinstance(v, datetime):
            return v.isoformat()
        return str(v)


class AnalyzeRequest(BaseModel):
    """Request body for POST /v1/coins/analyze."""

    symbols: list[str] = Field(..., min_length=1, max_length=20)
    timeframe: str = "1h"
    ohlcv_limit: int = Field(default=200, ge=20, le=1000)

    @field_validator("symbols")
    @classmethod
    def uppercase_symbols(cls, v: list[str]) -> list[str]:
        return [s.upper() for s in v]


class CoinSummary(BaseModel):
    """Lightweight coin summary for list responses."""

    symbol: str
    recommendation: str
    confidence: float
    price_usd: float = 0.0
    rsi_14: float = 0.0


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------


class AlertResponse(BaseModel):
    """Alert record returned by GET /v1/alerts endpoints."""

    id: str
    coin: str
    alert_type: str
    severity: str
    trigger_value: float
    threshold: float
    message: str
    ai_context: str = ""
    timestamp: str
    delivered: bool = False

    @field_validator("delivered", mode="before")
    @classmethod
    def coerce_delivered(cls, v: Any) -> bool:
        """SQLite stores booleans as integers."""
        return bool(v)


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


class ReportSummary(BaseModel):
    """Brief report metadata — no content body for list endpoints."""

    id: str
    type: str
    coin: str = ""
    confidence: float = 0.0
    created_at: str


class ReportResponse(ReportSummary):
    """Full report including content body."""

    content: str


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


class JobResponse(BaseModel):
    id: str
    job_type: str
    status: str
    started_at: str
    finished_at: str | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Valuation
# ---------------------------------------------------------------------------


class ValuationResponse(BaseModel):
    """Valuation assessment returned by GET /api/v1/coin/{symbol}/valuation."""

    model_config = ConfigDict(from_attributes=True)

    symbol: str
    price_usd: float
    market_cap: float
    # NVT
    nvt_ratio: float = 0.0
    nvt_assessment: str = "fair"
    # MVRV
    mvrv_ratio: float = 1.0
    mvrv_assessment: str = "fair"
    # P/S
    ps_ratio: float = 0.0
    ps_assessment: str = "fair"
    # Composite
    price_percentile: float = 0.5
    overall_assessment: str = "fair"
    confidence: float = 0.0
    fair_value_range: list[float] = Field(default_factory=lambda: [0.0, 0.0])


# ---------------------------------------------------------------------------
# Narratives
# ---------------------------------------------------------------------------


class NarrativeItem(BaseModel):
    """A single detected market narrative."""

    model_config = ConfigDict(from_attributes=True)

    title: str
    description: str
    trend: str = "neutral"  # "bullish" | "bearish" | "neutral"
    velocity: float = 0.0
    confidence: float = 0.0
    strength: float = 0.0
    related_coins: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    timeline: str = ""
    investment_implication: str = ""
    sentiment_score: float = 0.0


class NarrativesResponse(BaseModel):
    """Response returned by GET /api/v1/narratives."""

    model_config = ConfigDict(from_attributes=True)

    narratives: list[NarrativeItem] = Field(default_factory=list)
    market_sentiment: str = "neutral"  # "bullish" | "bearish" | "neutral"
    dominant_narrative: str = ""
    altseason_probability: float = 0.3
    timestamp: str = ""


# ---------------------------------------------------------------------------
# Risk
# ---------------------------------------------------------------------------


class RiskResponse(BaseModel):
    """Risk assessment returned by GET /api/v1/coin/{symbol}/risk."""

    model_config = ConfigDict(from_attributes=True)

    symbol: str
    # Five risk dimensions (0–1 each)
    technical_risk: float = 0.0
    fundamental_risk: float = 0.0
    market_risk: float = 0.0
    liquidity_risk: float = 0.0
    regulatory_risk: float = 0.0
    # Composite
    overall_risk_score: float = 0.0
    risk_level: str = "medium"  # "low" | "medium" | "high" | "critical"
    risk_factors: list[str] = Field(default_factory=list)
    # Position sizing
    position_size_pct: float = 5.0
    stop_loss_pct: float = 10.0
    take_profit_pct: float = 20.0
    confidence: float = 0.0


# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------


class CoinInput(BaseModel):
    """Single coin entry for portfolio analysis requests."""

    symbol: str
    risk_score: float = Field(default=0.5, ge=0.0, le=1.0)
    price: float = Field(default=0.0, ge=0.0)


class PortfolioAnalyzeRequest(BaseModel):
    """Request body for POST /api/v1/portfolio/analyze."""

    coins: list[CoinInput] = Field(min_length=1)
    account_size: float = Field(gt=0.0)
    risk_tolerance: str = Field(default="medium")
    optimize_for: str = Field(default="balanced")


class RebalanceRequest(BaseModel):
    """Request body for POST /api/v1/portfolio/rebalance."""

    current_portfolio: dict[str, float]
    target_portfolio: dict[str, float]
    threshold_pct: float = Field(default=5.0, ge=0.0, le=50.0)


class PortfolioPositionResponse(BaseModel):
    """A single position within the portfolio response."""

    model_config = ConfigDict(from_attributes=True)

    symbol: str
    allocation_pct: float = 0.0
    position_size_usd: float = 0.0
    entry_price: float = 0.0
    exit_targets: list[float] = Field(default_factory=list)
    stop_loss: float = 0.0
    risk_score: float = 0.0


class PortfolioMetrics(BaseModel):
    """Aggregate metrics for the constructed portfolio."""

    total_portfolio_risk: float = 0.0
    diversification_score: float = 0.0
    concentration_risk: float = 0.0
    cash_allocation: float = 100.0
    rebalance_needed: bool = False


class PortfolioResponse(BaseModel):
    """Response returned by POST /api/v1/portfolio/analyze."""

    model_config = ConfigDict(from_attributes=True)

    positions: list[PortfolioPositionResponse] = Field(default_factory=list)
    portfolio_metrics: PortfolioMetrics = Field(default_factory=PortfolioMetrics)
    rebalance_signals: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class RebalanceSignal(BaseModel):
    """A single rebalancing signal for one coin."""

    symbol: str
    action: str = "hold"  # "buy" | "sell" | "hold"
    current_allocation: float = 0.0
    target_allocation: float = 0.0
    drift_pct: float = 0.0
    recommended_action: str = ""


class RebalanceResponse(BaseModel):
    """Response returned by POST /api/v1/portfolio/rebalance."""

    model_config = ConfigDict(from_attributes=True)

    signals: list[RebalanceSignal] = Field(default_factory=list)
    rebalance_needed: bool = False
    threshold_pct: float = 5.0


# ---------------------------------------------------------------------------
# Macro
# ---------------------------------------------------------------------------


class MacroResponse(BaseModel):
    """Macro assessment returned by GET /api/v1/macro."""

    model_config = ConfigDict(from_attributes=True)

    market_condition: str = "transition"  # "bull" | "bear" | "transition"
    conviction: float = 0.0
    macro_score: float = 0.5
    risk_level: str = "medium"  # "low" | "medium" | "high"
    altseason_probability: float = 0.5
    fed_policy_effect: str = ""
    dxy_impact: dict = Field(default_factory=dict)
    btc_dominance_trend: dict = Field(default_factory=dict)
    tradfi_correlation: dict = Field(default_factory=dict)
    market_cycle: dict = Field(default_factory=dict)
    recommendations: list[str] = Field(default_factory=list)
    data_available: bool = False
    timestamp: str = ""


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class ErrorResponse(BaseModel):
    detail: str
    code: int = 500
