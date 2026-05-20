"""Multi-dimensional risk assessment — answers "What are the risks?"

Evaluates four orthogonal risk categories from a :class:`~core.types.CoinAnalysis`
object and combines them into a single 0–10 risk score with a plain-English
assessment suitable for reports and Telegram delivery.

Categories
----------
Technical  — Volatility, support/resistance position, momentum extremes.
Fundamental — Developer activity, tokenomics, on-chain growth trajectory.
Market      — Liquidity depth, whale concentration, network participation.
Black Swan  — Sentiment extremes, news shock exposure, systemic/contagion risk.

Score interpretation
--------------------
0–2   Very Low   — Negligible near-term risk; suitable for long-term hold
2–4   Low        — Modest risk; suitable for medium-to-long-term hold
4–6   Moderate   — Elevated risk; suitable for medium-term hold with sizing discipline
6–8   High       — Significant risk; short-term only or reduce position
8–10  Very High  — Extreme / critical risk — avoid or exit

Typical usage::

    from processing.signals.risk_scorer import RiskScorer
    from core.types import CoinAnalysis

    scorer = RiskScorer()
    result = scorer.compute(analysis)
    print(scorer.format_report(result))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

from core.types import CoinAnalysis

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

RiskLabel = Literal["Very Low", "Low", "Moderate", "High", "Very High"]


def _label(score: float) -> RiskLabel:
    if score < 2:
        return "Very Low"
    if score < 4:
        return "Low"
    if score < 6:
        return "Moderate"
    if score < 8:
        return "High"
    return "Very High"


@dataclass
class RiskCategory:
    """Single risk category score.

    Attributes:
        name: Category name (e.g. ``"Technical"``).
        score: Risk score 0–10 (higher = riskier).
        label: Human-readable risk label.
        factors: Short descriptions of the dominant risk drivers.
    """

    name: str
    score: float
    label: RiskLabel
    factors: list[str] = field(default_factory=list)

    @property
    def score_display(self) -> str:
        """``"6/10"`` style string for reports."""
        return f"{self.score:.1f}/10"


@dataclass
class RiskResult:
    """Aggregated risk assessment for a single coin.

    Attributes:
        symbol: Uppercase ticker.
        timestamp: When the result was produced.
        overall_score: Weighted composite risk score 0–10.
        overall_label: Human-readable overall risk label.
        categories: Individual category evaluations.
        assessment: One-line plain-English recommendation.
    """

    symbol: str
    timestamp: datetime
    overall_score: float
    overall_label: RiskLabel
    categories: list[RiskCategory]
    assessment: str


# ---------------------------------------------------------------------------
# Category weights
# ---------------------------------------------------------------------------

_WEIGHTS = {
    "Technical": 0.25,
    "Fundamental": 0.30,
    "Market": 0.25,
    "Black Swan": 0.20,
}


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------


class RiskScorer:
    """Evaluate multi-dimensional risk from a :class:`~core.types.CoinAnalysis` snapshot.

    All ``score_*`` methods return a :class:`RiskCategory` and can be called
    individually for partial evaluation.  Use :meth:`compute` for the full
    four-category assessment.
    """

    # ------------------------------------------------------------------
    # Technical Risk
    # ------------------------------------------------------------------

    @staticmethod
    def score_technical(
        rsi_14: float,
        bb_position: float,
        volume_zscore: float,
        macd_signal: str,
    ) -> RiskCategory:
        """Assess technical risk from momentum and volatility indicators.

        Args:
            rsi_14: 14-period RSI (0–100).
            bb_position: Bollinger Band position (0=lower, 1=upper).
            volume_zscore: Volume deviation from mean in standard deviations.
            macd_signal: ``"bullish_cross"``, ``"bearish_cross"``, or ``"neutral"``.

        Returns:
            :class:`RiskCategory` for the Technical dimension.
        """
        factors: list[str] = []

        # RSI risk: extremes signal reversal risk
        rsi_distance = abs(rsi_14 - 50)
        if rsi_distance < 15:
            rsi_risk = 2.0
            factors.append("RSI neutral")
        elif rsi_distance < 25:
            rsi_risk = 4.5
            if rsi_14 > 50:
                factors.append("RSI approaching overbought")
            else:
                factors.append("RSI approaching oversold")
        elif rsi_distance < 35:
            rsi_risk = 7.0
            if rsi_14 > 70:
                factors.append("RSI overbought")
            else:
                factors.append("RSI oversold")
        else:
            rsi_risk = 9.0
            if rsi_14 > 80:
                factors.append("RSI extreme overbought")
            else:
                factors.append("RSI extreme oversold — capitulation risk")

        # BB position risk: near the bands signals stretched moves
        if 0.25 <= bb_position <= 0.75:
            bb_risk = 1.5
            factors.append("solid support/resistance structure")
        elif 0.1 <= bb_position < 0.25 or 0.75 < bb_position <= 0.9:
            bb_risk = 4.0
            if bb_position > 0.75:
                factors.append("approaching upper Bollinger Band")
            else:
                factors.append("approaching lower Bollinger Band")
        else:
            bb_risk = 8.0
            if bb_position > 0.9:
                factors.append("outside upper Bollinger Band — breakout or reversal")
            else:
                factors.append("outside lower Bollinger Band — breakdown risk")

        # Volume risk: abnormal volume signals uncertainty
        abs_z = abs(volume_zscore)
        if abs_z < 1.0:
            vol_risk = 1.0
            factors.append("normal volume")
        elif abs_z < 2.0:
            vol_risk = 4.0
            factors.append("elevated volume — watch for trend confirmation")
        elif abs_z < 3.0:
            vol_risk = 7.0
            factors.append("high volume spike — reversal risk")
        else:
            vol_risk = 9.0
            factors.append("extreme volume — high volatility expected")

        # MACD risk
        macd_risk = {"bullish_cross": 1.5, "neutral": 3.0, "bearish_cross": 6.0}.get(
            macd_signal, 3.0
        )
        if macd_signal == "bearish_cross":
            factors.append("bearish MACD crossover")
        elif macd_signal == "bullish_cross":
            factors.append("bullish MACD momentum")

        score = round(
            rsi_risk * 0.30 + bb_risk * 0.30 + vol_risk * 0.25 + macd_risk * 0.15,
            1,
        )
        score = min(10.0, max(0.0, score))
        return RiskCategory(
            name="Technical", score=score, label=_label(score), factors=factors
        )

    # ------------------------------------------------------------------
    # Fundamental Risk
    # ------------------------------------------------------------------

    @staticmethod
    def score_fundamental(
        dev_activity_score: float,
        tokenomics_score: float,
        github_commits_30d: int,
    ) -> RiskCategory:
        """Assess fundamental risk from developer and tokenomics data.

        Args:
            dev_activity_score: Developer activity 0–10 (higher = more active).
            tokenomics_score: Tokenomics quality 0–10 (higher = better).
            github_commits_30d: GitHub commits in the last 30 days.

        Returns:
            :class:`RiskCategory` for the Fundamental dimension.
        """
        factors: list[str] = []

        # Dev activity: low activity = abandonment risk
        dev_risk = round(10.0 - min(10.0, max(0.0, dev_activity_score)), 1)
        if dev_activity_score >= 7:
            factors.append("active development team")
        elif dev_activity_score >= 4:
            factors.append("moderate dev activity")
        else:
            factors.append("low dev activity — abandonment risk")

        # Tokenomics: poor tokenomics = inflation / dump risk
        tok_risk = round(10.0 - min(10.0, max(0.0, tokenomics_score)), 1)
        if tokenomics_score >= 7:
            factors.append("strong tokenomics")
        elif tokenomics_score >= 4:
            factors.append("moderate tokenomics")
        else:
            factors.append("poor tokenomics — unlock / inflation risk")

        # GitHub commits: commit frequency as a health proxy
        if github_commits_30d >= 100:
            commits_risk = 1.0
            factors.append("high GitHub commit frequency")
        elif github_commits_30d >= 30:
            commits_risk = 3.0
        elif github_commits_30d >= 10:
            commits_risk = 5.5
            factors.append("low commit frequency")
        elif github_commits_30d > 0:
            commits_risk = 8.0
            factors.append("very low commit frequency — stagnant codebase")
        else:
            commits_risk = 6.0  # unknown, not necessarily zero
            factors.append("GitHub activity unknown")

        score = round(dev_risk * 0.40 + tok_risk * 0.35 + commits_risk * 0.25, 1)
        score = min(10.0, max(0.0, score))
        return RiskCategory(
            name="Fundamental", score=score, label=_label(score), factors=factors
        )

    # ------------------------------------------------------------------
    # Market Risk
    # ------------------------------------------------------------------

    @staticmethod
    def score_market(
        market_cap: float,
        whale_accumulation: bool,
        active_addresses_7d: int,
    ) -> RiskCategory:
        """Assess market structure risk from liquidity and concentration data.

        Args:
            market_cap: Current market cap in USD.
            whale_accumulation: True if whale wallets are accumulating.
            active_addresses_7d: Unique active on-chain addresses over 7 days.

        Returns:
            :class:`RiskCategory` for the Market dimension.
        """
        factors: list[str] = []

        # Market cap: smaller cap = higher liquidity risk
        if market_cap >= 100e9:
            cap_risk = 1.5
            factors.append("large cap — high liquidity")
        elif market_cap >= 10e9:
            cap_risk = 3.5
            factors.append("mid cap — adequate liquidity")
        elif market_cap >= 1e9:
            cap_risk = 6.0
            factors.append("small cap — liquidity risk on exits")
        elif market_cap > 0:
            cap_risk = 8.5
            factors.append("micro cap — extreme liquidity risk")
        else:
            cap_risk = 5.0
            factors.append("market cap unknown")

        # Whale concentration: heavy accumulation = two-edged sword
        if whale_accumulation:
            whale_risk = 5.5
            factors.append("whale-heavy — exit risk if whales rotate")
        else:
            whale_risk = 3.0

        # Active addresses: network participation proxy
        if active_addresses_7d >= 500_000:
            addr_risk = 1.5
            factors.append("strong network participation")
        elif active_addresses_7d >= 100_000:
            addr_risk = 3.0
        elif active_addresses_7d >= 10_000:
            addr_risk = 5.5
            factors.append("declining network participation")
        elif active_addresses_7d > 0:
            addr_risk = 8.0
            factors.append("very low network activity")
        else:
            addr_risk = 4.5  # no data available

        score = round(cap_risk * 0.45 + whale_risk * 0.20 + addr_risk * 0.35, 1)
        score = min(10.0, max(0.0, score))
        return RiskCategory(
            name="Market", score=score, label=_label(score), factors=factors
        )

    # ------------------------------------------------------------------
    # Black Swan Risk
    # ------------------------------------------------------------------

    @staticmethod
    def score_black_swan(
        sentiment_composite: float,
        news_sentiment: float,
        social_volume_24h: int = 0,
    ) -> RiskCategory:
        """Assess systemic and sentiment-driven tail risk.

        Args:
            sentiment_composite: Composite sentiment -1 (very negative) to +1 (very positive).
            news_sentiment: News-specific sentiment -1 to +1.
            social_volume_24h: Social post count in last 24h (spike = risk indicator).

        Returns:
            :class:`RiskCategory` for the Black Swan dimension.
        """
        factors: list[str] = []

        # Sentiment: extreme fear = capitulation, extreme greed = bubble
        def _sent_risk(val: float, label: str) -> float:
            if val >= 0.5:
                return 2.0  # very positive → low risk
            if val >= 0.2:
                return 3.5
            if val >= -0.2:
                return 5.0  # neutral → moderate baseline
            if val >= -0.5:
                return 7.0
            return 9.0  # very negative → fear / panic

        sent_risk = _sent_risk(sentiment_composite, "social")
        news_risk = _sent_risk(news_sentiment, "news")

        if sentiment_composite < -0.5:
            factors.append("extreme fear — contagion / panic risk")
        elif sentiment_composite < -0.2:
            factors.append("negative sentiment")
        elif sentiment_composite > 0.5:
            factors.append("euphoric sentiment — correction risk")
        else:
            factors.append("neutral market sentiment")

        if news_sentiment < -0.3:
            factors.append("negative news flow")
        elif news_sentiment > 0.3:
            factors.append("positive news catalyst")

        # Social volume spike: sudden viral events can precede dumps
        if social_volume_24h >= 100_000:
            social_risk = 6.5
            factors.append("viral social volume — FOMO / FUD spike")
        elif social_volume_24h >= 10_000:
            social_risk = 4.0
        else:
            social_risk = 3.0

        # Systemic base risk: regulatory + smart-contract + macro
        # Kept at a conservative baseline — no data to quantify precisely
        systemic_risk = 5.0
        factors.append("baseline regulatory & systemic risk")

        score = round(
            sent_risk * 0.30
            + news_risk * 0.25
            + social_risk * 0.15
            + systemic_risk * 0.30,
            1,
        )
        score = min(10.0, max(0.0, score))
        return RiskCategory(
            name="Black Swan", score=score, label=_label(score), factors=factors
        )

    # ------------------------------------------------------------------
    # Aggregate compute
    # ------------------------------------------------------------------

    def compute(self, analysis: CoinAnalysis) -> RiskResult:
        """Compute all four risk categories and return the aggregate result.

        Args:
            analysis: :class:`~core.types.CoinAnalysis` snapshot.  All fields
                      default to ``0`` / ``False`` so partial data is handled
                      gracefully.

        Returns:
            :class:`RiskResult` with per-category scores and a final verdict.
        """
        categories = [
            self.score_technical(
                rsi_14=analysis.rsi_14,
                bb_position=analysis.bb_position,
                volume_zscore=analysis.volume_zscore,
                macd_signal=analysis.macd_signal,
            ),
            self.score_fundamental(
                dev_activity_score=analysis.dev_activity_score,
                tokenomics_score=analysis.tokenomics_score,
                github_commits_30d=analysis.github_commits_30d,
            ),
            self.score_market(
                market_cap=analysis.market_cap,
                whale_accumulation=analysis.whale_accumulation,
                active_addresses_7d=analysis.active_addresses_7d,
            ),
            self.score_black_swan(
                sentiment_composite=analysis.sentiment_composite,
                news_sentiment=analysis.news_sentiment,
                social_volume_24h=analysis.social_volume_24h,
            ),
        ]

        overall = round(
            sum(_WEIGHTS[c.name] * c.score for c in categories),
            1,
        )

        label = _label(overall)

        assessment_map = {
            "Very Low": "Suitable for long-term hold — risk is minimal",
            "Low": "Suitable for medium-to-long-term hold",
            "Moderate": "Suitable for medium-term hold with position sizing discipline",
            "High": "High risk — short-term only or reduce position",
            "Very High": "Extreme risk — avoid or exit position",
        }
        assessment = assessment_map[label]

        return RiskResult(
            symbol=analysis.symbol.upper(),
            timestamp=datetime.now(timezone.utc),
            overall_score=overall,
            overall_label=label,
            categories=categories,
            assessment=assessment,
        )

    # ------------------------------------------------------------------
    # Formatter
    # ------------------------------------------------------------------

    @staticmethod
    def format_report(result: RiskResult) -> str:
        """Format a :class:`RiskResult` as a human-readable report.

        Produces output matching the style::

            ETH Risk Score: 5.5/10 (Moderate)
            - Technical: 4.0/10 (solid support, low volatility)
            - Fundamental: 5.0/10 (strong team, regulatory clarity)
            - Market: 6.0/10 (highly liquid, but whale-heavy)
            - Black Swan: 7.0/10 (regulatory risk, baseline systemic risk)

            Assessment: Suitable for medium-term hold

        Args:
            result: Aggregated risk result from :meth:`compute`.

        Returns:
            Formatted multi-line string ready for display or Telegram delivery.
        """
        lines = [
            f"{result.symbol} Risk Score: {result.overall_score}/10 ({result.overall_label})"
        ]
        for cat in result.categories:
            factor_str = ", ".join(cat.factors[:3]) if cat.factors else cat.label
            lines.append(f"  - {cat.name}: {cat.score}/10 ({factor_str})")

        lines.append("")
        lines.append(f"Assessment: {result.assessment}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Phase-7 functional API  (0–1 scale, stateless pure functions)
#
# These mirror the RiskScorer internals but normalise to [0, 1] and accept
# plain scalars/strings so they can be called without a CoinAnalysis object.
#
# risk_level uses a 4-tier system:
#   0.00–0.25 → "low"
#   0.25–0.50 → "medium"
#   0.50–0.75 → "high"
#   0.75–1.00 → "critical"
# ---------------------------------------------------------------------------

# Known coins with elevated regulatory scrutiny
_HIGH_REGULATORY_SYMBOLS = frozenset({"XRP", "XMR", "USDT", "BUSD", "USDC", "BNB"})


def _clamp(value: float) -> float:
    """Clamp value to [0, 1]."""
    return min(1.0, max(0.0, value))


def _risk_level_label(score: float) -> str:
    """Map a 0–1 risk score to a 4-tier risk level string."""
    if score < 0.25:
        return "low"
    if score < 0.50:
        return "medium"
    if score < 0.75:
        return "high"
    return "critical"


def calculate_technical_risk(
    rsi: float,
    bb_position: float,
    volatility: float,
    price_trend: str = "neutral",
) -> float:
    """Compute technical risk score on a 0–1 scale.

    High volatility, extreme RSI, and downtrend all increase risk.

    Args:
        rsi: 14-period RSI (0–100).
        bb_position: Bollinger Band position (0 = lower band, 1 = upper band).
        volatility: Proxy for price volatility; use volume z-score or a
            normalised ATR.  Values above 3.0 are treated as extreme.
        price_trend: ``"uptrend"``, ``"downtrend"``, or ``"neutral"``.

    Returns:
        Risk score in ``[0, 1]`` where ``0`` is minimal risk.
    """
    # RSI component: distance from neutral 50, normalised to 0-1
    rsi_dist = abs(rsi - 50.0) / 50.0
    # Extra penalty for the downside of oversold (capitulation risk)
    rsi_component = rsi_dist

    # BB component: distance from midpoint (0.5), scaled to 0-1
    bb_component = abs(bb_position - 0.5) * 2.0

    # Volatility component: cap at vol=4.0
    vol_component = _clamp(abs(volatility) / 4.0)

    # Trend component
    trend_score = {"uptrend": 0.1, "neutral": 0.4, "downtrend": 0.8}.get(
        price_trend.lower(), 0.4
    )

    score = (
        rsi_component * 0.30
        + bb_component * 0.25
        + vol_component * 0.25
        + trend_score * 0.20
    )
    return round(_clamp(score), 4)


def calculate_fundamental_risk(
    github_commits_30d: int,
    dev_activity_score: float,
    tokenomics_score: float,
    bull_thesis: str = "",
    bear_thesis: str = "",
) -> float:
    """Compute fundamental risk score on a 0–1 scale.

    Low developer activity, poor tokenomics, and weak fundamentals all
    increase the fundamental risk score.

    Args:
        github_commits_30d: GitHub commits in the last 30 days.
        dev_activity_score: Developer activity score 0–10 (higher = better).
        tokenomics_score: Tokenomics quality score 0–10 (higher = better).
        bull_thesis: AI-generated bullish thesis text.
        bear_thesis: AI-generated bearish thesis text.

    Returns:
        Risk score in ``[0, 1]``.
    """
    # Dev activity: 0-10 → invert → 0-1
    dev_component = _clamp(1.0 - dev_activity_score / 10.0)

    # Tokenomics: 0-10 → invert → 0-1
    tok_component = _clamp(1.0 - tokenomics_score / 10.0)

    # GitHub commits: fewer commits = higher risk
    if github_commits_30d >= 100:
        commits_component = 0.1
    elif github_commits_30d >= 30:
        commits_component = 0.3
    elif github_commits_30d >= 10:
        commits_component = 0.6
    elif github_commits_30d > 0:
        commits_component = 0.8
    else:
        commits_component = 0.5  # unknown — moderate default

    # Thesis bias: if bear_thesis is significantly longer than bull_thesis,
    # signal higher fundamental risk.
    thesis_component = 0.5  # neutral baseline
    if bull_thesis or bear_thesis:
        bull_len = len(bull_thesis)
        bear_len = len(bear_thesis)
        total = bull_len + bear_len + 1  # avoid division by zero
        thesis_component = _clamp(bear_len / total)

    score = (
        dev_component * 0.35
        + tok_component * 0.30
        + commits_component * 0.25
        + thesis_component * 0.10
    )
    return round(_clamp(score), 4)


def calculate_market_risk(
    market_cap: float,
    volume_24h: float,
    whale_accumulation: bool,
    btc_dominance: float = 0.50,
    market_sentiment: str = "neutral",
) -> float:
    """Compute market risk score on a 0–1 scale.

    Low liquidity, bearish sentiment, and high BTC dominance (for alt-coins)
    all increase market risk.

    Args:
        market_cap: Total market capitalisation in USD.
        volume_24h: 24-hour trading volume in USD.
        whale_accumulation: True if large wallets are accumulating.
        btc_dominance: BTC dominance as a fraction (e.g. ``0.55`` = 55 %).
            Values above 0.50 increase alt-coin risk.
        market_sentiment: ``"bullish"``, ``"neutral"``, or ``"bearish"``.

    Returns:
        Risk score in ``[0, 1]``.
    """
    # Market cap component: smaller cap = higher risk
    if market_cap >= 100e9:
        cap_component = 0.1
    elif market_cap >= 10e9:
        cap_component = 0.3
    elif market_cap >= 1e9:
        cap_component = 0.6
    elif market_cap > 0:
        cap_component = 0.9
    else:
        cap_component = 0.5  # unknown

    # Volume/mcap ratio: low = illiquid
    if market_cap > 0 and volume_24h > 0:
        vol_ratio = volume_24h / market_cap
        if vol_ratio >= 0.10:
            liq_component = 0.1
        elif vol_ratio >= 0.03:
            liq_component = 0.3
        elif vol_ratio >= 0.01:
            liq_component = 0.6
        else:
            liq_component = 0.9
    else:
        liq_component = 0.6

    # Whale accumulation
    whale_component = 0.6 if whale_accumulation else 0.3

    # BTC dominance: above 50% hurts alt-coins
    dom_component = _clamp((btc_dominance - 0.40) / 0.30)

    # Market sentiment
    sent_score = {"bullish": 0.2, "neutral": 0.5, "bearish": 0.8}.get(
        market_sentiment.lower(), 0.5
    )

    score = (
        cap_component * 0.30
        + liq_component * 0.25
        + whale_component * 0.15
        + dom_component * 0.10
        + sent_score * 0.20
    )
    return round(_clamp(score), 4)


def calculate_liquidity_risk(
    volume_24h: float,
    market_cap: float,
    exchanges: int = 1,
) -> float:
    """Compute liquidity risk score on a 0–1 scale.

    A low volume-to-market-cap ratio and few listing exchanges signal that
    large positions would be hard to exit without moving the market.

    Args:
        volume_24h: 24-hour trading volume in USD.
        market_cap: Total market capitalisation in USD.
        exchanges: Number of exchanges where the asset is listed.

    Returns:
        Risk score in ``[0, 1]``.
    """
    # Volume / market-cap ratio
    if market_cap > 0 and volume_24h > 0:
        ratio = volume_24h / market_cap
        if ratio >= 0.10:
            ratio_component = 0.05
        elif ratio >= 0.05:
            ratio_component = 0.20
        elif ratio >= 0.02:
            ratio_component = 0.45
        elif ratio >= 0.01:
            ratio_component = 0.65
        else:
            ratio_component = 0.90
    elif market_cap <= 0 and volume_24h <= 0:
        ratio_component = 0.8
    else:
        ratio_component = 0.6

    # Exchange count: fewer listings = less liquidity
    if exchanges >= 10:
        exchange_component = 0.1
    elif exchanges >= 5:
        exchange_component = 0.3
    elif exchanges >= 3:
        exchange_component = 0.5
    elif exchanges >= 2:
        exchange_component = 0.7
    else:
        exchange_component = 0.9

    score = ratio_component * 0.70 + exchange_component * 0.30
    return round(_clamp(score), 4)


def calculate_regulatory_risk(
    symbol: str,
    market_sentiment: str = "neutral",
) -> float:
    """Estimate regulatory risk on a 0–1 scale.

    Coins under active regulatory scrutiny have an elevated base score.
    Negative market sentiment amplifies perceived regulatory pressure.

    Args:
        symbol: Uppercase ticker (e.g. ``"XRP"``, ``"BTC"``).
        market_sentiment: ``"bullish"``, ``"neutral"``, or ``"bearish"``.

    Returns:
        Risk score in ``[0, 1]``.
    """
    # Base regulatory risk by symbol
    base = 0.6 if symbol.upper() in _HIGH_REGULATORY_SYMBOLS else 0.3

    # Sentiment modifier: negative sentiment amplifies regulatory fear
    sentiment_mod = {"bullish": -0.1, "neutral": 0.0, "bearish": 0.15}.get(
        market_sentiment.lower(), 0.0
    )

    # Systemic baseline: inherent crypto regulatory uncertainty
    systemic = 0.20

    score = base + sentiment_mod + systemic * 0.5
    return round(_clamp(score), 4)


def assess_overall_risk(
    coin_analysis: dict,
    market_context: dict | None = None,
) -> dict:
    """Comprehensive risk assessment combining five risk dimensions.

    All inputs are optional — missing keys fall back to safe neutral defaults
    so the function never raises under partial data.

    Args:
        coin_analysis: Dictionary with CoinAnalysis-style fields, e.g.:

            * ``"symbol"`` (str)
            * ``"rsi_14"`` (float, 0–100)
            * ``"bb_position"`` (float, 0–1)
            * ``"volume_zscore"`` (float)
            * ``"macd_signal"`` (str)
            * ``"market_cap"`` (float, USD)
            * ``"dev_activity_score"`` (float, 0–10)
            * ``"tokenomics_score"`` (float, 0–10)
            * ``"github_commits_30d"`` (int)
            * ``"whale_accumulation"`` (bool)
            * ``"bull_thesis"`` (str)
            * ``"bear_thesis"`` (str)

        market_context: Optional dictionary with broader market fields:

            * ``"btc_dominance"`` (float, 0–1)
            * ``"market_sentiment"`` (str)
            * ``"volume_24h"`` (float, USD)
            * ``"exchanges"`` (int)

    Returns:
        Dictionary with keys:

        * ``"technical_risk"`` (float, 0–1)
        * ``"fundamental_risk"`` (float, 0–1)
        * ``"market_risk"`` (float, 0–1)
        * ``"liquidity_risk"`` (float, 0–1)
        * ``"regulatory_risk"`` (float, 0–1)
        * ``"overall_risk_score"`` (float, 0–1)
        * ``"risk_level"`` (str) — "low" | "medium" | "high" | "critical"
        * ``"risk_factors"`` (list[str]) — primary risk drivers
        * ``"position_size_pct"`` (float) — recommended % of portfolio
        * ``"stop_loss_pct"`` (float) — recommended stop-loss distance
        * ``"take_profit_pct"`` (float) — recommended take-profit distance
        * ``"confidence"`` (float, 0–1) — data completeness score
    """
    ctx = market_context or {}

    symbol = str(coin_analysis.get("symbol", "UNKNOWN")).upper()
    rsi = float(coin_analysis.get("rsi_14", 50.0))
    bb_pos = float(coin_analysis.get("bb_position", 0.5))
    vol_z = float(coin_analysis.get("volume_zscore", 0.0))
    macd = str(coin_analysis.get("macd_signal", "neutral"))
    market_cap = float(coin_analysis.get("market_cap", 0.0))
    dev_score = float(coin_analysis.get("dev_activity_score", 5.0))
    tok_score = float(coin_analysis.get("tokenomics_score", 5.0))
    commits = int(coin_analysis.get("github_commits_30d", 0))
    whale = bool(coin_analysis.get("whale_accumulation", False))
    bull_thesis = str(coin_analysis.get("bull_thesis", ""))
    bear_thesis = str(coin_analysis.get("bear_thesis", ""))

    btc_dominance = float(ctx.get("btc_dominance", 0.50))
    sentiment = str(ctx.get("market_sentiment", "neutral"))
    volume_24h = float(ctx.get("volume_24h", 0.0))
    exchanges = int(ctx.get("exchanges", 1))

    # Map MACD signal to price trend
    trend_map = {
        "bullish_cross": "uptrend",
        "bearish_cross": "downtrend",
        "neutral": "neutral",
    }
    price_trend = trend_map.get(macd, "neutral")

    # ------------------------------------------------------------------ #
    # Compute five risk components                                        #
    # ------------------------------------------------------------------ #
    tech_risk = calculate_technical_risk(rsi, bb_pos, vol_z, price_trend)
    fund_risk = calculate_fundamental_risk(
        commits, dev_score, tok_score, bull_thesis, bear_thesis
    )
    mkt_risk = calculate_market_risk(
        market_cap, volume_24h, whale, btc_dominance, sentiment
    )
    liq_risk = calculate_liquidity_risk(volume_24h, market_cap, exchanges)
    reg_risk = calculate_regulatory_risk(symbol, sentiment)

    # Weighted overall (technical 25%, fundamental 25%, market 20%,
    # liquidity 20%, regulatory 10%)
    overall = (
        tech_risk * 0.25
        + fund_risk * 0.25
        + mkt_risk * 0.20
        + liq_risk * 0.20
        + reg_risk * 0.10
    )
    overall = round(_clamp(overall), 4)

    risk_level = _risk_level_label(overall)

    # ------------------------------------------------------------------ #
    # Risk factors: collect top contributors                              #
    # ------------------------------------------------------------------ #
    risk_factors: list[str] = []
    components = {
        "technical": tech_risk,
        "fundamental": fund_risk,
        "market structure": mkt_risk,
        "liquidity": liq_risk,
        "regulatory": reg_risk,
    }
    for name, score in sorted(components.items(), key=lambda kv: kv[1], reverse=True):
        if score >= 0.6:
            risk_factors.append(f"elevated {name} risk ({score:.0%})")
    if not risk_factors:
        risk_factors.append("overall risk within acceptable bounds")

    # ------------------------------------------------------------------ #
    # Position sizing (Kelly-inspired, simplified)                        #
    # low → 10%, medium → 5%, high → 2%, critical → 1%                  #
    # ------------------------------------------------------------------ #
    position_map = {"low": 10.0, "medium": 5.0, "high": 2.0, "critical": 1.0}
    position_size_pct = position_map[risk_level]

    # Stop-loss: tighter for riskier assets
    stop_map = {"low": 15.0, "medium": 10.0, "high": 7.0, "critical": 5.0}
    stop_loss_pct = stop_map[risk_level]

    # Take-profit: 2:1 risk/reward minimum (matches stop * 2)
    take_profit_pct = round(stop_loss_pct * 2.0, 1)

    # ------------------------------------------------------------------ #
    # Confidence: based on data richness                                  #
    # ------------------------------------------------------------------ #
    confidence = 0.40
    if rsi != 50.0:
        confidence += 0.10
    if market_cap > 0:
        confidence += 0.15
    if dev_score != 5.0:
        confidence += 0.10
    if volume_24h > 0:
        confidence += 0.15
    if bull_thesis or bear_thesis:
        confidence += 0.10
    confidence = round(min(confidence, 1.0), 2)

    return {
        "technical_risk": tech_risk,
        "fundamental_risk": fund_risk,
        "market_risk": mkt_risk,
        "liquidity_risk": liq_risk,
        "regulatory_risk": reg_risk,
        "overall_risk_score": overall,
        "risk_level": risk_level,
        "risk_factors": risk_factors,
        "position_size_pct": position_size_pct,
        "stop_loss_pct": stop_loss_pct,
        "take_profit_pct": take_profit_pct,
        "confidence": confidence,
    }
