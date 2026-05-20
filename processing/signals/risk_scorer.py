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
