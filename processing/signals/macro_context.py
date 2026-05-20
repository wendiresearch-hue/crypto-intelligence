"""Macro context analysis — answers "What's the macro backdrop?"

Monitors four macro dimensions that directly drive crypto risk appetite:

DXY (US Dollar Index)
    Dollar strength is the primary macro headwind for BTC/ETH.  A rising DXY
    signals tightening global liquidity — capital repatriates to USD assets.

Fed Policy Bias
    Rate hike cycles compress crypto multiples.  Pause / pivot = tailwind.
    Fed bias is expressed as "dovish", "neutral", or "hawkish".

S&P 500
    The S&P is the best real-time proxy for global risk-on / risk-off
    sentiment.  ATH runs historically precede crypto bull markets.

Altseason Status
    Derived from BTC dominance.  High BTC dominance = capital concentrated in
    BTC only.  Declining dominance = broad risk appetite = altseason.

Output indicators
-----------------
🟢  bullish for crypto
🔴  bearish for crypto
🟡  neutral / mixed

Typical usage::

    from processing.signals.macro_context import MacroAnalyzer

    analyzer = MacroAnalyzer()
    ctx = analyzer.compute(
        dxy_value=104.5,
        dxy_change_pct=+0.4,
        fed_bias="neutral",
        sp500_change_pct=+0.8,
        sp500_from_ath_pct=-2.0,
        btc_dominance_pct=52.0,
    )
    print(analyzer.format_report(ctx))
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

SignalBias = Literal["bullish", "neutral", "bearish"]
FedBias = Literal["dovish", "neutral", "hawkish"]

_EMOJI: dict[SignalBias, str] = {
    "bullish": "🟢",
    "neutral": "🟡",
    "bearish": "🔴",
}

_BIAS_SCORE: dict[SignalBias, int] = {
    "bullish": 1,
    "neutral": 0,
    "bearish": -1,
}


@dataclass
class MacroSignal:
    """A single macro indicator reading.

    Attributes:
        name: Indicator name (e.g. ``"DXY"``).
        value: Numeric or string representation of the current reading.
        bias: Crypto-market impact of this signal.
        label: Short human-readable interpretation.
        detail: Optional parenthetical context (e.g. ``"not peak"``).
    """

    name: str
    value: str
    bias: SignalBias
    label: str
    detail: str = ""

    @property
    def emoji(self) -> str:
        return _EMOJI[self.bias]

    @property
    def score(self) -> int:
        """+1 bullish, 0 neutral, -1 bearish."""
        return _BIAS_SCORE[self.bias]

    def __str__(self) -> str:
        tail = f" ({self.detail})" if self.detail else ""
        return f"{self.emoji} {self.label}{tail}"


@dataclass
class MacroContext:
    """Aggregated macro backdrop assessment.

    Attributes:
        timestamp: When the context was computed.
        signals: List of individual macro signals (DXY, Fed, S&P, Altseason).
        overall_bias: Dominant crypto-market bias.
        bull_pct: Percentage of signals that are bullish.
        bear_pct: Percentage of signals that are bearish.
        neutral_pct: Percentage of signals that are neutral.
        summary: One-line plain-English summary.
    """

    timestamp: datetime
    signals: list[MacroSignal]
    overall_bias: str  # "BULLISH" | "BEARISH" | "MIXED"
    bull_pct: float
    bear_pct: float
    neutral_pct: float
    summary: str


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------


class MacroAnalyzer:
    """Evaluate macro indicators and produce a composite crypto-market context.

    All ``analyze_*`` methods are independent; use :meth:`compute` for the
    full four-signal assessment and :meth:`format_report` for display.
    """

    # ------------------------------------------------------------------
    # DXY
    # ------------------------------------------------------------------

    @staticmethod
    def analyze_dxy(
        dxy_value: float,
        dxy_change_pct: float = 0.0,
    ) -> MacroSignal:
        """Evaluate the US Dollar Index.

        A strong/rising DXY tightens global liquidity and is bearish for BTC.
        A weak/falling DXY is bullish — it signals risk-on dollar outflows.

        Args:
            dxy_value: Current DXY level (typical range 90–115).
            dxy_change_pct: Recent percentage change (positive = strengthening).

        Returns:
            :class:`MacroSignal` with bias and interpretation.
        """
        # Absolute level
        if dxy_value >= 106:
            level_bias: SignalBias = "bearish"
        elif dxy_value >= 102:
            level_bias = "neutral"
        elif dxy_value >= 98:
            level_bias = "neutral"
        else:
            level_bias = "bullish"

        # Trend: a falling DXY is crypto-friendly even if still elevated
        if dxy_change_pct <= -0.5:
            trend_bias: SignalBias = "bullish"
            trend_label = "falling"
        elif dxy_change_pct >= +0.5:
            trend_bias = "bearish"
            trend_label = "rising"
        else:
            trend_bias = "neutral"
            trend_label = "flat"

        # Combine: level dominates, trend adds nuance
        combined_score = _BIAS_SCORE[level_bias] + _BIAS_SCORE[trend_bias]
        if combined_score >= 1:
            bias: SignalBias = "bullish"
        elif combined_score <= -1:
            bias = "bearish"
        else:
            bias = "neutral"

        label_map: dict[SignalBias, str] = {
            "bullish": "DXY weakness (bullish for crypto)",
            "neutral": f"DXY {trend_label} — neutral",
            "bearish": "DXY strength (bearish for BTC)",
        }
        detail = f"DXY {dxy_value:.1f}, {trend_label}"
        return MacroSignal(
            name="DXY",
            value=f"{dxy_value:.1f}",
            bias=bias,
            label=label_map[bias],
            detail=detail,
        )

    # ------------------------------------------------------------------
    # Fed policy
    # ------------------------------------------------------------------

    @staticmethod
    def analyze_fed(
        fed_bias: FedBias,
        rate_change_bps: int = 0,
    ) -> MacroSignal:
        """Evaluate Federal Reserve policy stance.

        Args:
            fed_bias: Overall Fed stance — ``"dovish"``, ``"neutral"``, or
                      ``"hawkish"``.
            rate_change_bps: Expected rate change in basis points at next
                             meeting (negative = cut, 0 = pause, positive = hike).

        Returns:
            :class:`MacroSignal` with bias and interpretation.
        """
        bias_map: dict[FedBias, SignalBias] = {
            "dovish": "bullish",
            "neutral": "neutral",
            "hawkish": "bearish",
        }
        bias: SignalBias = bias_map.get(fed_bias, "neutral")

        # Rate change adds specificity
        if rate_change_bps < -25:
            label = f"Fed cutting rates ({abs(rate_change_bps)}bps) — highly bullish"
            bias = "bullish"
        elif rate_change_bps == 0 and fed_bias in ("neutral", "dovish"):
            label = (
                "Fed pause — bullish for crypto"
                if fed_bias == "dovish"
                else "Fed holding — neutral"
            )
        elif rate_change_bps > 25:
            label = f"Fed hiking ({rate_change_bps}bps) — bearish for risk assets"
            bias = "bearish"
        else:
            label_text = {
                "dovish": "Fed dovish — rate cuts on horizon",
                "neutral": "Fed pause — rates on hold",
                "hawkish": "Fed hawkish — higher for longer",
            }
            label = label_text.get(fed_bias, "Fed neutral")

        detail = f"{fed_bias}" + (
            f", {rate_change_bps:+d}bps expected" if rate_change_bps != 0 else ""
        )
        return MacroSignal(
            name="Fed", value=fed_bias, bias=bias, label=label, detail=detail
        )

    # ------------------------------------------------------------------
    # S&P 500
    # ------------------------------------------------------------------

    @staticmethod
    def analyze_sp500(
        sp500_change_pct: float,
        sp500_from_ath_pct: float = 0.0,
    ) -> MacroSignal:
        """Evaluate S&P 500 as a risk-on / risk-off gauge.

        Args:
            sp500_change_pct: Recent percentage change (positive = bullish).
            sp500_from_ath_pct: Distance from all-time high (0 = at ATH,
                                -10 = 10% below ATH).

        Returns:
            :class:`MacroSignal` with bias and interpretation.
        """
        # ATH proximity: closer = stronger risk-on
        if sp500_from_ath_pct >= -3:
            ath_bias: SignalBias = "bullish"
            ath_label = "S&P 500 at ATH"
        elif sp500_from_ath_pct >= -10:
            ath_bias = "neutral"
            ath_label = "S&P 500 in minor pullback"
        elif sp500_from_ath_pct >= -20:
            ath_bias = "bearish"
            ath_label = "S&P 500 in correction"
        else:
            ath_bias = "bearish"
            ath_label = "S&P 500 in bear market"

        # Recent momentum
        if sp500_change_pct >= +1.0:
            mom_bias: SignalBias = "bullish"
        elif sp500_change_pct <= -1.0:
            mom_bias = "bearish"
        else:
            mom_bias = "neutral"

        combined_score = _BIAS_SCORE[ath_bias] + _BIAS_SCORE[mom_bias]
        if combined_score >= 1:
            bias: SignalBias = "bullish"
        elif combined_score <= -1:
            bias = "bearish"
        else:
            bias = "neutral"

        risk_label = {
            "bullish": f"{ath_label} (risk-on sentiment)",
            "neutral": f"{ath_label} — risk appetite cautious",
            "bearish": f"{ath_label} — risk-off pressure",
        }
        detail = f"{sp500_change_pct:+.1f}%, {sp500_from_ath_pct:+.1f}% from ATH"
        return MacroSignal(
            name="S&P 500",
            value=f"{sp500_change_pct:+.1f}%",
            bias=bias,
            label=risk_label[bias],
            detail=detail,
        )

    # ------------------------------------------------------------------
    # Altseason status
    # ------------------------------------------------------------------

    @staticmethod
    def analyze_altseason(btc_dominance_pct: float) -> MacroSignal:
        """Evaluate altcoin season status from BTC dominance.

        BTC dominance above ~55% signals capital concentrated in BTC alone;
        declining dominance signals broad crypto appetite (altseason).

        Args:
            btc_dominance_pct: BTC's percentage of total crypto market cap
                               (typical range 40–65%).

        Returns:
            :class:`MacroSignal` with altseason status and bias.
        """
        # Convert BTC dominance to 0-100 altseason index
        # dom=58 → idx=0 (BTC season), dom=40 → idx=100 (peak altseason)
        raw_idx = (58.0 - btc_dominance_pct) / 18.0 * 100.0
        alt_index = max(0.0, min(100.0, raw_idx))

        if alt_index >= 75:
            bias: SignalBias = "bullish"
            label = "Altseason: Peak (broad crypto enthusiasm)"
            detail = "not yet historically extreme"
        elif alt_index >= 50:
            bias = "bullish"
            label = "Altseason: Active (alts outperforming BTC)"
            detail = "alts gaining market share"
        elif alt_index >= 25:
            bias = "neutral"
            label = "Altseason: Moderate (not peak)"
            detail = "not peak"
        else:
            bias = "neutral"
            label = "BTC Season (dominance high)"
            detail = f"BTC dom {btc_dominance_pct:.1f}%"

        return MacroSignal(
            name="Altseason",
            value=f"{alt_index:.0f}/100",
            bias=bias,
            label=label,
            detail=detail,
        )

    # ------------------------------------------------------------------
    # Composite compute
    # ------------------------------------------------------------------

    def compute(
        self,
        dxy_value: float,
        dxy_change_pct: float = 0.0,
        fed_bias: FedBias = "neutral",
        rate_change_bps: int = 0,
        sp500_change_pct: float = 0.0,
        sp500_from_ath_pct: float = 0.0,
        btc_dominance_pct: float = 52.0,
    ) -> MacroContext:
        """Compute the full macro context from all four dimensions.

        Args:
            dxy_value: Current DXY level.
            dxy_change_pct: DXY recent % change (positive = strengthening).
            fed_bias: Fed stance — ``"dovish"``, ``"neutral"``, or ``"hawkish"``.
            rate_change_bps: Expected bps change at next meeting (0 = pause).
            sp500_change_pct: S&P 500 recent % change.
            sp500_from_ath_pct: S&P 500 distance from ATH (0 = at ATH).
            btc_dominance_pct: BTC % of total crypto market cap.

        Returns:
            :class:`MacroContext` with all signals and an overall bias.
        """
        signals = [
            self.analyze_fed(fed_bias, rate_change_bps),
            self.analyze_dxy(dxy_value, dxy_change_pct),
            self.analyze_sp500(sp500_change_pct, sp500_from_ath_pct),
            self.analyze_altseason(btc_dominance_pct),
        ]

        n = len(signals)
        bull = sum(1 for s in signals if s.bias == "bullish")
        bear = sum(1 for s in signals if s.bias == "bearish")

        bull_pct = round(bull / n * 100)
        bear_pct = round(bear / n * 100)
        neut_pct = 100 - bull_pct - bear_pct

        if bull > bear and bull_pct >= 50:
            overall = "BULLISH"
        elif bear > bull and bear_pct >= 50:
            overall = "BEARISH"
        else:
            overall = "MIXED"

        summary = f"{overall} ({bull_pct}% bullish, {bear_pct}% bearish)"

        return MacroContext(
            timestamp=datetime.now(timezone.utc),
            signals=signals,
            overall_bias=overall,
            bull_pct=float(bull_pct),
            bear_pct=float(bear_pct),
            neutral_pct=float(neut_pct),
            summary=summary,
        )

    # ------------------------------------------------------------------
    # Formatter
    # ------------------------------------------------------------------

    @staticmethod
    def format_report(ctx: MacroContext) -> str:
        """Format a :class:`MacroContext` as the emoji indicator report.

        Output style::

            MACRO CONTEXT:
            🟢 Fed pause rate hikes (bullish for crypto)
            🔴 DXY strength (bearish for BTC)
            🟢 S&P 500 at ATH (risk-on sentiment)
            🟡 Altseason: Moderate (not peak)

            Overall: MIXED (50% bullish, 50% bearish)

        Args:
            ctx: Macro context from :meth:`compute`.

        Returns:
            Multi-line string suitable for terminal or Telegram delivery.
        """
        lines = ["MACRO CONTEXT:"]
        for sig in ctx.signals:
            lines.append(str(sig))
        lines.append("")
        lines.append(f"Overall: {ctx.summary}")
        return "\n".join(lines)
