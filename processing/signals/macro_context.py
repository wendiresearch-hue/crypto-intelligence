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


# ===========================================================================
# Phase-9 functional API  (pure, stateless, 0–1 scale)
#
# These functions mirror the MacroAnalyzer class but accept plain scalars /
# lists so they can be called without instantiating the class.  All scores
# are normalised to [0, 1] and use simpler 3-tier labels where appropriate.
# ===========================================================================


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _clamp(value: float) -> float:
    """Clamp value to [0, 1]."""
    return min(1.0, max(0.0, value))


def _clamp_corr(value: float) -> float:
    """Clamp value to [-1, 1]."""
    return min(1.0, max(-1.0, value))


def _pearson_correlation(x: list[float], y: list[float]) -> float:
    """Compute Pearson correlation without NumPy.

    Returns 0.0 when fewer than 2 paired observations are available or when
    either series has zero variance.
    """
    n = min(len(x), len(y))
    if n < 2:
        return 0.0
    x = list(x[:n])
    y = list(y[:n])
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    num = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
    var_x = sum((xi - mean_x) ** 2 for xi in x) ** 0.5
    var_y = sum((yi - mean_y) ** 2 for yi in y) ** 0.5
    if var_x == 0.0 or var_y == 0.0:
        return 0.0
    return num / (var_x * var_y)


def _build_recommendations(
    market_condition: str,
    dxy_impact: dict,
    btc_dom_trend: dict,
    vix: float,
) -> list[str]:
    """Generate actionable macro recommendations."""
    recs: list[str] = []

    if market_condition == "bull":
        recs.append("Macro backdrop favours risk-on: increase crypto allocation")
    elif market_condition == "bear":
        recs.append("Macro backdrop is risk-off: reduce exposure, hold stablecoins")
    else:
        recs.append("Transitioning market: maintain moderate positions, watch for breakout")

    if dxy_impact.get("impact") == "bearish":
        recs.append("Strong DXY headwind: prefer BTC over higher-beta alts")
    elif dxy_impact.get("impact") == "bullish":
        recs.append("Weak DXY tailwind: consider rotating into alt-coins")

    alt_prob = float(btc_dom_trend.get("altseason_probability", 0.5))
    if alt_prob >= 0.65:
        recs.append("Altseason probability elevated: alt-coins may outperform BTC")
    elif alt_prob <= 0.35:
        recs.append("BTC dominance rising: concentrate exposure in BTC/ETH")

    if vix >= 30:
        recs.append("VIX spike: expect elevated volatility, tighten stop-losses")
    elif vix <= 15:
        recs.append("Low VIX: complacency risk — consider hedges")

    return recs


# ---------------------------------------------------------------------------
# Public Phase-9 functions
# ---------------------------------------------------------------------------


def fetch_macro_data() -> dict:
    """Fetch macro market indicators from yfinance.

    Attempts to pull the latest closing prices for BTC-USD, DXY, VIX, TLT,
    SPY, and GLD.  Falls back to safe neutral defaults when yfinance is not
    installed or the network is unavailable.

    Returns:
        Dictionary with keys:
        - ``"btc_price"`` (float, USD)
        - ``"btc_dominance"`` (float, %) — requires a separate CoinGecko call;
          defaults to ``50.0`` when unavailable.
        - ``"dxy"`` (float) — US Dollar Index level.
        - ``"vix"`` (float) — CBOE Volatility Index level.
        - ``"tlt_price"`` (float) — 20-year Treasury ETF price.
        - ``"spy_price"`` (float) — S&P 500 ETF price.
        - ``"gld_price"`` (float) — Gold ETF price.
        - ``"ust_10y"`` (float) — Approximate 10-year Treasury yield.
        - ``"timestamp"`` (str) — ISO-8601 UTC fetch time.
        - ``"data_available"`` (bool) — ``False`` when using defaults.
    """
    ts = datetime.now(timezone.utc).isoformat()
    defaults: dict = {
        "btc_price": 0.0,
        "btc_dominance": 50.0,
        "dxy": 104.0,
        "vix": 20.0,
        "tlt_price": 0.0,
        "spy_price": 0.0,
        "gld_price": 0.0,
        "ust_10y": 4.5,
        "timestamp": ts,
        "data_available": False,
    }

    try:
        import yfinance as yf  # type: ignore[import]

        symbols = ["BTC-USD", "DX-Y.NYB", "^VIX", "TLT", "SPY", "GLD"]
        raw = yf.download(symbols, period="2d", interval="1d", progress=False)
        if raw.empty:
            return defaults

        close = raw["Close"].iloc[-1]

        def _val(col: str, fallback: float) -> float:
            try:
                v = float(close[col])
                return v if v == v else fallback  # NaN guard
            except (KeyError, TypeError, ValueError):
                return fallback

        return {
            "btc_price": _val("BTC-USD", 0.0),
            "btc_dominance": 50.0,  # CoinGecko needed for real dominance
            "dxy": _val("DX-Y.NYB", 104.0),
            "vix": _val("^VIX", 20.0),
            "tlt_price": _val("TLT", 0.0),
            "spy_price": _val("SPY", 0.0),
            "gld_price": _val("GLD", 0.0),
            "ust_10y": 4.5,
            "timestamp": ts,
            "data_available": True,
        }
    except Exception:
        return defaults


def calculate_btc_dominance_trend(
    current_dominance: float,
    previous_dominance: float,
    trend_days: int = 7,
) -> dict:
    """Analyse the trend in Bitcoin market dominance.

    Rising BTC dominance signals capital concentration in Bitcoin (risk-off
    within crypto).  Falling dominance signals broad risk appetite and
    increasing probability of an alt-season.

    Args:
        current_dominance: BTC dominance percentage (e.g. ``52.0`` for 52 %).
        previous_dominance: Dominance percentage ``trend_days`` ago.
        trend_days: Number of days the comparison spans (used only for
            scaling; does not alter the calculation logic).

    Returns:
        Dictionary with keys:
        - ``"trend"`` — ``"rising"``, ``"falling"``, or ``"stable"``.
        - ``"strength"`` (float 0–1) — magnitude of the trend.
        - ``"altseason_probability"`` (float 0–1).
    """
    change = current_dominance - previous_dominance

    if change > 0.5:
        trend = "rising"
    elif change < -0.5:
        trend = "falling"
    else:
        trend = "stable"

    # Strength: 5 percentage-point change = maximum strength
    strength = _clamp(abs(change) / 5.0)

    # Altseason probability: inversely related to dominance level
    # dom=40% → ~1.0, dom=50% → 0.5, dom=60% → ~0.0
    base_alt_prob = _clamp((60.0 - current_dominance) / 20.0)

    if trend == "falling":
        altseason_probability = min(1.0, base_alt_prob + strength * 0.20)
    elif trend == "rising":
        altseason_probability = max(0.0, base_alt_prob - strength * 0.20)
    else:
        altseason_probability = base_alt_prob

    return {
        "trend": trend,
        "strength": round(strength, 4),
        "altseason_probability": round(altseason_probability, 4),
    }


def calculate_dxy_impact(
    current_dxy: float,
    previous_dxy: float,
) -> dict:
    """Assess the impact of US Dollar Index movement on crypto markets.

    A strengthening DXY signals tightening global liquidity and is generally
    bearish for Bitcoin and alt-coins.  A weakening DXY loosens liquidity
    and supports risk assets.

    Args:
        current_dxy: Current DXY level (typical range 90–115).
        previous_dxy: DXY level from the prior period (used to derive trend).

    Returns:
        Dictionary with keys:
        - ``"trend"`` — ``"strengthening"``, ``"weakening"``, or ``"stable"``.
        - ``"impact"`` — ``"bearish"``, ``"neutral"``, or ``"bullish"``.
        - ``"strength"`` (float 0–1) — intensity of the movement.
    """
    change = current_dxy - previous_dxy

    if change > 0.3:
        trend = "strengthening"
    elif change < -0.3:
        trend = "weakening"
    else:
        trend = "stable"

    # Impact from both trend and absolute level
    if trend == "strengthening":
        impact = "bearish"
    elif trend == "weakening":
        impact = "bullish"
    else:
        # Absolute level determines impact when trend is stable
        if current_dxy >= 106:
            impact = "bearish"
        elif current_dxy <= 100:
            impact = "bullish"
        else:
            impact = "neutral"

    # Strength: 3-point DXY move = full strength
    strength = _clamp(abs(change) / 3.0)

    return {
        "trend": trend,
        "impact": impact,
        "strength": round(strength, 4),
    }


def calculate_correlation_with_tradfi(
    btc_returns: list[float],
    spy_returns: list[float],
    dxy_returns: list[float],
    window: int = 30,
) -> dict:
    """Compute BTC correlation with traditional finance asset classes.

    Uses a rolling window of return series to measure how closely Bitcoin
    tracks equities (SPY) and the US Dollar (DXY).  Lower correlation
    implies greater diversification benefit.

    Args:
        btc_returns: Daily or period returns for BTC (fraction, not %).
        spy_returns: Matching returns for the S&P 500 ETF (SPY).
        dxy_returns: Matching returns for the US Dollar Index.
        window: Maximum number of observations to use (most recent).

    Returns:
        Dictionary with keys:
        - ``"btc_spy_correlation"`` (float −1 to 1).
        - ``"btc_dxy_correlation"`` (float −1 to 1).
        - ``"btc_gold_correlation"`` (float −1 to 1) — defaults to 0.0 when
          gold return data is absent.
        - ``"diversification_benefit"`` (float 0–1) — 1 = fully uncorrelated.
    """
    n = max(0, min(window, len(btc_returns), len(spy_returns)))
    btc = list(btc_returns[-n:]) if n > 0 else []
    spy = list(spy_returns[-n:]) if n > 0 else []
    ndxy = max(0, min(window, len(btc_returns), len(dxy_returns)))
    dxy = list(dxy_returns[-ndxy:]) if ndxy > 0 else []
    btc_dxy = list(btc_returns[-ndxy:]) if ndxy > 0 else []

    btc_spy_corr = _pearson_correlation(btc, spy)
    btc_dxy_corr = _pearson_correlation(btc_dxy, dxy)
    btc_gold_corr = 0.0  # gold return series not passed — neutral default

    # Diversification benefit: lower avg abs correlation = higher benefit
    avg_abs = (abs(btc_spy_corr) + abs(btc_dxy_corr)) / 2.0
    diversification_benefit = _clamp(1.0 - avg_abs)

    return {
        "btc_spy_correlation": round(_clamp_corr(btc_spy_corr), 4),
        "btc_dxy_correlation": round(_clamp_corr(btc_dxy_corr), 4),
        "btc_gold_correlation": round(btc_gold_corr, 4),
        "diversification_benefit": round(diversification_benefit, 4),
    }


def detect_market_cycle(
    btc_price: float,
    btc_ma_200: float,
    volatility: float,
    sentiment: str = "neutral",
) -> dict:
    """Detect where Bitcoin sits in the four-phase market cycle.

    Uses price-to-200-day-MA ratio and volatility to place the asset in one
    of the Wyckoff-inspired phases:
    - Accumulation  — price depressed, volatility low, smart money buying.
    - Mark-up       — price rising above MA, momentum building.
    - Distribution  — price extended above MA, volatility falling, topping.
    - Mark-down     — price below MA, volatility rising, capitulation.

    Args:
        btc_price: Current BTC price in USD.
        btc_ma_200: 200-day moving average in USD.
        volatility: Normalised volatility proxy (0–1; e.g. VIX / 100 or ATR).
        sentiment: Market sentiment — ``"bullish"``, ``"neutral"``, or
            ``"bearish"``.

    Returns:
        Dictionary with keys:
        - ``"cycle_phase"`` — ``"accumulation"``, ``"markup"``,
          ``"distribution"``, or ``"markdown"``.
        - ``"confidence"`` (float 0–1).
        - ``"time_to_cycle_change"`` (str) — rough time estimate.
        - ``"investment_implication"`` (str) — one-sentence action.
    """
    if btc_ma_200 > 0:
        ratio = btc_price / btc_ma_200
    else:
        ratio = 1.0

    sentiment_score = {"bullish": 1, "neutral": 0, "bearish": -1}.get(
        sentiment.lower(), 0
    )

    _timelines = {
        "accumulation": "typically 3–12 months before mark-up begins",
        "markup": "typically 6–18 months of upward trend",
        "distribution": "typically 3–6 months before mark-down",
        "markdown": "typically 6–18 months of downward pressure",
    }
    _implications = {
        "accumulation": "Accumulation phase — dollar-cost average, build long-term position",
        "markup": "Mark-up phase — momentum favours bulls, trend-follow with stops",
        "distribution": "Distribution phase — take profits gradually, reduce exposure",
        "markdown": "Mark-down phase — protect capital, wait for capitulation signal",
    }

    if ratio >= 1.15:
        # Extended above MA: markup or distribution
        if volatility < 0.25 and sentiment_score >= 0:
            phase = "distribution"
            confidence = _clamp((ratio - 1.15) * 5.0 + (0.25 - volatility))
        else:
            phase = "markup"
            confidence = _clamp((ratio - 1.0) * 2.0)
    elif ratio >= 0.90:
        # Near the MA: transition zone
        if sentiment_score >= 0 and volatility < 0.30:
            phase = "markup"
            confidence = _clamp((ratio - 0.90) * 3.0 + (1 - volatility) * 0.3)
        else:
            phase = "accumulation"
            confidence = _clamp((1.0 - ratio) * 3.0 + (1 - volatility) * 0.3)
    else:
        # Below MA: accumulation or markdown
        if volatility >= 0.30:
            phase = "markdown"
            confidence = _clamp(volatility + (1.0 - ratio))
        else:
            phase = "accumulation"
            confidence = _clamp((1.0 - ratio) * 2.0 + (1 - volatility) * 0.3)

    return {
        "cycle_phase": phase,
        "confidence": round(_clamp(confidence), 4),
        "time_to_cycle_change": _timelines[phase],
        "investment_implication": _implications[phase],
    }


def assess_macro_context(
    market_data: dict,
    sentiment: str = "neutral",
    historical_data: dict | None = None,
) -> dict:
    """Comprehensive macro market assessment combining all five dimensions.

    All inputs are optional within their respective dicts — missing keys fall
    back to safe neutral defaults so the function never raises on partial data.

    Args:
        market_data: Live market data dict (see :func:`fetch_macro_data`).
        sentiment: Dominant market sentiment — ``"bullish"``, ``"neutral"``,
            or ``"bearish"``.
        historical_data: Optional dict with historical context:
            - ``"btc_dominance"`` (float) — prior period dominance.
            - ``"dxy"`` (float) — prior period DXY.
            - ``"btc_ma_200"`` (float) — 200-day moving average.
            - ``"btc_returns"`` (list[float]) — BTC daily returns.
            - ``"spy_returns"`` (list[float]) — SPY daily returns.
            - ``"dxy_returns"`` (list[float]) — DXY daily returns.

    Returns:
        Dictionary with keys:
        - ``"market_condition"`` — ``"bull"``, ``"bear"``, or ``"transition"``.
        - ``"conviction"`` (float 0–1) — confidence in the market condition.
        - ``"dxy_impact"`` (dict).
        - ``"btc_dominance_trend"`` (dict).
        - ``"tradfi_correlation"`` (dict).
        - ``"market_cycle"`` (dict).
        - ``"fed_policy_effect"`` (str).
        - ``"risk_level"`` — ``"low"``, ``"medium"``, or ``"high"``.
        - ``"altseason_probability"`` (float 0–1).
        - ``"macro_score"`` (float 0–1) — 0 = fully bearish, 1 = fully bullish.
        - ``"recommendations"`` (list[str]).
        - ``"timestamp"`` (str, ISO-8601 UTC).
    """
    hist = historical_data or {}
    ts = datetime.now(timezone.utc).isoformat()

    # Extract market data with safe defaults
    btc_price = float(market_data.get("btc_price", 0.0))
    btc_dominance = float(market_data.get("btc_dominance", 50.0))
    dxy = float(market_data.get("dxy", 104.0))
    vix = float(market_data.get("vix", 20.0))

    # Historical comparisons
    prev_dominance = float(hist.get("btc_dominance", btc_dominance))
    prev_dxy = float(hist.get("dxy", dxy))
    btc_ma_200 = float(hist.get("btc_ma_200", btc_price if btc_price > 0 else 1.0))

    # Component calculations
    btc_dom_trend = calculate_btc_dominance_trend(btc_dominance, prev_dominance)
    dxy_impact = calculate_dxy_impact(dxy, prev_dxy)

    vol_normalised = _clamp(vix / 100.0)
    market_cycle = detect_market_cycle(btc_price, btc_ma_200, vol_normalised, sentiment)

    tradfi_correlation = calculate_correlation_with_tradfi(
        btc_returns=list(hist.get("btc_returns", [])),
        spy_returns=list(hist.get("spy_returns", [])),
        dxy_returns=list(hist.get("dxy_returns", [])),
    )

    # Fed policy interpretation from overall sentiment
    _fed_map = {
        "bullish": "dovish — rate cuts expected, liquidity tailwind for crypto",
        "neutral": "neutral — Fed on hold, mixed macro signal",
        "bearish": "hawkish — higher for longer, liquidity headwind for crypto",
    }
    fed_policy_effect = _fed_map.get(sentiment.lower(), _fed_map["neutral"])

    # Macro score (0 = bearish, 1 = bullish)
    dxy_score = {"bearish": 0.2, "neutral": 0.5, "bullish": 0.8}.get(
        dxy_impact["impact"], 0.5
    )
    vix_score = _clamp(1.0 - vix / 50.0)
    cycle_score = {
        "accumulation": 0.45,
        "markup": 0.75,
        "distribution": 0.55,
        "markdown": 0.20,
    }.get(market_cycle["cycle_phase"], 0.5)
    sent_score = {"bullish": 0.80, "neutral": 0.50, "bearish": 0.20}.get(
        sentiment.lower(), 0.50
    )

    macro_score = round(
        dxy_score * 0.25
        + vix_score * 0.20
        + cycle_score * 0.30
        + sent_score * 0.25,
        4,
    )

    if macro_score >= 0.62:
        market_condition = "bull"
    elif macro_score <= 0.38:
        market_condition = "bear"
    else:
        market_condition = "transition"

    _risk = {"bull": "low", "transition": "medium", "bear": "high"}
    risk_level = _risk[market_condition]

    conviction = round(abs(macro_score - 0.50) * 2.0, 4)
    altseason_probability = round(
        float(btc_dom_trend["altseason_probability"]), 4
    )

    recommendations = _build_recommendations(
        market_condition, dxy_impact, btc_dom_trend, vix
    )

    return {
        "market_condition": market_condition,
        "conviction": conviction,
        "dxy_impact": dxy_impact,
        "btc_dominance_trend": btc_dom_trend,
        "tradfi_correlation": tradfi_correlation,
        "market_cycle": market_cycle,
        "fed_policy_effect": fed_policy_effect,
        "risk_level": risk_level,
        "altseason_probability": altseason_probability,
        "macro_score": macro_score,
        "recommendations": recommendations,
        "timestamp": ts,
    }
