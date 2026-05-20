"""On-chain valuation scoring — NVT, MVRV, P/S, and peer comparison.

Answers the question "Is this coin cheap or expensive?" by evaluating each
metric against empirically calibrated fair-value ranges and combining the
individual signals into a weighted verdict.

Typical usage::

    from processing.signals.valuation import ValuationScorer

    scorer = ValuationScorer()
    result = scorer.compute(
        symbol="BTC",
        nvt=65.0,
        mvrv=1.2,
        ps_ratio=4.2,
        peer_nvt={"ETH": 40.0, "SOL": 30.0},
    )
    print(scorer.format_report(result))

Fair-value ranges
-----------------
NVT (Network Value / 30-day Transaction Volume):
    < 28        Undervalued
    28–50       Slightly undervalued
    50–100      Fair
    100–150     Slightly overvalued
    > 150       Overvalued

MVRV (Market Cap / Realized Cap, raw ratio):
    < 0.8       Heavily undervalued — below realized cost basis
    0.8–1.0     Undervalued
    1.0–3.5     Fair
    3.5–6.0     Overvalued
    > 6.0       Extremely overvalued — historical top territory

P/S (Market Cap / Annualised On-chain Transaction Volume):
    < 2         Undervalued
    2–10        Fair
    10–20       Slightly overvalued
    > 20        Overvalued
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

Status = Literal[
    "undervalued",
    "slightly_undervalued",
    "fair",
    "slightly_overvalued",
    "overvalued",
    "unknown",
]

_EMOJI: dict[Status, str] = {
    "undervalued": "✅",
    "slightly_undervalued": "✅",
    "fair": "✅",
    "slightly_overvalued": "⚠️ ",
    "overvalued": "❌",
    "unknown": "❓",
}

_SCORE: dict[Status, int] = {
    "undervalued": -2,
    "slightly_undervalued": -1,
    "fair": 0,
    "slightly_overvalued": +1,
    "overvalued": +2,
    "unknown": 0,
}


@dataclass
class ValuationMetric:
    """Single valuation metric with its score and display text.

    Attributes:
        name: Human-readable metric name.
        value: Computed ratio value.
        status: Valuation status bucket.
        fair_low: Lower bound of the fair-value range.
        fair_high: Upper bound of the fair-value range.
        label: Short textual interpretation (e.g. ``"Slightly undervalued"``).
        note: Longer context note (e.g. ``"Expensive vs on-chain activity"``).
    """

    name: str
    value: float
    status: Status
    fair_low: float
    fair_high: float
    label: str
    note: str = ""

    @property
    def emoji(self) -> str:
        """Status emoji."""
        return _EMOJI.get(self.status, "❓")

    @property
    def score(self) -> int:
        """Signed integer used to weight the overall verdict.  Negative = bullish."""
        return _SCORE.get(self.status, 0)


@dataclass
class ValuationResult:
    """Aggregated valuation for a single coin.

    Attributes:
        symbol: Uppercase ticker.
        timestamp: When the result was produced.
        metrics: Individual metric evaluations.
        verdict: Final recommendation string.
        overall_status: Aggregate valuation bucket.
        confidence: 0–1 confidence in the verdict (higher when signals agree).
    """

    symbol: str
    timestamp: datetime
    metrics: list[ValuationMetric]
    verdict: str
    overall_status: Status
    confidence: float


# ---------------------------------------------------------------------------
# Fair-value threshold tables
# ---------------------------------------------------------------------------

# Each entry: (upper_bound, status, label)
_NVT_BANDS: list[tuple[float, Status, str]] = [
    (28.0, "undervalued", "Undervalued"),
    (50.0, "slightly_undervalued", "Slightly undervalued"),
    (100.0, "fair", "Fair value"),
    (150.0, "slightly_overvalued", "Slightly overvalued"),
    (float("inf"), "overvalued", "Overvalued"),
]

_MVRV_BANDS: list[tuple[float, Status, str]] = [
    (0.8, "undervalued", "Heavily undervalued"),
    (1.0, "slightly_undervalued", "Undervalued"),
    (3.5, "fair", "Neutral"),
    (6.0, "slightly_overvalued", "Overvalued"),
    (float("inf"), "overvalued", "Extremely overvalued"),
]

_PS_BANDS: list[tuple[float, Status, str]] = [
    (2.0, "undervalued", "Undervalued vs on-chain activity"),
    (10.0, "fair", "Fair vs on-chain activity"),
    (20.0, "slightly_overvalued", "Slightly expensive vs on-chain activity"),
    (float("inf"), "overvalued", "Expensive vs on-chain activity"),
]


def _apply_bands(
    value: float,
    bands: list[tuple[float, Status, str]],
    fair_low: float,
    fair_high: float,
    note: str = "",
) -> tuple[Status, str]:
    for upper, status, label in bands:
        if value <= upper:
            return status, label
    return "overvalued", "Extremely overvalued"


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------


class ValuationScorer:
    """Evaluate on-chain valuation metrics and produce a verdict.

    All ``score_*`` methods are independent and can be called individually.
    Use :meth:`compute` to evaluate all metrics together and get a final verdict.
    Use :meth:`format_report` to convert a :class:`ValuationResult` into the
    human-readable emoji report.
    """

    # ------------------------------------------------------------------
    # Individual metric scorers
    # ------------------------------------------------------------------

    @staticmethod
    def score_nvt(nvt: float) -> ValuationMetric:
        """Evaluate the NVT ratio.

        Args:
            nvt: Network Value / 30-day On-chain Transaction Volume.

        Returns:
            :class:`ValuationMetric` with status and label.
        """
        if nvt <= 0:
            return ValuationMetric(
                name="NVT",
                value=nvt,
                status="unknown",
                fair_low=50.0,
                fair_high=100.0,
                label="Insufficient data",
                note="Transaction volume data unavailable",
            )
        for upper, status, label in _NVT_BANDS:
            if nvt <= upper:
                note = f"NVT = {nvt:.0f}, Fair = 50–100"
                return ValuationMetric(
                    name="NVT",
                    value=nvt,
                    status=status,
                    fair_low=50.0,
                    fair_high=100.0,
                    label=label,
                    note=note,
                )
        return ValuationMetric(
            name="NVT",
            value=nvt,
            status="overvalued",
            fair_low=50.0,
            fair_high=100.0,
            label="Overvalued",
            note=f"NVT = {nvt:.0f}, Fair = 50–100",
        )

    @staticmethod
    def score_mvrv(mvrv: float) -> ValuationMetric:
        """Evaluate the raw MVRV ratio (Market Cap / Realized Cap).

        Args:
            mvrv: Raw MVRV ratio. Pass 0.0 when data is unavailable.

        Returns:
            :class:`ValuationMetric` with status and label.
        """
        if mvrv <= 0:
            return ValuationMetric(
                name="MVRV",
                value=mvrv,
                status="unknown",
                fair_low=1.0,
                fair_high=3.5,
                label="Insufficient data",
                note="Realized cap data unavailable",
            )
        for upper, status, label in _MVRV_BANDS:
            if mvrv <= upper:
                note = f"MVRV = {mvrv:.2f}, Fair = 1.0–3.5"
                return ValuationMetric(
                    name="MVRV",
                    value=mvrv,
                    status=status,
                    fair_low=1.0,
                    fair_high=3.5,
                    label=label,
                    note=note,
                )
        return ValuationMetric(
            name="MVRV",
            value=mvrv,
            status="overvalued",
            fair_low=1.0,
            fair_high=3.5,
            label="Extremely overvalued",
            note=f"MVRV = {mvrv:.2f}, Fair = 1.0–3.5",
        )

    @staticmethod
    def score_ps(ps_ratio: float) -> ValuationMetric:
        """Evaluate the Price-to-Sales ratio.

        P/S is computed as Market Cap divided by annualised on-chain transaction
        volume or protocol fee revenue.

        Args:
            ps_ratio: P/S ratio. Pass 0.0 when data is unavailable.

        Returns:
            :class:`ValuationMetric` with status and label.
        """
        if ps_ratio <= 0:
            return ValuationMetric(
                name="P/S",
                value=ps_ratio,
                status="unknown",
                fair_low=2.0,
                fair_high=10.0,
                label="Insufficient data",
                note="Transaction volume data unavailable",
            )
        for upper, status, label in _PS_BANDS:
            if ps_ratio <= upper:
                note = f"P/S = {ps_ratio:.1f}, Fair = 2–10"
                return ValuationMetric(
                    name="P/S",
                    value=ps_ratio,
                    status=status,
                    fair_low=2.0,
                    fair_high=10.0,
                    label=label,
                    note=note,
                )
        return ValuationMetric(
            name="P/S",
            value=ps_ratio,
            status="overvalued",
            fair_low=2.0,
            fair_high=10.0,
            label="Expensive vs on-chain activity",
            note=f"P/S = {ps_ratio:.1f}, Fair = 2–10",
        )

    @staticmethod
    def score_vs_peers(
        symbol: str,
        nvt: float,
        peer_nvt: dict[str, float],
    ) -> ValuationMetric:
        """Rank the coin's NVT against a peer set.

        Args:
            symbol: Current coin ticker.
            nvt: Current coin's NVT ratio.
            peer_nvt: Mapping of peer ticker → NVT ratio.

        Returns:
            :class:`ValuationMetric` showing the peer-relative position.
        """
        if not peer_nvt or nvt <= 0:
            return ValuationMetric(
                name="Peer Comparison",
                value=nvt,
                status="unknown",
                fair_low=0.0,
                fair_high=0.0,
                label="No peer data",
                note="Cannot compare without peer metrics",
            )

        all_nvts = sorted(peer_nvt.values())
        n = len(all_nvts)
        p25 = all_nvts[max(0, int(n * 0.25) - 1)]
        p75 = all_nvts[min(n - 1, int(n * 0.75))]

        peers_str = ", ".join(f"{k}={v:.0f}" for k, v in peer_nvt.items())
        if nvt <= p25:
            status: Status = "undervalued"
            label = "Cheap vs peers"
        elif nvt <= p75:
            status = "fair"
            label = "In line with peers"
        else:
            status = "overvalued"
            label = "Expensive vs peers"

        return ValuationMetric(
            name="Peer Comparison",
            value=nvt,
            status=status,
            fair_low=p25,
            fair_high=p75,
            label=label,
            note=f"Peer NVTs: {peers_str}",
        )

    # ------------------------------------------------------------------
    # Aggregate compute
    # ------------------------------------------------------------------

    def compute(
        self,
        symbol: str,
        nvt: float = 0.0,
        mvrv: float = 0.0,
        ps_ratio: float = 0.0,
        peer_nvt: dict[str, float] | None = None,
    ) -> ValuationResult:
        """Evaluate all available metrics and produce a composite verdict.

        Pass ``0.0`` for any metric where data is unavailable — it will be
        scored as ``"unknown"`` and excluded from the verdict weighting.

        Args:
            symbol: Coin ticker (e.g. ``"BTC"``).
            nvt: NVT ratio.
            mvrv: Raw MVRV ratio (Market Cap / Realized Cap).
            ps_ratio: Price-to-Sales ratio.
            peer_nvt: Peer NVT mapping for relative comparison.

        Returns:
            :class:`ValuationResult` with individual metrics and verdict.
        """
        metrics: list[ValuationMetric] = [
            self.score_nvt(nvt),
            self.score_mvrv(mvrv),
            self.score_ps(ps_ratio),
        ]
        if peer_nvt:
            metrics.append(self.score_vs_peers(symbol, nvt, peer_nvt))

        # Weighted average (exclude unknowns from the count)
        known = [m for m in metrics if m.status != "unknown"]
        if not known:
            return ValuationResult(
                symbol=symbol.upper(),
                timestamp=datetime.now(timezone.utc),
                metrics=metrics,
                verdict="HOLD (insufficient data)",
                overall_status="unknown",
                confidence=0.0,
            )

        total_score = sum(m.score for m in known)
        avg_score = total_score / len(known)

        # Confidence: higher when all metrics agree (low variance)
        import statistics

        scores = [m.score for m in known]
        stddev = statistics.stdev(scores) if len(scores) > 1 else 0.0
        max_stddev = 2.0
        confidence = round(max(0.0, 1.0 - stddev / max(max_stddev, 1e-9)), 2)

        # Map average score → status & verdict
        if avg_score <= -1.5:
            overall: Status = "undervalued"
            verdict = "STRONG BUY"
        elif avg_score <= -0.5:
            overall = "slightly_undervalued"
            verdict = "BUY or accumulate on dips"
        elif avg_score <= 0.5:
            overall = "fair"
            verdict = "HOLD"
        elif avg_score <= 1.5:
            overall = "slightly_overvalued"
            verdict = "HOLD or trim on strength"
        else:
            overall = "overvalued"
            verdict = "SELL or reduce position"

        # Mixed signal qualifier
        has_bull = any(m.score < 0 for m in known)
        has_bear = any(m.score > 0 for m in known)
        if has_bull and has_bear and "HOLD" in verdict:
            verdict = "HOLD or small BUY on dips"

        return ValuationResult(
            symbol=symbol.upper(),
            timestamp=datetime.now(timezone.utc),
            metrics=metrics,
            verdict=verdict,
            overall_status=overall,
            confidence=confidence,
        )

    # ------------------------------------------------------------------
    # Formatter
    # ------------------------------------------------------------------

    @staticmethod
    def format_report(result: ValuationResult) -> str:
        """Format a :class:`ValuationResult` as a human-readable emoji report.

        Matches the output style::

            BTC currently:
            ✅ Slightly undervalued (NVT = 65, Fair = 50-100)
            ✅ Neutral (MVRV = 1.2, Fair = 1.0-1.5)
            ⚠️  Expensive vs on-chain activity (P/S = 4.2)

            Verdict: HOLD or small BUY on dips

        Args:
            result: Valuation result from :meth:`compute`.

        Returns:
            Formatted multi-line string ready for display or Telegram delivery.
        """
        lines = [f"{result.symbol} currently:"]
        for m in result.metrics:
            if m.status == "unknown":
                lines.append(f"❓ {m.name}: {m.label}")
            else:
                lines.append(f"{m.emoji} {m.label} ({m.note})")

        lines.append("")
        lines.append(f"Verdict: {result.verdict}")
        if result.confidence > 0:
            lines.append(
                f"Confidence: {result.confidence:.0%} (signals {'agree' if result.confidence > 0.7 else 'mixed'})"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Convenience helper — compute P/S from raw inputs
# ---------------------------------------------------------------------------


def compute_ps_ratio(
    market_cap_usd: float,
    daily_tx_volume_usd: float,
    annualisation_factor: int = 30,
) -> float:
    """Compute Price-to-Sales ratio from market cap and transaction volume.

    Uses a 30-day rolling window by default (Market Cap / 30-day Tx Volume).
    Pass ``annualisation_factor=365`` to annualise daily volume.

    Args:
        market_cap_usd: Current market cap in USD.
        daily_tx_volume_usd: Average daily on-chain transaction volume in USD.
        annualisation_factor: Multiplier applied to daily volume (30 or 365).

    Returns:
        P/S ratio, or 0.0 if inputs are invalid.
    """
    if daily_tx_volume_usd <= 0 or market_cap_usd <= 0:
        return 0.0
    period_volume = daily_tx_volume_usd * annualisation_factor
    return market_cap_usd / period_volume
