"""Rule-based alert detection engine.

Evaluates a sequence of CoinAnalysis records against six alert rules:

  rsi_overbought    — RSI > 75
  rsi_oversold      — RSI < 25
  volume_spike      — |vol_zscore| >= 2.5
  sentiment_spike   — |sentiment_composite| >= 0.6
  whale_accumulation — whale_accumulation == True
  macd_cross        — macd_signal in {bullish_cross, bearish_cross}

Thresholds are module-level constants so callers can override them in
tests without subclassing.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Sequence

from core.logger import get_logger
from core.types import Alert, CoinAnalysis

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Configurable thresholds
# ---------------------------------------------------------------------------

RSI_OVERBOUGHT = 75.0
RSI_OVERSOLD = 25.0
VOLUME_ZSCORE_THRESHOLD = 2.5
SENTIMENT_SPIKE_THRESHOLD = 0.6


class AlertEngine:
    """Evaluates CoinAnalysis records against all alert rules."""

    def evaluate(self, analyses: Sequence[CoinAnalysis]) -> list[Alert]:
        """Run all rules against every CoinAnalysis and collect triggered alerts.

        Args:
            analyses: Sequence of recent CoinAnalysis records.

        Returns:
            List of :class:`~core.types.Alert` objects (may be empty).
        """
        alerts: list[Alert] = []
        for analysis in analyses:
            alerts.extend(self._check_rsi(analysis))
            alerts.extend(self._check_volume(analysis))
            alerts.extend(self._check_sentiment(analysis))
            alerts.extend(self._check_whale(analysis))
            alerts.extend(self._check_macd_cross(analysis))
        return alerts

    # ------------------------------------------------------------------
    # Individual rule checks
    # ------------------------------------------------------------------

    def _check_rsi(self, a: CoinAnalysis) -> list[Alert]:
        if a.rsi_14 > RSI_OVERBOUGHT:
            return [
                self._make_alert(
                    coin=a.symbol,
                    alert_type="rsi_overbought",
                    severity="medium",
                    trigger=a.rsi_14,
                    threshold=RSI_OVERBOUGHT,
                    msg=f"{a.symbol} RSI at {a.rsi_14:.1f} — overbought territory",
                )
            ]
        if a.rsi_14 > 0 and a.rsi_14 < RSI_OVERSOLD:
            return [
                self._make_alert(
                    coin=a.symbol,
                    alert_type="rsi_oversold",
                    severity="medium",
                    trigger=a.rsi_14,
                    threshold=RSI_OVERSOLD,
                    msg=f"{a.symbol} RSI at {a.rsi_14:.1f} — oversold territory",
                )
            ]
        return []

    def _check_volume(self, a: CoinAnalysis) -> list[Alert]:
        if abs(a.volume_zscore) >= VOLUME_ZSCORE_THRESHOLD:
            direction = "above" if a.volume_zscore > 0 else "below"
            severity = "high" if abs(a.volume_zscore) >= 4.0 else "medium"
            return [
                self._make_alert(
                    coin=a.symbol,
                    alert_type="volume_spike",
                    severity=severity,
                    trigger=a.volume_zscore,
                    threshold=VOLUME_ZSCORE_THRESHOLD,
                    msg=(
                        f"{a.symbol} volume {a.volume_zscore:.1f}"
                        f"σ {direction} average"
                    ),
                )
            ]
        return []

    def _check_sentiment(self, a: CoinAnalysis) -> list[Alert]:
        if abs(a.sentiment_composite) >= SENTIMENT_SPIKE_THRESHOLD:
            direction = "positive" if a.sentiment_composite > 0 else "negative"
            return [
                self._make_alert(
                    coin=a.symbol,
                    alert_type="sentiment_spike",
                    severity="medium",
                    trigger=a.sentiment_composite,
                    threshold=SENTIMENT_SPIKE_THRESHOLD,
                    msg=(
                        f"{a.symbol} extreme {direction} sentiment: "
                        f"{a.sentiment_composite:+.2f}"
                    ),
                )
            ]
        return []

    def _check_whale(self, a: CoinAnalysis) -> list[Alert]:
        if a.whale_accumulation:
            return [
                self._make_alert(
                    coin=a.symbol,
                    alert_type="whale_accumulation",
                    severity="high",
                    trigger=1.0,
                    threshold=0.5,
                    msg=f"{a.symbol} whale wallets showing accumulation pattern",
                )
            ]
        return []

    def _check_macd_cross(self, a: CoinAnalysis) -> list[Alert]:
        """Trigger on confirmed MACD crossovers (bullish or bearish)."""
        if a.macd_signal == "bullish_cross":
            return [
                self._make_alert(
                    coin=a.symbol,
                    alert_type="macd_cross",
                    severity="medium",
                    trigger=1.0,
                    threshold=0.5,
                    msg=f"{a.symbol} MACD bullish crossover confirmed",
                )
            ]
        if a.macd_signal == "bearish_cross":
            return [
                self._make_alert(
                    coin=a.symbol,
                    alert_type="macd_cross",
                    severity="medium",
                    trigger=-1.0,
                    threshold=-0.5,
                    msg=f"{a.symbol} MACD bearish crossover confirmed",
                )
            ]
        return []

    # ------------------------------------------------------------------
    # Internal helper
    # ------------------------------------------------------------------

    @staticmethod
    def _make_alert(
        coin: str,
        alert_type: str,
        severity: str,
        trigger: float,
        threshold: float,
        msg: str,
    ) -> Alert:
        logger.info("Alert: %s — %s", coin, msg)
        return Alert(
            id=str(uuid.uuid4()),
            coin=coin,
            alert_type=alert_type,
            severity=severity,
            trigger_value=trigger,
            threshold=threshold,
            message=msg,
            ai_context="",
            timestamp=datetime.now(timezone.utc),
        )
