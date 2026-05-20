"""Unit tests for output/alerts/alert_engine.py."""

from __future__ import annotations

from datetime import datetime, timezone

from core.types import CoinAnalysis
from output.alerts.alert_engine import (
    RSI_OVERBOUGHT,
    RSI_OVERSOLD,
    SENTIMENT_SPIKE_THRESHOLD,
    VOLUME_ZSCORE_THRESHOLD,
    AlertEngine,
)

# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


def _analysis(
    symbol: str = "BTC",
    rsi: float = 50.0,
    vol_z: float = 0.0,
    sentiment: float = 0.0,
    whale: bool = False,
    macd: str = "neutral",
) -> CoinAnalysis:
    return CoinAnalysis(
        symbol=symbol,
        timestamp=datetime.now(timezone.utc),
        price_usd=40000.0,
        market_cap=800e9,
        rsi_14=rsi,
        volume_zscore=vol_z,
        sentiment_composite=sentiment,
        whale_accumulation=whale,
        macd_signal=macd,
    )


# ---------------------------------------------------------------------------
# AlertEngine.evaluate
# ---------------------------------------------------------------------------


class TestAlertEngine:
    def test_no_alerts_for_neutral_coin(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis()])
        assert alerts == []

    def test_empty_analyses_returns_empty(self):
        assert AlertEngine().evaluate([]) == []

    def test_multiple_coins_independent(self):
        engine = AlertEngine()
        alerts = engine.evaluate(
            [
                _analysis("BTC"),
                _analysis("ETH"),
            ]
        )
        assert alerts == []

    def test_alert_id_is_uuid_format(self):
        import re

        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(rsi=RSI_OVERBOUGHT + 1)])
        assert re.match(
            r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
            alerts[0].id,
        )

    def test_alert_timestamp_is_utc(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(rsi=RSI_OVERBOUGHT + 1)])
        assert alerts[0].timestamp.tzinfo == timezone.utc


# ---------------------------------------------------------------------------
# RSI rules
# ---------------------------------------------------------------------------


class TestRsiRules:
    def test_rsi_overbought_triggers(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(rsi=RSI_OVERBOUGHT + 0.1)])
        types = [a.alert_type for a in alerts]
        assert "rsi_overbought" in types

    def test_rsi_overbought_exact_boundary(self):
        engine = AlertEngine()
        # Exactly at threshold — should NOT trigger (strict >)
        alerts = engine.evaluate([_analysis(rsi=RSI_OVERBOUGHT)])
        assert not any(a.alert_type == "rsi_overbought" for a in alerts)

    def test_rsi_oversold_triggers(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(rsi=RSI_OVERSOLD - 0.1)])
        assert any(a.alert_type == "rsi_oversold" for a in alerts)

    def test_rsi_oversold_exact_boundary(self):
        engine = AlertEngine()
        # Exactly at threshold — should NOT trigger (strict <)
        alerts = engine.evaluate([_analysis(rsi=RSI_OVERSOLD)])
        assert not any(a.alert_type == "rsi_oversold" for a in alerts)

    def test_rsi_zero_does_not_trigger_oversold(self):
        # RSI=0 is default/uncomputed — should not trigger a false alert
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(rsi=0.0)])
        assert not any(a.alert_type == "rsi_oversold" for a in alerts)

    def test_rsi_overbought_severity_is_medium(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(rsi=RSI_OVERBOUGHT + 5)])
        overbought = [a for a in alerts if a.alert_type == "rsi_overbought"]
        assert overbought[0].severity == "medium"

    def test_rsi_message_contains_symbol(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis("ETH", rsi=RSI_OVERBOUGHT + 1)])
        assert "ETH" in alerts[0].message


# ---------------------------------------------------------------------------
# Volume spike rule
# ---------------------------------------------------------------------------


class TestVolumeRule:
    def test_positive_spike_triggers(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(vol_z=VOLUME_ZSCORE_THRESHOLD + 0.1)])
        assert any(a.alert_type == "volume_spike" for a in alerts)

    def test_negative_spike_triggers(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(vol_z=-(VOLUME_ZSCORE_THRESHOLD + 0.1))])
        assert any(a.alert_type == "volume_spike" for a in alerts)

    def test_volume_below_threshold_no_alert(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(vol_z=VOLUME_ZSCORE_THRESHOLD - 0.1)])
        assert not any(a.alert_type == "volume_spike" for a in alerts)

    def test_extreme_volume_severity_high(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(vol_z=5.0)])
        vol = [a for a in alerts if a.alert_type == "volume_spike"]
        assert vol[0].severity == "high"

    def test_moderate_volume_severity_medium(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(vol_z=3.0)])
        vol = [a for a in alerts if a.alert_type == "volume_spike"]
        assert vol[0].severity == "medium"


# ---------------------------------------------------------------------------
# Sentiment rule
# ---------------------------------------------------------------------------


class TestSentimentRule:
    def test_positive_sentiment_spike_triggers(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(sentiment=SENTIMENT_SPIKE_THRESHOLD + 0.1)])
        assert any(a.alert_type == "sentiment_spike" for a in alerts)

    def test_negative_sentiment_spike_triggers(self):
        engine = AlertEngine()
        alerts = engine.evaluate(
            [_analysis(sentiment=-(SENTIMENT_SPIKE_THRESHOLD + 0.1))]
        )
        assert any(a.alert_type == "sentiment_spike" for a in alerts)

    def test_neutral_sentiment_no_alert(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(sentiment=0.3)])
        assert not any(a.alert_type == "sentiment_spike" for a in alerts)

    def test_sentiment_message_states_direction(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(sentiment=0.8)])
        assert any(
            "positive" in a.message for a in alerts if a.alert_type == "sentiment_spike"
        )


# ---------------------------------------------------------------------------
# Whale accumulation rule
# ---------------------------------------------------------------------------


class TestWhaleRule:
    def test_whale_accumulation_triggers(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(whale=True)])
        assert any(a.alert_type == "whale_accumulation" for a in alerts)

    def test_no_whale_no_alert(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(whale=False)])
        assert not any(a.alert_type == "whale_accumulation" for a in alerts)

    def test_whale_severity_is_high(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(whale=True)])
        whale = [a for a in alerts if a.alert_type == "whale_accumulation"]
        assert whale[0].severity == "high"


# ---------------------------------------------------------------------------
# MACD cross rule
# ---------------------------------------------------------------------------


class TestMacdCrossRule:
    def test_bullish_cross_triggers(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(macd="bullish_cross")])
        assert any(a.alert_type == "macd_cross" for a in alerts)

    def test_bearish_cross_triggers(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(macd="bearish_cross")])
        assert any(a.alert_type == "macd_cross" for a in alerts)

    def test_neutral_macd_no_alert(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis(macd="neutral")])
        assert not any(a.alert_type == "macd_cross" for a in alerts)

    def test_bullish_cross_message(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis("SOL", macd="bullish_cross")])
        cross = [a for a in alerts if a.alert_type == "macd_cross"]
        assert "bullish" in cross[0].message.lower()

    def test_bearish_cross_message(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis("SOL", macd="bearish_cross")])
        cross = [a for a in alerts if a.alert_type == "macd_cross"]
        assert "bearish" in cross[0].message.lower()


# ---------------------------------------------------------------------------
# Multi-rule / multi-coin
# ---------------------------------------------------------------------------


class TestMultipleAlerts:
    def test_coin_can_trigger_multiple_rules(self):
        engine = AlertEngine()
        # Coin triggers RSI, volume, AND sentiment at once
        alerts = engine.evaluate(
            [
                _analysis(
                    rsi=RSI_OVERBOUGHT + 5,
                    vol_z=VOLUME_ZSCORE_THRESHOLD + 1,
                    sentiment=SENTIMENT_SPIKE_THRESHOLD + 0.1,
                )
            ]
        )
        types = {a.alert_type for a in alerts}
        assert "rsi_overbought" in types
        assert "volume_spike" in types
        assert "sentiment_spike" in types

    def test_multiple_coins_alerts_are_independent(self):
        engine = AlertEngine()
        alerts = engine.evaluate(
            [
                _analysis("BTC", rsi=RSI_OVERBOUGHT + 1),
                _analysis("ETH", vol_z=VOLUME_ZSCORE_THRESHOLD + 1),
            ]
        )
        btc_alerts = [a for a in alerts if a.coin == "BTC"]
        eth_alerts = [a for a in alerts if a.coin == "ETH"]
        assert any(a.alert_type == "rsi_overbought" for a in btc_alerts)
        assert any(a.alert_type == "volume_spike" for a in eth_alerts)

    def test_all_alerts_have_coin_field(self):
        engine = AlertEngine()
        alerts = engine.evaluate([_analysis("BTC", rsi=RSI_OVERBOUGHT + 1, whale=True)])
        assert all(a.coin == "BTC" for a in alerts)
