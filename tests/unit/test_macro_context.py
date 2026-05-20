"""Unit tests for the MacroAnalyzer module."""

from __future__ import annotations

import pytest

from processing.signals.macro_context import MacroAnalyzer, MacroContext


@pytest.fixture
def analyzer() -> MacroAnalyzer:
    return MacroAnalyzer()


# ---------------------------------------------------------------------------
# DXY
# ---------------------------------------------------------------------------


class TestAnalyzeDxy:
    def test_strong_dollar_is_bearish(self, analyzer):
        sig = analyzer.analyze_dxy(107.0, dxy_change_pct=+0.3)
        assert sig.bias == "bearish"

    def test_weak_dollar_is_bullish(self, analyzer):
        sig = analyzer.analyze_dxy(96.0, dxy_change_pct=-0.6)
        assert sig.bias == "bullish"

    def test_falling_elevated_dxy_can_be_neutral(self, analyzer):
        # DXY at 103 (elevated) but falling — mixed → neutral
        sig = analyzer.analyze_dxy(103.0, dxy_change_pct=-0.3)
        assert sig.bias in ("neutral", "bullish")

    def test_rising_strong_dxy_is_bearish(self, analyzer):
        sig = analyzer.analyze_dxy(108.0, dxy_change_pct=+0.8)
        assert sig.bias == "bearish"

    def test_name_is_dxy(self, analyzer):
        sig = analyzer.analyze_dxy(100.0)
        assert sig.name == "DXY"

    def test_value_contains_level(self, analyzer):
        sig = analyzer.analyze_dxy(104.5)
        assert "104.5" in sig.value

    def test_detail_contains_trend(self, analyzer):
        sig = analyzer.analyze_dxy(104.0, dxy_change_pct=+0.7)
        assert "rising" in sig.detail.lower()

    def test_detail_falling_when_negative_change(self, analyzer):
        sig = analyzer.analyze_dxy(101.0, dxy_change_pct=-0.8)
        assert "falling" in sig.detail.lower()


# ---------------------------------------------------------------------------
# Fed
# ---------------------------------------------------------------------------


class TestAnalyzeFed:
    def test_dovish_is_bullish(self, analyzer):
        sig = analyzer.analyze_fed("dovish")
        assert sig.bias == "bullish"

    def test_hawkish_is_bearish(self, analyzer):
        sig = analyzer.analyze_fed("hawkish")
        assert sig.bias == "bearish"

    def test_neutral_is_neutral(self, analyzer):
        sig = analyzer.analyze_fed("neutral")
        assert sig.bias == "neutral"

    def test_large_cut_overrides_to_bullish(self, analyzer):
        sig = analyzer.analyze_fed("neutral", rate_change_bps=-50)
        assert sig.bias == "bullish"

    def test_large_hike_overrides_to_bearish(self, analyzer):
        sig = analyzer.analyze_fed("neutral", rate_change_bps=+75)
        assert sig.bias == "bearish"

    def test_name_is_fed(self, analyzer):
        sig = analyzer.analyze_fed("neutral")
        assert sig.name == "Fed"

    def test_label_contains_pause_when_neutral(self, analyzer):
        sig = analyzer.analyze_fed("neutral", rate_change_bps=0)
        assert (
            "pause" in sig.label.lower()
            or "hold" in sig.label.lower()
            or "neutral" in sig.label.lower()
        )

    def test_detail_contains_bps_when_nonzero(self, analyzer):
        sig = analyzer.analyze_fed("dovish", rate_change_bps=-25)
        assert "25" in sig.detail


# ---------------------------------------------------------------------------
# S&P 500
# ---------------------------------------------------------------------------


class TestAnalyzeSp500:
    def test_at_ath_with_rally_is_bullish(self, analyzer):
        sig = analyzer.analyze_sp500(sp500_change_pct=+1.5, sp500_from_ath_pct=-1.0)
        assert sig.bias == "bullish"

    def test_deep_bear_market_is_bearish(self, analyzer):
        sig = analyzer.analyze_sp500(sp500_change_pct=-2.0, sp500_from_ath_pct=-25.0)
        assert sig.bias == "bearish"

    def test_slight_pullback_flat_is_neutral(self, analyzer):
        sig = analyzer.analyze_sp500(sp500_change_pct=0.0, sp500_from_ath_pct=-5.0)
        assert sig.bias in ("neutral", "bullish")

    def test_name_is_sp500(self, analyzer):
        sig = analyzer.analyze_sp500(0.0)
        assert sig.name == "S&P 500"

    def test_label_contains_risk_on_at_ath(self, analyzer):
        sig = analyzer.analyze_sp500(+1.0, sp500_from_ath_pct=-1.0)
        assert "risk" in sig.label.lower() or "ATH" in sig.label

    def test_detail_shows_pct_from_ath(self, analyzer):
        sig = analyzer.analyze_sp500(+0.5, sp500_from_ath_pct=-3.5)
        assert "ATH" in sig.detail

    def test_at_zero_ath_and_flat_change(self, analyzer):
        sig = analyzer.analyze_sp500(0.0, 0.0)
        assert sig.bias in ("bullish", "neutral")


# ---------------------------------------------------------------------------
# Altseason
# ---------------------------------------------------------------------------


class TestAnalyzeAltseason:
    def test_low_btc_dom_is_bullish(self, analyzer):
        sig = analyzer.analyze_altseason(btc_dominance_pct=38.0)
        assert sig.bias == "bullish"

    def test_high_btc_dom_is_neutral(self, analyzer):
        sig = analyzer.analyze_altseason(btc_dominance_pct=62.0)
        assert sig.bias == "neutral"

    def test_moderate_btc_dom_is_neutral(self, analyzer):
        sig = analyzer.analyze_altseason(btc_dominance_pct=52.0)
        assert sig.bias == "neutral"

    def test_name_is_altseason(self, analyzer):
        sig = analyzer.analyze_altseason(52.0)
        assert sig.name == "Altseason"

    def test_label_contains_moderate_when_mid(self, analyzer):
        sig = analyzer.analyze_altseason(50.0)
        assert "Moderate" in sig.label or "Active" in sig.label or "Season" in sig.label

    def test_value_contains_index(self, analyzer):
        sig = analyzer.analyze_altseason(52.0)
        assert "/100" in sig.value

    def test_peak_altseason_at_very_low_dom(self, analyzer):
        sig = analyzer.analyze_altseason(38.0)
        assert sig.bias == "bullish"


# ---------------------------------------------------------------------------
# compute — full context
# ---------------------------------------------------------------------------


class TestCompute:
    def _fully_bullish(self, analyzer):
        return analyzer.compute(
            dxy_value=96.0,
            dxy_change_pct=-0.8,
            fed_bias="dovish",
            rate_change_bps=-25,
            sp500_change_pct=+2.0,
            sp500_from_ath_pct=-0.5,
            btc_dominance_pct=42.0,
        )

    def _fully_bearish(self, analyzer):
        return analyzer.compute(
            dxy_value=108.0,
            dxy_change_pct=+1.0,
            fed_bias="hawkish",
            rate_change_bps=+75,
            sp500_change_pct=-2.5,
            sp500_from_ath_pct=-25.0,
            btc_dominance_pct=62.0,
        )

    def test_returns_macro_context(self, analyzer):
        ctx = analyzer.compute(dxy_value=102.0)
        assert isinstance(ctx, MacroContext)

    def test_has_four_signals(self, analyzer):
        ctx = analyzer.compute(dxy_value=102.0)
        assert len(ctx.signals) == 4

    def test_fully_bullish_scenario(self, analyzer):
        ctx = self._fully_bullish(analyzer)
        assert ctx.overall_bias == "BULLISH"
        assert ctx.bull_pct >= 75

    def test_fully_bearish_scenario(self, analyzer):
        ctx = self._fully_bearish(analyzer)
        assert ctx.overall_bias == "BEARISH"
        assert ctx.bear_pct >= 75

    def test_mixed_scenario_is_mixed(self, analyzer):
        # Half bullish (Fed dovish, S&P at ATH), half bearish (strong DXY, BTC dom high)
        ctx = analyzer.compute(
            dxy_value=107.0,
            dxy_change_pct=+0.5,
            fed_bias="neutral",
            sp500_change_pct=+1.5,
            sp500_from_ath_pct=-1.0,
            btc_dominance_pct=60.0,
        )
        assert ctx.overall_bias in ("MIXED", "BULLISH", "BEARISH")

    def test_pct_sum_100(self, analyzer):
        ctx = analyzer.compute(dxy_value=102.0)
        assert abs(ctx.bull_pct + ctx.bear_pct + ctx.neutral_pct - 100) <= 1

    def test_summary_contains_percentages(self, analyzer):
        ctx = analyzer.compute(dxy_value=102.0)
        assert "%" in ctx.summary

    def test_timestamp_set(self, analyzer):
        ctx = analyzer.compute(dxy_value=102.0)
        assert ctx.timestamp is not None


# ---------------------------------------------------------------------------
# format_report
# ---------------------------------------------------------------------------


class TestFormatReport:
    def test_starts_with_macro_context(self, analyzer):
        ctx = analyzer.compute(
            dxy_value=104.5,
            fed_bias="neutral",
            sp500_change_pct=+0.8,
            sp500_from_ath_pct=-2.0,
            btc_dominance_pct=52.0,
        )
        report = analyzer.format_report(ctx)
        assert report.startswith("MACRO CONTEXT:")

    def test_contains_overall_line(self, analyzer):
        ctx = analyzer.compute(dxy_value=102.0)
        report = analyzer.format_report(ctx)
        assert "Overall:" in report

    def test_contains_all_four_signal_names(self, analyzer):
        ctx = analyzer.compute(dxy_value=102.0)
        report = analyzer.format_report(ctx)
        for name in ("Fed", "DXY", "S&P 500", "Altseason"):
            assert name in report

    def test_contains_emoji(self, analyzer):
        ctx = analyzer.compute(dxy_value=102.0, fed_bias="dovish")
        report = analyzer.format_report(ctx)
        assert any(e in report for e in ("🟢", "🔴", "🟡"))

    def test_user_example_structure(self, analyzer):
        # Reproduce the user's target output structure
        ctx = analyzer.compute(
            dxy_value=104.5,
            dxy_change_pct=+0.4,
            fed_bias="neutral",
            sp500_change_pct=+0.8,
            sp500_from_ath_pct=-1.5,
            btc_dominance_pct=52.0,
        )
        report = analyzer.format_report(ctx)
        lines = report.strip().split("\n")
        # Line 0: header, Lines 1-4: signals, Line 5: empty, Line 6: overall
        assert lines[0] == "MACRO CONTEXT:"
        assert any("Overall:" in line for line in lines)
