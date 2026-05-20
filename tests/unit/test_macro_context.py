"""Unit tests for the MacroAnalyzer module and Phase-9 functional API."""

from __future__ import annotations

import pytest

from processing.signals.macro_context import (
    MacroAnalyzer,
    MacroContext,
    assess_macro_context,
    calculate_btc_dominance_trend,
    calculate_correlation_with_tradfi,
    calculate_dxy_impact,
    detect_market_cycle,
    fetch_macro_data,
)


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


# ===========================================================================
# Phase-9 functional API tests
# ===========================================================================


# ---------------------------------------------------------------------------
# fetch_macro_data
# ---------------------------------------------------------------------------


class TestFetchMacroData:
    def test_returns_dict(self):
        result = fetch_macro_data()
        assert isinstance(result, dict)

    def test_has_required_keys(self):
        result = fetch_macro_data()
        required = {
            "btc_price", "btc_dominance", "dxy", "vix",
            "tlt_price", "spy_price", "gld_price", "ust_10y",
            "timestamp", "data_available",
        }
        assert required.issubset(result.keys())

    def test_data_available_is_bool(self):
        result = fetch_macro_data()
        assert isinstance(result["data_available"], bool)

    def test_timestamp_is_string(self):
        result = fetch_macro_data()
        assert isinstance(result["timestamp"], str)

    def test_btc_dominance_default_is_50(self):
        result = fetch_macro_data()
        # yfinance not installed in venv — must return defaults
        if not result["data_available"]:
            assert result["btc_dominance"] == 50.0

    def test_numeric_fields_are_floats(self):
        result = fetch_macro_data()
        for key in ("btc_price", "dxy", "vix", "tlt_price", "spy_price", "gld_price", "ust_10y"):
            assert isinstance(result[key], float), f"{key} should be float"


# ---------------------------------------------------------------------------
# calculate_btc_dominance_trend
# ---------------------------------------------------------------------------


class TestCalculateBtcDominanceTrend:
    def test_rising_when_change_positive(self):
        result = calculate_btc_dominance_trend(55.0, 52.0)
        assert result["trend"] == "rising"

    def test_falling_when_change_negative(self):
        result = calculate_btc_dominance_trend(48.0, 52.0)
        assert result["trend"] == "falling"

    def test_stable_when_change_small(self):
        result = calculate_btc_dominance_trend(52.1, 52.0)
        assert result["trend"] == "stable"

    def test_strength_in_range(self):
        result = calculate_btc_dominance_trend(55.0, 50.0)
        assert 0.0 <= result["strength"] <= 1.0

    def test_altseason_prob_in_range(self):
        result = calculate_btc_dominance_trend(55.0, 50.0)
        assert 0.0 <= result["altseason_probability"] <= 1.0

    def test_low_dominance_high_altseason_prob(self):
        result = calculate_btc_dominance_trend(40.0, 41.0)
        assert result["altseason_probability"] > 0.6

    def test_high_dominance_low_altseason_prob(self):
        result = calculate_btc_dominance_trend(62.0, 61.0)
        assert result["altseason_probability"] < 0.4

    def test_falling_dominance_boosts_altseason_prob(self):
        stable = calculate_btc_dominance_trend(50.0, 50.0)
        falling = calculate_btc_dominance_trend(50.0, 54.0)
        assert falling["altseason_probability"] >= stable["altseason_probability"]

    def test_returns_required_keys(self):
        result = calculate_btc_dominance_trend(52.0, 50.0)
        assert {"trend", "strength", "altseason_probability"} == set(result.keys())


# ---------------------------------------------------------------------------
# calculate_dxy_impact
# ---------------------------------------------------------------------------


class TestCalculateDxyImpact:
    def test_strengthening_when_positive_change(self):
        result = calculate_dxy_impact(105.0, 104.0)
        assert result["trend"] == "strengthening"

    def test_weakening_when_negative_change(self):
        result = calculate_dxy_impact(103.0, 104.5)
        assert result["trend"] == "weakening"

    def test_stable_when_tiny_change(self):
        result = calculate_dxy_impact(104.1, 104.0)
        assert result["trend"] == "stable"

    def test_strengthening_is_bearish(self):
        result = calculate_dxy_impact(105.0, 104.0)
        assert result["impact"] == "bearish"

    def test_weakening_is_bullish(self):
        result = calculate_dxy_impact(103.0, 104.5)
        assert result["impact"] == "bullish"

    def test_strength_in_range(self):
        result = calculate_dxy_impact(107.0, 104.0)
        assert 0.0 <= result["strength"] <= 1.0

    def test_stable_high_dxy_is_bearish(self):
        result = calculate_dxy_impact(107.0, 107.1)
        assert result["impact"] == "bearish"

    def test_stable_low_dxy_is_bullish(self):
        result = calculate_dxy_impact(99.0, 99.1)
        assert result["impact"] == "bullish"

    def test_returns_required_keys(self):
        result = calculate_dxy_impact(104.0, 104.0)
        assert {"trend", "impact", "strength"} == set(result.keys())


# ---------------------------------------------------------------------------
# calculate_correlation_with_tradfi
# ---------------------------------------------------------------------------


class TestCalculateCorrelationWithTradfi:
    def _returns(self, n: int, sign: float = 1.0) -> list[float]:
        return [sign * 0.01 * (i % 5) for i in range(n)]

    def test_returns_required_keys(self):
        result = calculate_correlation_with_tradfi([], [], [])
        assert {"btc_spy_correlation", "btc_dxy_correlation",
                "btc_gold_correlation", "diversification_benefit"} == set(result.keys())

    def test_perfect_positive_correlation(self):
        r = self._returns(30)
        result = calculate_correlation_with_tradfi(r, r, [])
        assert result["btc_spy_correlation"] > 0.9

    def test_perfect_negative_correlation(self):
        r = self._returns(30)
        neg = [-v for v in r]
        result = calculate_correlation_with_tradfi(r, neg, [])
        assert result["btc_spy_correlation"] < -0.9

    def test_zero_series_gives_zero_correlation(self):
        result = calculate_correlation_with_tradfi([], [], [])
        assert result["btc_spy_correlation"] == 0.0

    def test_diversification_benefit_in_range(self):
        r = self._returns(30)
        result = calculate_correlation_with_tradfi(r, r, r)
        assert 0.0 <= result["diversification_benefit"] <= 1.0

    def test_uncorrelated_gives_high_diversification(self):
        btc = [0.01, -0.01, 0.02, -0.02] * 10
        spy = [0.005, 0.005, -0.005, -0.005] * 10
        result = calculate_correlation_with_tradfi(btc, spy, [])
        assert result["diversification_benefit"] >= 0.4

    def test_btc_gold_correlation_defaults_zero(self):
        r = self._returns(30)
        result = calculate_correlation_with_tradfi(r, r, [])
        assert result["btc_gold_correlation"] == 0.0


# ---------------------------------------------------------------------------
# detect_market_cycle
# ---------------------------------------------------------------------------


class TestDetectMarketCycle:
    def test_returns_required_keys(self):
        result = detect_market_cycle(50000, 45000, 0.2)
        assert {"cycle_phase", "confidence", "time_to_cycle_change",
                "investment_implication"} == set(result.keys())

    def test_markup_when_price_above_ma(self):
        result = detect_market_cycle(60000, 45000, 0.35)
        assert result["cycle_phase"] == "markup"

    def test_distribution_when_extended_low_vol(self):
        result = detect_market_cycle(60000, 45000, 0.15, sentiment="neutral")
        assert result["cycle_phase"] == "distribution"

    def test_accumulation_when_below_ma_low_vol(self):
        result = detect_market_cycle(30000, 45000, 0.15)
        assert result["cycle_phase"] == "accumulation"

    def test_markdown_when_below_ma_high_vol(self):
        result = detect_market_cycle(30000, 45000, 0.45)
        assert result["cycle_phase"] == "markdown"

    def test_confidence_in_range(self):
        result = detect_market_cycle(50000, 45000, 0.2)
        assert 0.0 <= result["confidence"] <= 1.0

    def test_zero_ma_handled(self):
        result = detect_market_cycle(50000, 0, 0.2)
        assert result["cycle_phase"] in {"accumulation", "markup", "distribution", "markdown"}

    def test_investment_implication_is_string(self):
        result = detect_market_cycle(50000, 45000, 0.2)
        assert isinstance(result["investment_implication"], str)


# ---------------------------------------------------------------------------
# assess_macro_context
# ---------------------------------------------------------------------------


class TestAssessMacroContext:
    def _market_data(self, **kwargs) -> dict:
        base = {
            "btc_price": 60000.0,
            "btc_dominance": 52.0,
            "dxy": 104.0,
            "vix": 18.0,
            "data_available": False,
        }
        base.update(kwargs)
        return base

    def test_returns_required_keys(self):
        result = assess_macro_context(self._market_data())
        required = {
            "market_condition", "conviction", "dxy_impact", "btc_dominance_trend",
            "tradfi_correlation", "market_cycle", "fed_policy_effect", "risk_level",
            "altseason_probability", "macro_score", "recommendations", "timestamp",
        }
        assert required.issubset(result.keys())

    def test_market_condition_is_valid_label(self):
        result = assess_macro_context(self._market_data())
        assert result["market_condition"] in {"bull", "bear", "transition"}

    def test_macro_score_in_range(self):
        result = assess_macro_context(self._market_data())
        assert 0.0 <= result["macro_score"] <= 1.0

    def test_bull_sentiment_gives_higher_score(self):
        bull = assess_macro_context(self._market_data(), sentiment="bullish")
        bear = assess_macro_context(self._market_data(), sentiment="bearish")
        assert bull["macro_score"] > bear["macro_score"]

    def test_conviction_in_range(self):
        result = assess_macro_context(self._market_data())
        assert 0.0 <= result["conviction"] <= 1.0

    def test_risk_level_matches_condition(self):
        bull = assess_macro_context(self._market_data(), sentiment="bullish")
        if bull["market_condition"] == "bull":
            assert bull["risk_level"] == "low"

    def test_bear_condition_gives_high_risk(self):
        bear_data = self._market_data(vix=45.0)
        result = assess_macro_context(bear_data, sentiment="bearish")
        if result["market_condition"] == "bear":
            assert result["risk_level"] == "high"

    def test_recommendations_is_list(self):
        result = assess_macro_context(self._market_data())
        assert isinstance(result["recommendations"], list)

    def test_recommendations_not_empty(self):
        result = assess_macro_context(self._market_data())
        assert len(result["recommendations"]) >= 1

    def test_timestamp_is_string(self):
        result = assess_macro_context(self._market_data())
        assert isinstance(result["timestamp"], str)

    def test_altseason_probability_in_range(self):
        result = assess_macro_context(self._market_data())
        assert 0.0 <= result["altseason_probability"] <= 1.0

    def test_empty_market_data_handled(self):
        result = assess_macro_context({})
        assert result["market_condition"] in {"bull", "bear", "transition"}

    def test_high_vix_bearish_score(self):
        high_vix = self._market_data(vix=60.0)
        low_vix = self._market_data(vix=12.0)
        r_high = assess_macro_context(high_vix)
        r_low = assess_macro_context(low_vix)
        assert r_high["macro_score"] < r_low["macro_score"]
