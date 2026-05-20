"""Unit tests for the RiskScorer module."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from core.types import CoinAnalysis
from processing.signals.risk_scorer import (
    RiskResult,
    RiskScorer,
    _label,
    assess_overall_risk,
    calculate_fundamental_risk,
    calculate_liquidity_risk,
    calculate_market_risk,
    calculate_regulatory_risk,
    calculate_technical_risk,
)


def _analysis(**kwargs: Any) -> CoinAnalysis:
    """Build a CoinAnalysis with safe defaults and override with kwargs."""
    defaults: dict[str, Any] = dict(
        symbol="ETH",
        timestamp=datetime.now(timezone.utc),
        price_usd=3000.0,
        market_cap=350e9,
        rsi_14=50.0,
        macd_signal="neutral",
        bb_position=0.5,
        volume_zscore=0.0,
        dev_activity_score=7.0,
        tokenomics_score=6.0,
        github_commits_30d=80,
        market_cap_field=350e9,
        whale_accumulation=False,
        active_addresses_7d=200_000,
        sentiment_composite=0.1,
        news_sentiment=0.0,
        social_volume_24h=5_000,
    )
    defaults.update(kwargs)
    defaults.pop("market_cap_field", None)
    return CoinAnalysis(**defaults)


@pytest.fixture
def scorer() -> RiskScorer:
    return RiskScorer()


# ---------------------------------------------------------------------------
# _label helper
# ---------------------------------------------------------------------------


class TestLabelHelper:
    def test_very_low(self):
        assert _label(1.0) == "Very Low"

    def test_low(self):
        assert _label(3.0) == "Low"

    def test_moderate(self):
        assert _label(5.0) == "Moderate"

    def test_high(self):
        assert _label(7.0) == "High"

    def test_very_high(self):
        assert _label(9.0) == "Very High"

    def test_boundary_low_mod(self):
        assert _label(4.0) == "Moderate"

    def test_boundary_mod_high(self):
        assert _label(6.0) == "High"


# ---------------------------------------------------------------------------
# Technical risk
# ---------------------------------------------------------------------------


class TestTechnicalRisk:
    def test_neutral_conditions_are_low_risk(self, scorer):
        cat = scorer.score_technical(50.0, 0.5, 0.0, "neutral")
        assert cat.score < 5.0

    def test_overbought_rsi_raises_score(self, scorer):
        low = scorer.score_technical(50.0, 0.5, 0.0, "neutral")
        high = scorer.score_technical(82.0, 0.5, 0.0, "neutral")
        assert high.score > low.score

    def test_bearish_macd_raises_score(self, scorer):
        bull = scorer.score_technical(50.0, 0.5, 0.0, "bullish_cross")
        bear = scorer.score_technical(50.0, 0.5, 0.0, "bearish_cross")
        assert bear.score > bull.score

    def test_extreme_volume_raises_score(self, scorer):
        low = scorer.score_technical(50.0, 0.5, 0.5, "neutral")
        high = scorer.score_technical(50.0, 0.5, 4.0, "neutral")
        assert high.score > low.score

    def test_bb_at_upper_band_raises_score(self, scorer):
        mid = scorer.score_technical(50.0, 0.5, 0.0, "neutral")
        edge = scorer.score_technical(50.0, 0.95, 0.0, "neutral")
        assert edge.score > mid.score

    def test_score_within_range(self, scorer):
        cat = scorer.score_technical(80.0, 0.95, 3.5, "bearish_cross")
        assert 0.0 <= cat.score <= 10.0

    def test_factors_not_empty(self, scorer):
        cat = scorer.score_technical(50.0, 0.5, 0.0, "neutral")
        assert len(cat.factors) > 0

    def test_name_is_technical(self, scorer):
        cat = scorer.score_technical(50.0, 0.5, 0.0, "neutral")
        assert cat.name == "Technical"


# ---------------------------------------------------------------------------
# Fundamental risk
# ---------------------------------------------------------------------------


class TestFundamentalRisk:
    def test_high_activity_is_lower_risk(self, scorer):
        strong = scorer.score_fundamental(9.0, 8.0, 150)
        weak = scorer.score_fundamental(2.0, 2.0, 2)
        assert strong.score < weak.score

    def test_high_dev_score_lowers_risk(self, scorer):
        low_dev = scorer.score_fundamental(1.0, 5.0, 50)
        high_dev = scorer.score_fundamental(9.0, 5.0, 50)
        assert high_dev.score < low_dev.score

    def test_good_tokenomics_lowers_risk(self, scorer):
        bad_tok = scorer.score_fundamental(5.0, 1.0, 50)
        good_tok = scorer.score_fundamental(5.0, 9.0, 50)
        assert good_tok.score < bad_tok.score

    def test_high_commits_lowers_risk(self, scorer):
        low_c = scorer.score_fundamental(5.0, 5.0, 1)
        high_c = scorer.score_fundamental(5.0, 5.0, 200)
        assert high_c.score < low_c.score

    def test_zero_commits_not_maximum_risk(self, scorer):
        cat = scorer.score_fundamental(5.0, 5.0, 0)
        assert cat.score < 10.0

    def test_score_within_range(self, scorer):
        cat = scorer.score_fundamental(0.0, 0.0, 0)
        assert 0.0 <= cat.score <= 10.0

    def test_name_is_fundamental(self, scorer):
        cat = scorer.score_fundamental(5.0, 5.0, 50)
        assert cat.name == "Fundamental"


# ---------------------------------------------------------------------------
# Market risk
# ---------------------------------------------------------------------------


class TestMarketRisk:
    def test_large_cap_is_lower_risk(self, scorer):
        large = scorer.score_market(500e9, False, 500_000)
        micro = scorer.score_market(10e6, False, 100)
        assert large.score < micro.score

    def test_whale_accumulation_raises_score(self, scorer):
        no_whale = scorer.score_market(100e9, False, 200_000)
        whale = scorer.score_market(100e9, True, 200_000)
        assert whale.score > no_whale.score

    def test_low_active_addresses_raises_score(self, scorer):
        high_addr = scorer.score_market(50e9, False, 500_000)
        low_addr = scorer.score_market(50e9, False, 1_000)
        assert low_addr.score > high_addr.score

    def test_score_within_range(self, scorer):
        cat = scorer.score_market(0.0, True, 0)
        assert 0.0 <= cat.score <= 10.0

    def test_name_is_market(self, scorer):
        cat = scorer.score_market(100e9, False, 200_000)
        assert cat.name == "Market"


# ---------------------------------------------------------------------------
# Black Swan risk
# ---------------------------------------------------------------------------


class TestBlackSwanRisk:
    def test_positive_sentiment_lowers_risk(self, scorer):
        good = scorer.score_black_swan(0.7, 0.5, 1_000)
        bad = scorer.score_black_swan(-0.7, -0.5, 1_000)
        assert good.score < bad.score

    def test_viral_social_volume_raises_score(self, scorer):
        low = scorer.score_black_swan(0.0, 0.0, 100)
        high = scorer.score_black_swan(0.0, 0.0, 500_000)
        assert high.score > low.score

    def test_systemic_factor_always_present(self, scorer):
        cat = scorer.score_black_swan(0.0, 0.0)
        assert any("systemic" in f or "regulatory" in f for f in cat.factors)

    def test_score_within_range(self, scorer):
        cat = scorer.score_black_swan(-1.0, -1.0, 999_999)
        assert 0.0 <= cat.score <= 10.0

    def test_name_is_black_swan(self, scorer):
        cat = scorer.score_black_swan(0.0, 0.0)
        assert cat.name == "Black Swan"


# ---------------------------------------------------------------------------
# compute — full pipeline from CoinAnalysis
# ---------------------------------------------------------------------------


class TestCompute:
    def test_returns_risk_result(self, scorer):
        result = scorer.compute(_analysis())
        assert isinstance(result, RiskResult)

    def test_symbol_uppercased(self, scorer):
        result = scorer.compute(_analysis(symbol="eth"))
        assert result.symbol == "ETH"

    def test_four_categories_returned(self, scorer):
        result = scorer.compute(_analysis())
        assert len(result.categories) == 4

    def test_category_names(self, scorer):
        result = scorer.compute(_analysis())
        names = {c.name for c in result.categories}
        assert names == {"Technical", "Fundamental", "Market", "Black Swan"}

    def test_overall_score_within_range(self, scorer):
        result = scorer.compute(_analysis())
        assert 0.0 <= result.overall_score <= 10.0

    def test_overall_label_set(self, scorer):
        result = scorer.compute(_analysis())
        assert result.overall_label in (
            "Very Low",
            "Low",
            "Moderate",
            "High",
            "Very High",
        )

    def test_assessment_non_empty(self, scorer):
        result = scorer.compute(_analysis())
        assert len(result.assessment) > 10

    def test_high_risk_profile_scores_higher(self, scorer):
        safe = _analysis(
            rsi_14=50.0,
            bb_position=0.5,
            volume_zscore=0.0,
            macd_signal="bullish_cross",
            dev_activity_score=9.0,
            tokenomics_score=9.0,
            github_commits_30d=200,
            market_cap=500e9,
            whale_accumulation=False,
            active_addresses_7d=1_000_000,
            sentiment_composite=0.5,
            news_sentiment=0.4,
            social_volume_24h=1_000,
        )
        risky = _analysis(
            rsi_14=85.0,
            bb_position=0.95,
            volume_zscore=4.0,
            macd_signal="bearish_cross",
            dev_activity_score=1.0,
            tokenomics_score=1.0,
            github_commits_30d=2,
            market_cap=5e6,
            whale_accumulation=True,
            active_addresses_7d=500,
            sentiment_composite=-0.8,
            news_sentiment=-0.7,
            social_volume_24h=500_000,
        )
        assert scorer.compute(risky).overall_score > scorer.compute(safe).overall_score

    def test_moderate_risk_assessment_contains_medium_term(self, scorer):
        result = scorer.compute(_analysis())
        assert (
            "medium" in result.assessment.lower()
            or "suitable" in result.assessment.lower()
        )

    def test_timestamp_is_set(self, scorer):
        result = scorer.compute(_analysis())
        assert result.timestamp is not None


# ---------------------------------------------------------------------------
# format_report
# ---------------------------------------------------------------------------


class TestFormatReport:
    def test_starts_with_symbol_and_score(self, scorer):
        result = scorer.compute(_analysis(symbol="ETH"))
        report = scorer.format_report(result)
        assert report.startswith("ETH Risk Score:")

    def test_contains_all_four_categories(self, scorer):
        result = scorer.compute(_analysis())
        report = scorer.format_report(result)
        for name in ("Technical", "Fundamental", "Market", "Black Swan"):
            assert name in report

    def test_contains_assessment_line(self, scorer):
        result = scorer.compute(_analysis())
        report = scorer.format_report(result)
        assert "Assessment:" in report

    def test_scores_formatted_as_x_of_10(self, scorer):
        result = scorer.compute(_analysis())
        report = scorer.format_report(result)
        assert "/10" in report

    def test_overall_label_in_header(self, scorer):
        result = scorer.compute(_analysis())
        report = scorer.format_report(result)
        assert result.overall_label in report

    def test_user_example_format(self, scorer):
        # Roughly reproduces the ETH example from the task description
        analysis = _analysis(
            symbol="ETH",
            rsi_14=52.0,
            bb_position=0.45,
            volume_zscore=0.3,
            macd_signal="neutral",
            dev_activity_score=8.0,
            tokenomics_score=7.0,
            github_commits_30d=120,
            market_cap=350e9,
            whale_accumulation=True,
            active_addresses_7d=300_000,
            sentiment_composite=0.1,
            news_sentiment=0.0,
            social_volume_24h=8_000,
        )
        result = scorer.compute(analysis)
        report = scorer.format_report(result)
        # Check structure matches expected format
        assert "ETH Risk Score:" in report
        assert "- Technical:" in report
        assert "- Fundamental:" in report
        assert "- Market:" in report
        assert "- Black Swan:" in report
        assert "Assessment:" in report


# ===========================================================================
# Phase-7 functional API  (0-1 scale)
# ===========================================================================

_VALID_RISK_LEVELS = {"low", "medium", "high", "critical"}

# ---------------------------------------------------------------------------
# calculate_technical_risk
# ---------------------------------------------------------------------------


class TestCalculateTechnicalRisk:
    def test_neutral_conditions_are_low_risk(self):
        score = calculate_technical_risk(50.0, 0.5, 0.0, "neutral")
        assert score < 0.5

    def test_overbought_rsi_increases_risk(self):
        neutral = calculate_technical_risk(50.0, 0.5, 0.0, "neutral")
        overbought = calculate_technical_risk(90.0, 0.5, 0.0, "neutral")
        assert overbought > neutral

    def test_oversold_rsi_increases_risk(self):
        neutral = calculate_technical_risk(50.0, 0.5, 0.0, "neutral")
        oversold = calculate_technical_risk(10.0, 0.5, 0.0, "neutral")
        assert oversold > neutral

    def test_upper_bb_band_increases_risk(self):
        mid = calculate_technical_risk(50.0, 0.5, 0.0, "neutral")
        upper = calculate_technical_risk(50.0, 1.0, 0.0, "neutral")
        assert upper > mid

    def test_lower_bb_band_increases_risk(self):
        mid = calculate_technical_risk(50.0, 0.5, 0.0, "neutral")
        lower = calculate_technical_risk(50.0, 0.0, 0.0, "neutral")
        assert lower > mid

    def test_high_volatility_increases_risk(self):
        low_vol = calculate_technical_risk(50.0, 0.5, 0.5, "neutral")
        high_vol = calculate_technical_risk(50.0, 0.5, 4.0, "neutral")
        assert high_vol > low_vol

    def test_downtrend_increases_risk_vs_uptrend(self):
        up = calculate_technical_risk(50.0, 0.5, 0.0, "uptrend")
        down = calculate_technical_risk(50.0, 0.5, 0.0, "downtrend")
        assert down > up

    def test_uptrend_reduces_risk_vs_neutral(self):
        neutral = calculate_technical_risk(50.0, 0.5, 0.0, "neutral")
        up = calculate_technical_risk(50.0, 0.5, 0.0, "uptrend")
        assert up < neutral

    def test_result_in_0_1_range(self):
        score = calculate_technical_risk(80.0, 0.95, 4.0, "downtrend")
        assert 0.0 <= score <= 1.0

    def test_extreme_rsi_high_is_near_one(self):
        score = calculate_technical_risk(100.0, 1.0, 4.0, "downtrend")
        assert score > 0.7

    def test_perfect_conditions_near_zero(self):
        score = calculate_technical_risk(50.0, 0.5, 0.0, "uptrend")
        assert score < 0.2


# ---------------------------------------------------------------------------
# calculate_fundamental_risk
# ---------------------------------------------------------------------------


class TestCalculateFundamentalRisk:
    def test_high_scores_reduce_risk(self):
        high = calculate_fundamental_risk(200, 9.0, 9.0)
        low = calculate_fundamental_risk(0, 1.0, 1.0)
        assert high < low

    def test_zero_dev_score_gives_high_risk(self):
        score = calculate_fundamental_risk(0, 0.0, 5.0)
        assert score > 0.5

    def test_zero_tokenomics_gives_high_risk(self):
        score = calculate_fundamental_risk(50, 5.0, 0.0)
        assert score > 0.5

    def test_many_commits_reduce_risk(self):
        few = calculate_fundamental_risk(2, 5.0, 5.0)
        many = calculate_fundamental_risk(200, 5.0, 5.0)
        assert many < few

    def test_zero_commits_gives_moderate_default(self):
        score = calculate_fundamental_risk(0, 5.0, 5.0)
        assert 0.0 < score < 1.0

    def test_bear_heavier_than_bull_increases_risk(self):
        balanced = calculate_fundamental_risk(50, 5.0, 5.0, "bull" * 10, "bear" * 10)
        bear_heavy = calculate_fundamental_risk(50, 5.0, 5.0, "b" * 5, "bear" * 20)
        assert bear_heavy > balanced

    def test_no_thesis_neutral_component(self):
        score = calculate_fundamental_risk(50, 5.0, 5.0, "", "")
        assert 0.0 < score < 1.0

    def test_result_in_0_1_range(self):
        score = calculate_fundamental_risk(0, 0.0, 0.0, "x" * 5, "x" * 100)
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# calculate_market_risk
# ---------------------------------------------------------------------------


class TestCalculateMarketRisk:
    def test_large_cap_gives_low_risk(self):
        score = calculate_market_risk(500e9, 50e9, False)
        assert score < 0.5

    def test_micro_cap_gives_high_risk(self):
        score = calculate_market_risk(1e6, 100, False)
        assert score > 0.5

    def test_whale_accumulation_increases_risk(self):
        no_whale = calculate_market_risk(100e9, 10e9, False)
        whale = calculate_market_risk(100e9, 10e9, True)
        assert whale > no_whale

    def test_bearish_sentiment_increases_risk(self):
        bull = calculate_market_risk(10e9, 1e9, False, 0.5, "bullish")
        bear = calculate_market_risk(10e9, 1e9, False, 0.5, "bearish")
        assert bear > bull

    def test_bullish_sentiment_reduces_risk(self):
        neutral = calculate_market_risk(10e9, 1e9, False, 0.5, "neutral")
        bull = calculate_market_risk(10e9, 1e9, False, 0.5, "bullish")
        assert bull < neutral

    def test_high_btc_dominance_increases_risk(self):
        low_dom = calculate_market_risk(10e9, 1e9, False, 0.40)
        high_dom = calculate_market_risk(10e9, 1e9, False, 0.70)
        assert high_dom > low_dom

    def test_high_volume_ratio_reduces_risk(self):
        low_vol = calculate_market_risk(10e9, 100, False)
        high_vol = calculate_market_risk(10e9, 5e9, False)
        assert high_vol < low_vol

    def test_result_in_0_1_range(self):
        score = calculate_market_risk(0.0, 0.0, True, 1.0, "bearish")
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# calculate_liquidity_risk
# ---------------------------------------------------------------------------


class TestCalculateLiquidityRisk:
    def test_high_vol_cap_ratio_gives_low_risk(self):
        score = calculate_liquidity_risk(2e9, 10e9, 20)
        assert score < 0.4

    def test_low_vol_cap_ratio_gives_high_risk(self):
        score = calculate_liquidity_risk(100, 10e9, 1)
        assert score > 0.7

    def test_many_exchanges_reduce_risk(self):
        few = calculate_liquidity_risk(1e9, 10e9, 1)
        many = calculate_liquidity_risk(1e9, 10e9, 15)
        assert many < few

    def test_single_exchange_gives_high_exchange_component(self):
        score = calculate_liquidity_risk(0.0, 0.0, 1)
        assert score > 0.5

    def test_zero_vol_and_cap_gives_moderate_high(self):
        score = calculate_liquidity_risk(0.0, 0.0, 1)
        assert score > 0.5

    def test_ten_plus_exchanges_minimal_component(self):
        many = calculate_liquidity_risk(1e9, 10e9, 10)
        few = calculate_liquidity_risk(1e9, 10e9, 1)
        assert many < few

    def test_result_in_0_1_range(self):
        score = calculate_liquidity_risk(0.0, 0.0, 0)
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# calculate_regulatory_risk
# ---------------------------------------------------------------------------


class TestCalculateRegulatoryRisk:
    def test_xrp_has_higher_base_than_btc(self):
        xrp = calculate_regulatory_risk("XRP")
        btc = calculate_regulatory_risk("BTC")
        assert xrp > btc

    def test_xmr_has_high_regulatory_risk(self):
        score = calculate_regulatory_risk("XMR")
        assert score > 0.5

    def test_bearish_sentiment_increases_risk(self):
        neutral = calculate_regulatory_risk("BTC", "neutral")
        bear = calculate_regulatory_risk("BTC", "bearish")
        assert bear > neutral

    def test_bullish_sentiment_reduces_risk(self):
        neutral = calculate_regulatory_risk("BTC", "neutral")
        bull = calculate_regulatory_risk("BTC", "bullish")
        assert bull < neutral

    def test_result_in_0_1_range(self):
        score = calculate_regulatory_risk("XRP", "bearish")
        assert 0.0 <= score <= 1.0

    def test_lowercase_symbol_treated_same_as_upper(self):
        upper = calculate_regulatory_risk("XRP", "neutral")
        lower = calculate_regulatory_risk("xrp", "neutral")
        assert upper == lower


# ---------------------------------------------------------------------------
# assess_overall_risk
# ---------------------------------------------------------------------------

_REQUIRED_KEYS = {
    "technical_risk",
    "fundamental_risk",
    "market_risk",
    "liquidity_risk",
    "regulatory_risk",
    "overall_risk_score",
    "risk_level",
    "risk_factors",
    "position_size_pct",
    "stop_loss_pct",
    "take_profit_pct",
    "confidence",
}


class TestAssessOverallRisk:
    def _safe_coin(self) -> dict:
        return {
            "symbol": "BTC",
            "rsi_14": 50.0,
            "bb_position": 0.5,
            "volume_zscore": 0.0,
            "macd_signal": "bullish_cross",
            "market_cap": 500e9,
            "dev_activity_score": 9.0,
            "tokenomics_score": 9.0,
            "github_commits_30d": 200,
            "whale_accumulation": False,
            "bull_thesis": "very bullish" * 10,
            "bear_thesis": "bearish",
        }

    def _risky_coin(self) -> dict:
        return {
            "symbol": "SCAM",
            "rsi_14": 90.0,
            "bb_position": 0.98,
            "volume_zscore": 4.0,
            "macd_signal": "bearish_cross",
            "market_cap": 1e6,
            "dev_activity_score": 0.0,
            "tokenomics_score": 0.0,
            "github_commits_30d": 0,
            "whale_accumulation": True,
            "bull_thesis": "b",
            "bear_thesis": "everything is broken" * 20,
        }

    def test_returns_all_required_keys(self):
        result = assess_overall_risk(self._safe_coin())
        assert _REQUIRED_KEYS.issubset(result.keys())

    def test_risk_level_is_valid_label(self):
        result = assess_overall_risk(self._safe_coin())
        assert result["risk_level"] in _VALID_RISK_LEVELS

    def test_overall_risk_score_in_0_1(self):
        result = assess_overall_risk(self._safe_coin())
        assert 0.0 <= result["overall_risk_score"] <= 1.0

    def test_confidence_in_0_1(self):
        result = assess_overall_risk(self._safe_coin())
        assert 0.0 <= result["confidence"] <= 1.0

    def test_position_size_pct_positive(self):
        result = assess_overall_risk(self._safe_coin())
        assert result["position_size_pct"] > 0

    def test_stop_loss_pct_positive(self):
        result = assess_overall_risk(self._safe_coin())
        assert result["stop_loss_pct"] > 0

    def test_take_profit_gt_stop_loss(self):
        result = assess_overall_risk(self._safe_coin())
        assert result["take_profit_pct"] > result["stop_loss_pct"]

    def test_risky_coin_scores_higher_than_safe(self):
        safe = assess_overall_risk(self._safe_coin())
        risky = assess_overall_risk(self._risky_coin())
        assert risky["overall_risk_score"] > safe["overall_risk_score"]

    def test_empty_dict_uses_safe_defaults(self):
        result = assess_overall_risk({})
        assert _REQUIRED_KEYS.issubset(result.keys())
        assert 0.0 <= result["overall_risk_score"] <= 1.0

    def test_xrp_gets_higher_regulatory_contribution(self):
        btc = assess_overall_risk({"symbol": "BTC"})
        xrp = assess_overall_risk({"symbol": "XRP"})
        assert xrp["regulatory_risk"] > btc["regulatory_risk"]

    def test_low_risk_position_size_is_10_pct(self):
        safe = assess_overall_risk(self._safe_coin())
        if safe["risk_level"] == "low":
            assert safe["position_size_pct"] == 10.0

    def test_critical_risk_position_size_is_1_pct(self):
        risky = assess_overall_risk(self._risky_coin())
        if risky["risk_level"] == "critical":
            assert risky["position_size_pct"] == 1.0

    def test_risk_factors_is_non_empty_list(self):
        result = assess_overall_risk(self._risky_coin())
        assert isinstance(result["risk_factors"], list)
        assert len(result["risk_factors"]) > 0

    def test_individual_dimensions_in_0_1(self):
        result = assess_overall_risk(self._safe_coin())
        for key in ("technical_risk", "fundamental_risk", "market_risk",
                    "liquidity_risk", "regulatory_risk"):
            assert 0.0 <= result[key] <= 1.0, f"{key} out of range"

    def test_market_context_used_when_provided(self):
        base = assess_overall_risk({"symbol": "ETH"})
        with_ctx = assess_overall_risk(
            {"symbol": "ETH"},
            {"market_sentiment": "bearish", "btc_dominance": 0.70, "volume_24h": 1e8, "exchanges": 5},
        )
        assert with_ctx["market_risk"] != base["market_risk"]

    def test_take_profit_is_double_stop_loss(self):
        result = assess_overall_risk(self._safe_coin())
        assert result["take_profit_pct"] == pytest.approx(result["stop_loss_pct"] * 2.0)
