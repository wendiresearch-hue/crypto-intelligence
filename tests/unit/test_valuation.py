"""Unit tests for the ValuationScorer module."""

from __future__ import annotations

import pytest

from processing.signals.valuation import (
    ValuationResult,
    ValuationScorer,
    compute_ps_ratio,
)


@pytest.fixture
def scorer() -> ValuationScorer:
    return ValuationScorer()


# ---------------------------------------------------------------------------
# NVT scoring
# ---------------------------------------------------------------------------


class TestScoreNvt:
    def test_undervalued_below_28(self, scorer):
        m = scorer.score_nvt(20.0)
        assert m.status == "undervalued"

    def test_slightly_undervalued_28_to_50(self, scorer):
        m = scorer.score_nvt(40.0)
        assert m.status == "slightly_undervalued"

    def test_fair_in_50_100(self, scorer):
        m = scorer.score_nvt(65.0)
        assert m.status == "fair"

    def test_slightly_overvalued_100_to_150(self, scorer):
        m = scorer.score_nvt(120.0)
        assert m.status == "slightly_overvalued"

    def test_overvalued_above_150(self, scorer):
        m = scorer.score_nvt(200.0)
        assert m.status == "overvalued"

    def test_zero_returns_unknown(self, scorer):
        m = scorer.score_nvt(0.0)
        assert m.status == "unknown"

    def test_negative_returns_unknown(self, scorer):
        m = scorer.score_nvt(-5.0)
        assert m.status == "unknown"

    def test_fair_range_returned_correctly(self, scorer):
        m = scorer.score_nvt(65.0)
        assert m.fair_low == 50.0
        assert m.fair_high == 100.0

    def test_note_contains_value(self, scorer):
        m = scorer.score_nvt(65.0)
        assert "65" in m.note


# ---------------------------------------------------------------------------
# MVRV scoring
# ---------------------------------------------------------------------------


class TestScoreMvrv:
    def test_heavily_undervalued_below_0_8(self, scorer):
        m = scorer.score_mvrv(0.5)
        assert m.status == "undervalued"

    def test_undervalued_0_8_to_1(self, scorer):
        m = scorer.score_mvrv(0.9)
        assert m.status == "slightly_undervalued"

    def test_fair_1_to_3_5(self, scorer):
        m = scorer.score_mvrv(1.2)
        assert m.status == "fair"

    def test_overvalued_3_5_to_6(self, scorer):
        m = scorer.score_mvrv(4.5)
        assert m.status == "slightly_overvalued"

    def test_extremely_overvalued_above_6(self, scorer):
        m = scorer.score_mvrv(7.0)
        assert m.status == "overvalued"

    def test_zero_returns_unknown(self, scorer):
        m = scorer.score_mvrv(0.0)
        assert m.status == "unknown"

    def test_note_shows_mvrv_value(self, scorer):
        m = scorer.score_mvrv(1.2)
        assert "1.20" in m.note


# ---------------------------------------------------------------------------
# P/S scoring
# ---------------------------------------------------------------------------


class TestScorePs:
    def test_undervalued_below_2(self, scorer):
        m = scorer.score_ps(1.0)
        assert m.status == "undervalued"

    def test_fair_2_to_10(self, scorer):
        m = scorer.score_ps(5.0)
        assert m.status == "fair"

    def test_slightly_overvalued_10_to_20(self, scorer):
        m = scorer.score_ps(15.0)
        assert m.status == "slightly_overvalued"

    def test_overvalued_above_20(self, scorer):
        m = scorer.score_ps(25.0)
        assert m.status == "overvalued"

    def test_zero_returns_unknown(self, scorer):
        m = scorer.score_ps(0.0)
        assert m.status == "unknown"


# ---------------------------------------------------------------------------
# Peer comparison
# ---------------------------------------------------------------------------


class TestScoreVsPeers:
    _peers = {"ETH": 40.0, "SOL": 30.0, "ADA": 55.0, "DOT": 80.0}

    def test_cheap_vs_peers(self, scorer):
        # BTC NVT = 15 → below 25th percentile
        m = scorer.score_vs_peers("BTC", 15.0, self._peers)
        assert m.status == "undervalued"

    def test_in_line_with_peers(self, scorer):
        # BTC NVT = 45 → middle range
        m = scorer.score_vs_peers("BTC", 45.0, self._peers)
        assert m.status == "fair"

    def test_expensive_vs_peers(self, scorer):
        # BTC NVT = 90 → above 75th percentile
        m = scorer.score_vs_peers("BTC", 90.0, self._peers)
        assert m.status == "overvalued"

    def test_empty_peers_returns_unknown(self, scorer):
        m = scorer.score_vs_peers("BTC", 65.0, {})
        assert m.status == "unknown"

    def test_zero_nvt_returns_unknown(self, scorer):
        m = scorer.score_vs_peers("BTC", 0.0, self._peers)
        assert m.status == "unknown"


# ---------------------------------------------------------------------------
# Compute — aggregate verdict
# ---------------------------------------------------------------------------


class TestCompute:
    def test_returns_valuation_result(self, scorer):
        result = scorer.compute("BTC", nvt=65.0, mvrv=1.2, ps_ratio=4.2)
        assert isinstance(result, ValuationResult)

    def test_symbol_uppercased(self, scorer):
        result = scorer.compute("btc", nvt=65.0)
        assert result.symbol == "BTC"

    def test_hold_verdict_on_mixed_signals(self, scorer):
        # NVT=65 (fair), MVRV=1.2 (fair), P/S=4.2 (fair)
        result = scorer.compute("BTC", nvt=65.0, mvrv=1.2, ps_ratio=4.2)
        assert "HOLD" in result.verdict

    def test_buy_verdict_when_all_undervalued(self, scorer):
        result = scorer.compute("BTC", nvt=10.0, mvrv=0.5, ps_ratio=1.0)
        assert "BUY" in result.verdict or "STRONG" in result.verdict

    def test_sell_verdict_when_all_overvalued(self, scorer):
        result = scorer.compute("BTC", nvt=200.0, mvrv=7.0, ps_ratio=25.0)
        assert "SELL" in result.verdict or "HOLD" in result.verdict

    def test_confidence_high_when_signals_agree(self, scorer):
        result = scorer.compute("BTC", nvt=10.0, mvrv=0.5, ps_ratio=1.0)
        assert result.confidence > 0.5

    def test_confidence_low_when_signals_mixed(self, scorer):
        # Undervalued NVT, overvalued MVRV
        result = scorer.compute("BTC", nvt=10.0, mvrv=7.0, ps_ratio=25.0)
        assert result.confidence < 0.9

    def test_no_data_returns_insufficient_verdict(self, scorer):
        result = scorer.compute("BTC")
        assert (
            "insufficient" in result.verdict.lower()
            or result.overall_status == "unknown"
        )

    def test_peer_nvt_included_when_provided(self, scorer):
        result = scorer.compute("BTC", nvt=65.0, peer_nvt={"ETH": 40.0, "SOL": 30.0})
        names = [m.name for m in result.metrics]
        assert "Peer Comparison" in names

    def test_metrics_list_has_3_items_without_peers(self, scorer):
        result = scorer.compute("BTC", nvt=65.0, mvrv=1.2, ps_ratio=4.2)
        assert len(result.metrics) == 3

    def test_metrics_list_has_4_items_with_peers(self, scorer):
        result = scorer.compute("BTC", nvt=65.0, peer_nvt={"ETH": 40.0})
        assert len(result.metrics) == 4


# ---------------------------------------------------------------------------
# format_report
# ---------------------------------------------------------------------------


class TestFormatReport:
    def test_starts_with_symbol(self, scorer):
        result = scorer.compute("BTC", nvt=65.0, mvrv=1.2, ps_ratio=4.2)
        report = scorer.format_report(result)
        assert report.startswith("BTC currently:")

    def test_contains_verdict(self, scorer):
        result = scorer.compute("BTC", nvt=65.0, mvrv=1.2, ps_ratio=4.2)
        report = scorer.format_report(result)
        assert "Verdict:" in report

    def test_contains_emoji(self, scorer):
        result = scorer.compute("BTC", nvt=65.0, mvrv=1.2, ps_ratio=4.2)
        report = scorer.format_report(result)
        assert any(e in report for e in ("✅", "⚠️", "❌", "❓"))

    def test_user_example_output(self, scorer):
        # Reproduces the exact scenario from CLAUDE.md
        result = scorer.compute("BTC", nvt=65.0, mvrv=1.2, ps_ratio=4.2)
        report = scorer.format_report(result)
        assert "BTC currently:" in report
        assert "Verdict:" in report
        # All three metrics should appear
        for name in ("NVT", "MVRV", "P/S"):
            assert name in report


# ---------------------------------------------------------------------------
# compute_ps_ratio helper
# ---------------------------------------------------------------------------


class TestComputePsRatio:
    def test_basic_calculation(self):
        # market_cap = 30 × daily_volume → P/S = 1.0
        ratio = compute_ps_ratio(30_000_000_000, 1_000_000_000, annualisation_factor=30)
        assert ratio == pytest.approx(1.0)

    def test_zero_volume_returns_zero(self):
        assert compute_ps_ratio(1e9, 0.0) == 0.0

    def test_zero_market_cap_returns_zero(self):
        assert compute_ps_ratio(0.0, 1e9) == 0.0

    def test_annualisation_factor_365(self):
        # annual revenue = 10B, market cap = 100B → P/S = 10
        ratio = compute_ps_ratio(100e9, 10e9 / 365, annualisation_factor=365)
        assert ratio == pytest.approx(10.0, rel=1e-3)


# ===========================================================================
# Phase-6 functional API — calculate_* and assess_valuation
# ===========================================================================

from processing.signals.valuation import (  # noqa: E402
    assess_valuation,
    calculate_mvrv_ratio,
    calculate_nvt_ratio,
    calculate_ps_ratio,
)

# ---------------------------------------------------------------------------
# calculate_nvt_ratio
# ---------------------------------------------------------------------------


class TestCalculateNvtRatio:
    def test_basic_ratio(self):
        # NVT = 800B / 8B = 100
        assert calculate_nvt_ratio(800e9, 8e9) == pytest.approx(100.0)

    def test_undervalued_range(self):
        # NVT = 25 → well below 50 threshold
        assert calculate_nvt_ratio(25e9, 1e9) == pytest.approx(25.0)

    def test_overvalued_range(self):
        # NVT = 200 → above 100 threshold
        assert calculate_nvt_ratio(200e9, 1e9) == pytest.approx(200.0)

    def test_zero_market_cap_returns_zero(self):
        assert calculate_nvt_ratio(0.0, 1e9) == 0.0

    def test_zero_transaction_volume_returns_zero(self):
        assert calculate_nvt_ratio(1e9, 0.0) == 0.0

    def test_negative_market_cap_returns_zero(self):
        assert calculate_nvt_ratio(-1e9, 1e9) == 0.0

    def test_negative_volume_returns_zero(self):
        assert calculate_nvt_ratio(1e9, -500.0) == 0.0

    def test_both_zero_returns_zero(self):
        assert calculate_nvt_ratio(0.0, 0.0) == 0.0

    def test_very_small_volume_gives_large_nvt(self):
        nvt = calculate_nvt_ratio(1e9, 1.0)
        assert nvt == pytest.approx(1e9)


# ---------------------------------------------------------------------------
# calculate_mvrv_ratio
# ---------------------------------------------------------------------------


class TestCalculateMvrvRatio:
    def test_basic_ratio(self):
        # MVRV = 1.5 (fair/overvalued boundary)
        assert calculate_mvrv_ratio(150e9, 100e9) == pytest.approx(1.5)

    def test_undervalued_mvrv(self):
        # MVRV < 1.0 → holders at a loss
        ratio = calculate_mvrv_ratio(80e9, 100e9)
        assert ratio == pytest.approx(0.8)

    def test_fair_value_mvrv(self):
        # MVRV = 1.2 → fair value range
        assert calculate_mvrv_ratio(120e9, 100e9) == pytest.approx(1.2)

    def test_overvalued_mvrv(self):
        # MVRV = 2.0 → overvalued
        assert calculate_mvrv_ratio(200e9, 100e9) == pytest.approx(2.0)

    def test_zero_market_cap_returns_one(self):
        assert calculate_mvrv_ratio(0.0, 100e9) == pytest.approx(1.0)

    def test_zero_realized_cap_returns_one(self):
        assert calculate_mvrv_ratio(100e9, 0.0) == pytest.approx(1.0)

    def test_negative_inputs_return_one(self):
        assert calculate_mvrv_ratio(-1e9, 1e9) == pytest.approx(1.0)
        assert calculate_mvrv_ratio(1e9, -1e9) == pytest.approx(1.0)

    def test_equal_caps_returns_one(self):
        assert calculate_mvrv_ratio(100e9, 100e9) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# calculate_ps_ratio
# ---------------------------------------------------------------------------


class TestCalculatePsRatio:
    def test_basic_ratio(self):
        # P/S = 800B / 40B = 20
        assert calculate_ps_ratio(800e9, 40e9) == pytest.approx(20.0)

    def test_undervalued_ps(self):
        # P/S = 2 → undervalued (high trading activity)
        assert calculate_ps_ratio(20e9, 10e9) == pytest.approx(2.0)

    def test_overvalued_ps(self):
        # P/S = 25 → overvalued
        assert calculate_ps_ratio(25e9, 1e9) == pytest.approx(25.0)

    def test_zero_market_cap_returns_zero(self):
        assert calculate_ps_ratio(0.0, 1e9) == 0.0

    def test_zero_volume_returns_zero(self):
        assert calculate_ps_ratio(1e9, 0.0) == 0.0

    def test_negative_market_cap_returns_zero(self):
        assert calculate_ps_ratio(-1e9, 1e9) == 0.0

    def test_negative_volume_returns_zero(self):
        assert calculate_ps_ratio(1e9, -1e9) == 0.0


# ---------------------------------------------------------------------------
# assess_valuation — comprehensive
# ---------------------------------------------------------------------------


class TestAssessValuation:
    _FULL = dict(
        market_cap=800e9,
        price=40_000.0,
        volume_24h=20e9,
        transaction_volume=8e9,
        realized_cap=600e9,
        historical_price_range=(20_000.0, 70_000.0),
    )

    def test_returns_dict(self):
        result = assess_valuation(**self._FULL)
        assert isinstance(result, dict)

    def test_all_keys_present(self):
        result = assess_valuation(**self._FULL)
        expected_keys = {
            "nvt_ratio", "nvt_assessment",
            "mvrv_ratio", "mvrv_assessment",
            "ps_ratio", "ps_assessment",
            "price_percentile", "overall_assessment",
            "confidence", "fair_value_range",
        }
        assert set(result.keys()) == expected_keys

    def test_assessments_are_valid_labels(self):
        result = assess_valuation(**self._FULL)
        valid = {"undervalued", "fair", "overvalued"}
        assert result["nvt_assessment"] in valid
        assert result["mvrv_assessment"] in valid
        assert result["ps_assessment"] in valid
        assert result["overall_assessment"] in valid

    def test_confidence_between_0_and_1(self):
        result = assess_valuation(**self._FULL)
        assert 0.0 <= result["confidence"] <= 1.0

    def test_full_data_gives_high_confidence(self):
        result = assess_valuation(**self._FULL)
        assert result["confidence"] == pytest.approx(1.0)

    def test_no_optional_data_gives_low_confidence(self):
        result = assess_valuation(market_cap=800e9, price=40_000.0, volume_24h=0.0)
        assert result["confidence"] == pytest.approx(0.4)

    def test_with_transaction_volume_adds_confidence(self):
        result = assess_valuation(
            market_cap=800e9, price=40_000.0, volume_24h=0.0,
            transaction_volume=5e9,
        )
        assert result["confidence"] == pytest.approx(0.7)

    def test_price_percentile_in_range(self):
        result = assess_valuation(**self._FULL)
        assert 0.0 <= result["price_percentile"] <= 1.0

    def test_price_at_historical_low_gives_zero_percentile(self):
        result = assess_valuation(
            market_cap=800e9, price=20_000.0, volume_24h=20e9,
            historical_price_range=(20_000.0, 70_000.0),
        )
        assert result["price_percentile"] == pytest.approx(0.0)

    def test_price_at_historical_high_gives_one_percentile(self):
        result = assess_valuation(
            market_cap=800e9, price=70_000.0, volume_24h=20e9,
            historical_price_range=(20_000.0, 70_000.0),
        )
        assert result["price_percentile"] == pytest.approx(1.0)

    def test_no_historical_range_gives_half_percentile(self):
        result = assess_valuation(market_cap=800e9, price=40_000.0, volume_24h=20e9)
        assert result["price_percentile"] == pytest.approx(0.5)

    def test_fair_value_range_is_list_of_two(self):
        result = assess_valuation(**self._FULL)
        fvr = result["fair_value_range"]
        assert isinstance(fvr, list)
        assert len(fvr) == 2

    def test_fair_value_range_ordered(self):
        result = assess_valuation(**self._FULL)
        lo, hi = result["fair_value_range"]
        assert lo <= hi

    def test_nvt_undervalued_when_low(self):
        # NVT = 25 → below 50 threshold
        result = assess_valuation(
            market_cap=25e9, price=1000.0, volume_24h=0.0,
            transaction_volume=1e9,
        )
        assert result["nvt_assessment"] == "undervalued"

    def test_nvt_overvalued_when_high(self):
        # NVT = 200 → above 100 threshold
        result = assess_valuation(
            market_cap=200e9, price=1000.0, volume_24h=0.0,
            transaction_volume=1e9,
        )
        assert result["nvt_assessment"] == "overvalued"

    def test_mvrv_undervalued_below_threshold(self):
        result = assess_valuation(
            market_cap=80e9, price=1000.0, volume_24h=5e9,
            realized_cap=100e9,
        )
        assert result["mvrv_assessment"] == "undervalued"

    def test_mvrv_overvalued_above_threshold(self):
        result = assess_valuation(
            market_cap=200e9, price=1000.0, volume_24h=5e9,
            realized_cap=100e9,
        )
        assert result["mvrv_assessment"] == "overvalued"

    def test_ps_undervalued_when_low(self):
        # P/S = 2 → below 5 threshold
        result = assess_valuation(market_cap=20e9, price=1000.0, volume_24h=10e9)
        assert result["ps_assessment"] == "undervalued"

    def test_ps_overvalued_when_high(self):
        # P/S = 25 → above 20 threshold
        result = assess_valuation(market_cap=25e9, price=1000.0, volume_24h=1e9)
        assert result["ps_assessment"] == "overvalued"

    def test_all_undervalued_gives_undervalued_overall(self):
        # NVT=25, MVRV=0.8, P/S=2 → all undervalued
        result = assess_valuation(
            market_cap=25e9,
            price=1000.0,
            volume_24h=12.5e9,        # P/S = 2
            transaction_volume=1e9,   # NVT = 25
            realized_cap=31.25e9,     # MVRV = 0.8
        )
        assert result["overall_assessment"] == "undervalued"

    def test_all_overvalued_gives_overvalued_overall(self):
        # NVT=200, MVRV=2.0, P/S=25
        result = assess_valuation(
            market_cap=200e9,
            price=1000.0,
            volume_24h=8e9,           # P/S = 25
            transaction_volume=1e9,   # NVT = 200
            realized_cap=100e9,       # MVRV = 2.0
        )
        assert result["overall_assessment"] == "overvalued"

    def test_zero_price_fair_value_range_is_zeros(self):
        result = assess_valuation(market_cap=0.0, price=0.0, volume_24h=0.0)
        assert result["fair_value_range"] == [0.0, 0.0]

    def test_graceful_all_zeros(self):
        result = assess_valuation(market_cap=0.0, price=0.0, volume_24h=0.0)
        assert isinstance(result, dict)
        assert result["overall_assessment"] == "fair"  # no data → neutral

    def test_nvt_fallback_uses_volume_24h(self):
        # When transaction_volume=0, volume_24h is used as proxy
        r_explicit = assess_valuation(
            market_cap=800e9, price=40_000.0, volume_24h=8e9,
            transaction_volume=8e9,
        )
        r_fallback = assess_valuation(
            market_cap=800e9, price=40_000.0, volume_24h=8e9,
        )
        assert r_explicit["nvt_ratio"] == pytest.approx(r_fallback["nvt_ratio"])
