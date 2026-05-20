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
