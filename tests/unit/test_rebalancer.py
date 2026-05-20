"""Unit tests for Phase 7B — rebalancer module."""

from __future__ import annotations

import pytest

from processing.portfolio.rebalancer import generate_rebalance_signals, should_rebalance

# ---------------------------------------------------------------------------
# generate_rebalance_signals
# ---------------------------------------------------------------------------


class TestGenerateRebalanceSignals:
    def test_returns_list(self):
        result = generate_rebalance_signals({"BTC": 50.0}, {"BTC": 50.0})
        assert isinstance(result, list)

    def test_hold_when_no_drift(self):
        result = generate_rebalance_signals({"BTC": 50.0}, {"BTC": 50.0})
        assert result[0]["action"] == "hold"

    def test_sell_when_overweight(self):
        result = generate_rebalance_signals({"BTC": 60.0}, {"BTC": 50.0})
        assert result[0]["action"] == "sell"

    def test_buy_when_underweight(self):
        result = generate_rebalance_signals({"BTC": 40.0}, {"BTC": 50.0})
        assert result[0]["action"] == "buy"

    def test_new_coin_in_target_gets_buy(self):
        result = generate_rebalance_signals({}, {"ETH": 20.0}, threshold_pct=5.0)
        assert result[0]["action"] == "buy"

    def test_removed_coin_in_current_gets_sell(self):
        result = generate_rebalance_signals({"ETH": 20.0}, {}, threshold_pct=5.0)
        assert result[0]["action"] == "sell"

    def test_drift_within_threshold_is_hold(self):
        result = generate_rebalance_signals({"BTC": 52.0}, {"BTC": 50.0}, threshold_pct=5.0)
        assert result[0]["action"] == "hold"

    def test_drift_pct_correct(self):
        result = generate_rebalance_signals({"BTC": 60.0}, {"BTC": 50.0})
        assert result[0]["drift_pct"] == pytest.approx(10.0)

    def test_current_allocation_correct(self):
        result = generate_rebalance_signals({"BTC": 60.0}, {"BTC": 50.0})
        assert result[0]["current_allocation"] == pytest.approx(60.0)

    def test_target_allocation_correct(self):
        result = generate_rebalance_signals({"BTC": 60.0}, {"BTC": 50.0})
        assert result[0]["target_allocation"] == pytest.approx(50.0)

    def test_all_symbols_covered(self):
        current = {"BTC": 50.0, "ETH": 30.0}
        target = {"BTC": 40.0, "SOL": 20.0}
        result = generate_rebalance_signals(current, target)
        symbols = {s["symbol"] for s in result}
        assert symbols == {"BTC", "ETH", "SOL"}

    def test_recommended_action_is_string(self):
        result = generate_rebalance_signals({"BTC": 60.0}, {"BTC": 50.0})
        assert isinstance(result[0]["recommended_action"], str)

    def test_custom_threshold_respected(self):
        # Drift of 8 % should trigger with threshold 5 but not threshold 10
        result_5 = generate_rebalance_signals({"BTC": 58.0}, {"BTC": 50.0}, threshold_pct=5.0)
        result_10 = generate_rebalance_signals({"BTC": 58.0}, {"BTC": 50.0}, threshold_pct=10.0)
        assert result_5[0]["action"] == "sell"
        assert result_10[0]["action"] == "hold"

    def test_empty_portfolios_returns_empty(self):
        result = generate_rebalance_signals({}, {})
        assert result == []

    def test_returns_required_keys_per_signal(self):
        result = generate_rebalance_signals({"BTC": 60.0}, {"BTC": 50.0})
        assert {
            "symbol",
            "action",
            "current_allocation",
            "target_allocation",
            "drift_pct",
            "recommended_action",
        } == set(result[0].keys())


# ---------------------------------------------------------------------------
# should_rebalance
# ---------------------------------------------------------------------------


class TestShouldRebalance:
    def test_no_drift_returns_false(self):
        assert should_rebalance({"BTC": 50.0}, {"BTC": 50.0}) is False

    def test_large_drift_returns_true(self):
        assert should_rebalance({"BTC": 70.0}, {"BTC": 50.0}) is True

    def test_drift_below_threshold_returns_false(self):
        assert should_rebalance({"BTC": 52.0}, {"BTC": 50.0}, threshold_pct=5.0) is False

    def test_drift_at_threshold_returns_true(self):
        assert should_rebalance({"BTC": 55.0}, {"BTC": 50.0}, threshold_pct=5.0) is True

    def test_new_coin_in_target_triggers_rebalance(self):
        assert should_rebalance({}, {"ETH": 20.0}, threshold_pct=5.0) is True

    def test_removed_coin_triggers_rebalance(self):
        assert should_rebalance({"ETH": 20.0}, {}, threshold_pct=5.0) is True

    def test_empty_portfolios_returns_false(self):
        assert should_rebalance({}, {}) is False

    def test_multiple_small_drifts_all_below_threshold(self):
        current = {"A": 33.0, "B": 33.0, "C": 34.0}
        target = {"A": 33.3, "B": 33.3, "C": 33.4}
        assert should_rebalance(current, target, threshold_pct=5.0) is False

    def test_one_large_drift_among_many(self):
        current = {"A": 33.0, "B": 33.0, "C": 60.0}
        target = {"A": 33.3, "B": 33.3, "C": 33.4}
        assert should_rebalance(current, target, threshold_pct=5.0) is True
