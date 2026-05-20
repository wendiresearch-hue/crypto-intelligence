"""Unit tests for Phase 7B — portfolio_builder module."""

from __future__ import annotations

from processing.portfolio.portfolio_builder import build_portfolio, calculate_position_size

# ---------------------------------------------------------------------------
# calculate_position_size
# ---------------------------------------------------------------------------


class TestCalculatePositionSize:
    def test_returns_required_keys(self):
        result = calculate_position_size(100_000, 0.5)
        assert {
            "position_size_usd",
            "position_size_pct",
            "position_units",
            "entry_price",
            "exit_targets",
            "stop_loss",
        } == set(result.keys())

    def test_position_size_usd_positive(self):
        result = calculate_position_size(100_000, 0.5)
        assert result["position_size_usd"] > 0

    def test_medium_tolerance_max_15pct(self):
        # Risk 0 (safest) at medium tolerance should not exceed 15 %
        result = calculate_position_size(100_000, 0.0, "medium")
        assert result["position_size_pct"] <= 15.0

    def test_low_tolerance_max_10pct(self):
        result = calculate_position_size(100_000, 0.0, "low")
        assert result["position_size_pct"] <= 10.0

    def test_high_tolerance_max_20pct(self):
        result = calculate_position_size(100_000, 0.0, "high")
        assert result["position_size_pct"] <= 20.0

    def test_high_risk_coin_smaller_position(self):
        low_risk = calculate_position_size(100_000, 0.1, "medium")
        high_risk = calculate_position_size(100_000, 0.9, "medium")
        assert high_risk["position_size_pct"] < low_risk["position_size_pct"]

    def test_higher_tolerance_larger_position(self):
        low_tol = calculate_position_size(100_000, 0.5, "low")
        high_tol = calculate_position_size(100_000, 0.5, "high")
        assert high_tol["position_size_pct"] > low_tol["position_size_pct"]

    def test_exit_targets_three_levels(self):
        result = calculate_position_size(100_000, 0.5, price=50_000)
        assert len(result["exit_targets"]) == 3

    def test_exit_targets_ascending(self):
        result = calculate_position_size(100_000, 0.5, price=50_000)
        targets = result["exit_targets"]
        assert targets[0] < targets[1] < targets[2]

    def test_stop_loss_below_entry(self):
        result = calculate_position_size(100_000, 0.5, price=50_000)
        assert result["stop_loss"] < result["entry_price"]

    def test_exit_targets_above_entry(self):
        result = calculate_position_size(100_000, 0.5, price=50_000)
        assert all(t > result["entry_price"] for t in result["exit_targets"])

    def test_zero_price_uses_unit_entry(self):
        result = calculate_position_size(100_000, 0.5, price=0.0)
        assert result["entry_price"] == 1.0

    def test_position_units_correct(self):
        result = calculate_position_size(10_000, 0.5, price=100.0)
        expected_units = result["position_size_usd"] / 100.0
        assert abs(result["position_units"] - expected_units) < 1e-6

    def test_zero_account_returns_zero_size(self):
        result = calculate_position_size(0.0, 0.5)
        assert result["position_size_usd"] == 0.0

    def test_unknown_tolerance_defaults_to_medium(self):
        medium = calculate_position_size(100_000, 0.5, "medium")
        unknown = calculate_position_size(100_000, 0.5, "extreme")
        assert unknown["position_size_pct"] == medium["position_size_pct"]


# ---------------------------------------------------------------------------
# build_portfolio
# ---------------------------------------------------------------------------


_COINS = [
    {"symbol": "BTC", "risk_score": 0.3, "price": 60_000.0},
    {"symbol": "ETH", "risk_score": 0.4, "price": 3_000.0},
    {"symbol": "SOL", "risk_score": 0.6, "price": 150.0},
    {"symbol": "DOGE", "risk_score": 0.8, "price": 0.15},
]


class TestBuildPortfolio:
    def test_returns_required_keys(self):
        result = build_portfolio(_COINS, 100_000)
        assert {
            "positions",
            "total_portfolio_risk",
            "diversification_score",
            "concentration_risk",
            "cash_allocation",
            "rebalance_needed",
            "rebalance_signals",
        } == set(result.keys())

    def test_positions_is_list(self):
        result = build_portfolio(_COINS, 100_000)
        assert isinstance(result["positions"], list)

    def test_positions_not_empty(self):
        result = build_portfolio(_COINS, 100_000)
        assert len(result["positions"]) > 0

    def test_allocation_pct_positive(self):
        result = build_portfolio(_COINS, 100_000)
        for pos in result["positions"]:
            assert pos["allocation_pct"] > 0

    def test_total_allocation_leq_100(self):
        result = build_portfolio(_COINS, 100_000)
        total = sum(p["allocation_pct"] for p in result["positions"])
        assert total <= 100.0

    def test_cash_allocation_nonnegative(self):
        result = build_portfolio(_COINS, 100_000)
        assert result["cash_allocation"] >= 0.0

    def test_cash_plus_positions_eq_100(self):
        result = build_portfolio(_COINS, 100_000)
        total = sum(p["allocation_pct"] for p in result["positions"])
        assert abs(total + result["cash_allocation"] - 100.0) < 1e-6

    def test_diversification_score_in_range(self):
        result = build_portfolio(_COINS, 100_000)
        assert 0.0 <= result["diversification_score"] <= 1.0

    def test_concentration_risk_in_range(self):
        result = build_portfolio(_COINS, 100_000)
        assert 0.0 <= result["concentration_risk"] <= 1.0

    def test_total_portfolio_risk_in_range(self):
        result = build_portfolio(_COINS, 100_000)
        assert 0.0 <= result["total_portfolio_risk"] <= 1.0

    def test_low_risk_coins_first_in_portfolio(self):
        result = build_portfolio(_COINS, 100_000, risk_tolerance="medium")
        # BTC (0.3 risk) should be in portfolio
        symbols = [p["symbol"] for p in result["positions"]]
        assert "BTC" in symbols

    def test_conservative_portfolio_has_more_cash(self):
        conservative = build_portfolio(_COINS, 100_000, risk_tolerance="low")
        aggressive = build_portfolio(_COINS, 100_000, risk_tolerance="high")
        # Conservative should leave more cash
        assert conservative["cash_allocation"] >= aggressive["cash_allocation"]

    def test_rebalance_needed_is_bool(self):
        result = build_portfolio(_COINS, 100_000)
        assert isinstance(result["rebalance_needed"], bool)

    def test_rebalance_signals_is_list(self):
        result = build_portfolio(_COINS, 100_000)
        assert isinstance(result["rebalance_signals"], list)

    def test_target_allocation_override_respected(self):
        target = {"BTC": 50.0}
        result = build_portfolio([_COINS[0]], 100_000, target_allocation=target)
        btc_pos = next(p for p in result["positions"] if p["symbol"] == "BTC")
        assert btc_pos["allocation_pct"] == 50.0

    def test_empty_coins_returns_empty_positions(self):
        result = build_portfolio([], 100_000)
        assert result["positions"] == []
        assert result["cash_allocation"] == 100.0
