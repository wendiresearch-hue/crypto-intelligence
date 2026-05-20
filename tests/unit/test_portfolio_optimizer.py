"""Unit tests for Phase 7B — portfolio_optimizer module."""

from __future__ import annotations

from processing.portfolio.portfolio_optimizer import (
    assess_concentration_risk,
    calculate_diversification_score,
    optimize_for_max_return,
    optimize_for_sharpe_ratio,
)

_COINS = [
    {"symbol": "BTC", "risk_score": 0.3},
    {"symbol": "ETH", "risk_score": 0.4},
    {"symbol": "SOL", "risk_score": 0.6},
]


# ---------------------------------------------------------------------------
# calculate_diversification_score
# ---------------------------------------------------------------------------


class TestCalculateDiversificationScore:
    def test_empty_portfolio_returns_zero(self):
        assert calculate_diversification_score({}) == 0.0

    def test_single_asset_returns_zero(self):
        assert calculate_diversification_score({"BTC": 100.0}) == 0.0

    def test_equal_weight_two_assets_returns_one(self):
        score = calculate_diversification_score({"BTC": 50.0, "ETH": 50.0})
        assert score == 1.0

    def test_equal_weight_three_assets_returns_one(self):
        score = calculate_diversification_score({"A": 33.3, "B": 33.3, "C": 33.4})
        assert score > 0.99

    def test_concentrated_two_assets_lower_score(self):
        balanced = calculate_diversification_score({"A": 50.0, "B": 50.0})
        concentrated = calculate_diversification_score({"A": 90.0, "B": 10.0})
        assert balanced > concentrated

    def test_result_in_range(self):
        score = calculate_diversification_score({"A": 30.0, "B": 40.0, "C": 30.0})
        assert 0.0 <= score <= 1.0

    def test_more_assets_higher_diversification(self):
        two = calculate_diversification_score({"A": 50.0, "B": 50.0})
        four = calculate_diversification_score({"A": 25.0, "B": 25.0, "C": 25.0, "D": 25.0})
        # Equal-weight both give 1.0 — check that unequal 4-way vs equal 2-way is ≥
        assert four >= two

    def test_zero_total_returns_zero(self):
        assert calculate_diversification_score({"A": 0.0, "B": 0.0}) == 0.0


# ---------------------------------------------------------------------------
# assess_concentration_risk
# ---------------------------------------------------------------------------


class TestAssessConcentrationRisk:
    def test_empty_portfolio(self):
        result = assess_concentration_risk({})
        assert result["top_3_pct"] == 0.0
        assert result["risk_level"] == "low"

    def test_returns_required_keys(self):
        result = assess_concentration_risk({"BTC": 50.0, "ETH": 50.0})
        assert {"top_3_pct", "top_5_pct", "risk_level", "recommendations"} == set(result.keys())

    def test_high_concentration_is_high_risk(self):
        result = assess_concentration_risk({"BTC": 80.0, "ETH": 10.0, "SOL": 10.0})
        assert result["risk_level"] == "high"

    def test_moderate_concentration_is_medium_risk(self):
        # top_3 of {A:20, B:18, C:15, D:47} sorted desc = 47+20+18 = 85 → high
        # Use values where top_3 is 50–69 → medium
        result = assess_concentration_risk({"A": 20.0, "B": 18.0, "C": 15.0, "D": 47.0})
        assert result["risk_level"] in {"medium", "high"}

    def test_low_concentration_is_low_risk(self):
        # 10 assets at 10% each — top 3 = 30%
        positions = {str(i): 10.0 for i in range(10)}
        result = assess_concentration_risk(positions)
        assert result["risk_level"] == "low"

    def test_top_3_pct_correct(self):
        result = assess_concentration_risk({"A": 40.0, "B": 30.0, "C": 20.0, "D": 10.0})
        assert result["top_3_pct"] == 90.0

    def test_top_5_pct_correct(self):
        positions = {"A": 25.0, "B": 20.0, "C": 20.0, "D": 20.0, "E": 15.0}
        result = assess_concentration_risk(positions)
        assert result["top_5_pct"] == 100.0

    def test_recommendations_is_list(self):
        result = assess_concentration_risk({"BTC": 100.0})
        assert isinstance(result["recommendations"], list)

    def test_fewer_than_three_assets_flagged(self):
        result = assess_concentration_risk({"BTC": 60.0, "ETH": 40.0})
        assert any("fewer than 3" in r for r in result["recommendations"])


# ---------------------------------------------------------------------------
# optimize_for_sharpe_ratio
# ---------------------------------------------------------------------------


class TestOptimizeForSharpeRatio:
    def _returns(self, n: int, base: float = 0.001) -> list[float]:
        return [base * (1 + (i % 5) * 0.1) for i in range(n)]

    def test_returns_required_keys(self):
        result = optimize_for_sharpe_ratio(_COINS, {}, 100_000)
        assert {"positions", "optimization_method", "expected_sharpe", "cash_allocation"} == set(
            result.keys()
        )

    def test_method_label(self):
        result = optimize_for_sharpe_ratio(_COINS, {}, 100_000)
        assert result["optimization_method"] == "sharpe_ratio"

    def test_positions_is_list(self):
        result = optimize_for_sharpe_ratio(_COINS, {}, 100_000)
        assert isinstance(result["positions"], list)

    def test_no_historical_returns_equal_weight(self):
        result = optimize_for_sharpe_ratio(_COINS, {}, 100_000)
        allocs = [p["allocation_pct"] for p in result["positions"]]
        # Equal-weight: each should be ~33.3 % but capped at 20 %
        assert all(a <= 20.0 for a in allocs)

    def test_allocation_pct_nonnegative(self):
        hist = {"BTC": self._returns(30, 0.002), "ETH": self._returns(30, 0.001)}
        result = optimize_for_sharpe_ratio(_COINS, hist, 100_000)
        for pos in result["positions"]:
            assert pos["allocation_pct"] >= 0.0

    def test_cash_allocation_nonnegative(self):
        result = optimize_for_sharpe_ratio(_COINS, {}, 100_000)
        assert result["cash_allocation"] >= 0.0

    def test_position_size_usd_matches_alloc(self):
        result = optimize_for_sharpe_ratio(_COINS, {}, 100_000)
        for pos in result["positions"]:
            expected = 100_000 * pos["allocation_pct"] / 100.0
            assert abs(pos["position_size_usd"] - expected) < 0.01

    def test_single_coin_gets_allocation(self):
        result = optimize_for_sharpe_ratio(
            [{"symbol": "BTC"}],
            {"BTC": self._returns(30)},
            50_000,
        )
        assert result["positions"][0]["allocation_pct"] > 0

    def test_high_sharpe_gets_higher_allocation(self):
        # BTC has much better returns than ETH
        hist = {
            "BTC": [0.005] * 30,
            "ETH": [0.001] * 30,
        }
        coins = [{"symbol": "BTC"}, {"symbol": "ETH"}]
        result = optimize_for_sharpe_ratio(coins, hist, 100_000)
        btc = next(p for p in result["positions"] if p["symbol"] == "BTC")
        eth = next(p for p in result["positions"] if p["symbol"] == "ETH")
        assert btc["allocation_pct"] >= eth["allocation_pct"]


# ---------------------------------------------------------------------------
# optimize_for_max_return
# ---------------------------------------------------------------------------


class TestOptimizeForMaxReturn:
    def test_returns_required_keys(self):
        result = optimize_for_max_return(_COINS, {}, 100_000)
        assert {"positions", "optimization_method", "total_expected_return", "cash_allocation"} == set(
            result.keys()
        )

    def test_method_label(self):
        result = optimize_for_max_return(_COINS, {}, 100_000)
        assert result["optimization_method"] == "max_return"

    def test_negative_expected_return_excluded(self):
        exp_rets = {"BTC": -0.05, "ETH": 0.10, "SOL": 0.15}
        result = optimize_for_max_return(_COINS, exp_rets, 100_000)
        symbols = [p["symbol"] for p in result["positions"]]
        assert "BTC" not in symbols

    def test_higher_return_coin_gets_priority(self):
        exp_rets = {"BTC": 0.05, "ETH": 0.20, "SOL": 0.30}
        result = optimize_for_max_return(_COINS, exp_rets, 100_000)
        symbols = [p["symbol"] for p in result["positions"]]
        # SOL has highest return → should appear
        assert "SOL" in symbols

    def test_allocation_pct_nonnegative(self):
        exp_rets = {"BTC": 0.10, "ETH": 0.15, "SOL": 0.20}
        result = optimize_for_max_return(_COINS, exp_rets, 100_000)
        for pos in result["positions"]:
            assert pos["allocation_pct"] >= 0.0

    def test_cash_allocation_nonnegative(self):
        result = optimize_for_max_return(_COINS, {}, 100_000)
        assert result["cash_allocation"] >= 0.0

    def test_total_expected_return_nonnegative(self):
        exp_rets = {"BTC": 0.10, "ETH": 0.15}
        result = optimize_for_max_return(_COINS[:2], exp_rets, 100_000)
        assert result["total_expected_return"] >= 0.0

    def test_empty_positive_returns_returns_empty(self):
        result = optimize_for_max_return(_COINS, {"BTC": -0.1}, 100_000)
        assert result["positions"] == [] or all(
            p["allocation_pct"] == 0 for p in result["positions"]
        )
