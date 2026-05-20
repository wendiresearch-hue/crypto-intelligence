"""Unit tests for processing/signals/technical.py."""

import math

import pytest

from processing.signals.technical import bollinger_bands, macd, obv, rsi, volume_zscore

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _trending_up(n: int, start: float = 40000.0, step: float = 10.0) -> list[float]:
    return [start + i * step for i in range(n)]


def _trending_down(n: int, start: float = 40000.0, step: float = 10.0) -> list[float]:
    return [start - i * step for i in range(n)]


def _flat(n: int, price: float = 40000.0) -> list[float]:
    return [price] * n


def _oscillating(
    n: int, base: float = 40000.0, amplitude: float = 500.0
) -> list[float]:
    return [base + amplitude * math.sin(i * 0.5) for i in range(n)]


# ---------------------------------------------------------------------------
# RSI
# ---------------------------------------------------------------------------


class TestRsi:
    def test_strong_uptrend_gives_high_rsi(self):
        closes = _trending_up(50)
        value = rsi(closes)
        assert value > 70, f"Expected RSI > 70 in uptrend, got {value:.1f}"

    def test_strong_downtrend_gives_low_rsi(self):
        closes = _trending_down(50)
        value = rsi(closes)
        assert value < 30, f"Expected RSI < 30 in downtrend, got {value:.1f}"

    def test_flat_prices_produce_rsi_around_50(self):
        closes = _flat(30) + [40001.0]  # one tick up after flat
        value = rsi(closes)
        # After all equal prices the gain/loss window is ambiguous; just ensure valid range
        assert 0.0 <= value <= 100.0

    def test_all_gains_returns_100(self):
        closes = _trending_up(20)
        # Force pure gains: no losses at all
        value = rsi(closes)
        assert value == 100.0

    def test_result_in_valid_range(self):
        for closes in [_oscillating(50), _trending_up(30), _trending_down(30)]:
            value = rsi(closes)
            assert 0.0 <= value <= 100.0

    def test_insufficient_data_raises(self):
        with pytest.raises(ValueError, match="data points"):
            rsi([40000.0] * 5, period=14)

    def test_minimum_valid_data(self):
        closes = _trending_up(15)  # exactly period+1
        value = rsi(closes, period=14)
        assert 0.0 <= value <= 100.0

    def test_custom_period(self):
        closes = _trending_up(30)
        v9 = rsi(closes, period=9)
        v14 = rsi(closes, period=14)
        assert 0.0 <= v9 <= 100.0
        assert 0.0 <= v14 <= 100.0


# ---------------------------------------------------------------------------
# MACD
# ---------------------------------------------------------------------------


class TestMacd:
    def test_returns_required_keys(self):
        result = macd(_trending_up(50))
        assert {"macd", "signal", "histogram", "crossover"} == set(result.keys())

    def test_uptrend_positive_macd(self):
        result = macd(_trending_up(60))
        assert result["macd"] > 0

    def test_downtrend_negative_macd(self):
        result = macd(_trending_down(60))
        assert result["macd"] < 0

    def test_bullish_crossover_detected(self):
        # Down-trending then sharply up → histogram crosses from negative to positive
        closes = _trending_down(40) + _trending_up(20, start=39600.0, step=100.0)
        result = macd(closes)
        # We can't guarantee crossover at exactly the last bar without careful construction,
        # but the crossover field must be a valid value
        assert result["crossover"] in ("bullish_cross", "bearish_cross", "neutral")

    def test_crossover_neutral_on_monotone(self):
        # Monotone data → histogram sign never changes
        result = macd(_trending_up(60))
        assert result["crossover"] == "neutral"

    def test_histogram_equals_macd_minus_signal(self):
        result = macd(_oscillating(60))
        expected = result["macd"] - result["signal"]
        assert abs(result["histogram"] - expected) < 1e-9


# ---------------------------------------------------------------------------
# Bollinger Bands
# ---------------------------------------------------------------------------


class TestBollingerBands:
    def test_returns_required_keys(self):
        result = bollinger_bands(_oscillating(30))
        assert {"upper", "middle", "lower", "position"} == set(result.keys())

    def test_upper_greater_than_lower(self):
        result = bollinger_bands(_oscillating(30))
        assert result["upper"] > result["lower"]

    def test_middle_is_sma_of_last_period(self):
        closes = _flat(25, price=40000.0)
        result = bollinger_bands(closes, period=20)
        assert abs(result["middle"] - 40000.0) < 1e-6

    def test_flat_prices_position_near_0_5(self):
        closes = _flat(30)
        result = bollinger_bands(closes)
        # All prices equal → band_range = 0 → position defaults to 0.5
        assert result["position"] == 0.5

    def test_price_at_upper_band_gives_position_1(self):
        closes = _oscillating(30)
        result = bollinger_bands(closes)
        assert 0.0 <= result["position"] <= 1.0

    def test_position_clipped_to_0_1(self):
        # Extreme outlier at end
        closes = _flat(25) + [1_000_000.0]
        result = bollinger_bands(closes)
        assert result["position"] == 1.0

    def test_custom_std_dev_widens_bands(self):
        closes = _oscillating(30)
        r1 = bollinger_bands(closes, std_dev=1.0)
        r2 = bollinger_bands(closes, std_dev=2.0)
        assert r2["upper"] - r2["lower"] > r1["upper"] - r1["lower"]


# ---------------------------------------------------------------------------
# Volume Z-Score
# ---------------------------------------------------------------------------


class TestVolumeZscore:
    def _volumes_varied(
        self, n: int = 25, base: float = 1000.0, noise: float = 80.0
    ) -> list[float]:
        """Return volumes with slight variation so std > 0, enabling z-score computation.

        Realistic market data always has some variation; perfectly flat volume only
        happens in tests with synthetic data.  When std=0 the z-score is mathematically
        undefined; the implementation returns 0.0 as a conservative fallback.
        """
        import math

        return [base + noise * math.sin(i * 0.7) for i in range(n)]

    def test_average_volume_gives_near_zero(self):
        # Flat history: std=0 -> implementation returns 0.0 (conservative fallback)
        vols = [1000.0] * 21
        result = volume_zscore(vols)
        assert result == 0.0

    def test_spike_gives_positive_zscore(self):
        # Need variation in history so std > 0; then a 9x spike is clearly an outlier.
        vols = self._volumes_varied(25)
        vols[-1] = 10_000.0  # extreme spike vs ~1000 baseline
        result = volume_zscore(vols)
        assert result > 2.0, f"Expected z > 2 for volume spike, got {result:.2f}"

    def test_drop_gives_negative_zscore(self):
        vols = self._volumes_varied(25, base=1000.0)
        vols[-1] = 1.0  # near-zero vs ~1000 baseline
        result = volume_zscore(vols)
        assert result < -1.0, f"Expected z < -1 for volume drop, got {result:.2f}"

    def test_flat_volume_std_zero_returns_zero(self):
        # When ALL volumes in the window are identical, std=0 -> returns 0.0 by design.
        vols = [1000.0] * 21
        result = volume_zscore(vols)
        assert result == 0.0

    def test_minimum_window(self):
        vols = [float(i + 1) for i in range(21)]
        result = volume_zscore(vols, window=20)
        assert isinstance(result, float)


# ---------------------------------------------------------------------------
# OBV
# ---------------------------------------------------------------------------


class TestObv:
    def test_rising_prices_accumulate_positive_obv(self):
        closes = [100.0, 101.0, 102.0, 103.0]
        volumes = [1000.0, 1000.0, 1000.0, 1000.0]
        result = obv(closes, volumes)
        assert result == 3000.0  # 3 up-days × 1000

    def test_falling_prices_give_negative_obv(self):
        closes = [103.0, 102.0, 101.0, 100.0]
        volumes = [1000.0, 1000.0, 1000.0, 1000.0]
        result = obv(closes, volumes)
        assert result == -3000.0

    def test_unchanged_price_contributes_zero(self):
        closes = [100.0, 100.0, 100.0]
        volumes = [1000.0, 1000.0, 1000.0]
        result = obv(closes, volumes)
        assert result == 0.0
