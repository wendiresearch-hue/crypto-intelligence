"""Unit tests for processing/enricher.py."""

from datetime import timezone

from core.types import CoinAnalysis
from processing.enricher import _compute_ta, build_coin_analysis
from tests.fixtures.market_data import make_ohlcv_result

# ---------------------------------------------------------------------------
# _compute_ta
# ---------------------------------------------------------------------------


class TestComputeTa:
    def test_returns_empty_below_35_candles(self):
        closes = [40000.0 + i for i in range(34)]  # one short of MACD minimum
        result = _compute_ta(closes, closes)
        assert result == {}

    def test_returns_signals_at_35_candles(self):
        closes = [40000.0 + i for i in range(35)]
        volumes = [1000.0] * 35
        result = _compute_ta(closes, volumes)
        assert "rsi" in result
        assert "macd_signal" in result
        assert "bb_position" in result

    def test_rsi_in_valid_range(self):
        closes = [40000.0 + i * 10 for i in range(50)]
        result = _compute_ta(closes, [1000.0] * 50)
        assert 0.0 <= result["rsi"] <= 100.0

    def test_macd_signal_is_valid_string(self):
        closes = [40000.0 + i for i in range(50)]
        result = _compute_ta(closes, [1000.0] * 50)
        assert result["macd_signal"] in ("bullish_cross", "bearish_cross", "neutral")

    def test_bb_position_clipped_to_0_1(self):
        closes = [40000.0 + i * 50 for i in range(50)]
        result = _compute_ta(closes, [1000.0] * 50)
        assert 0.0 <= result["bb_position"] <= 1.0

    def test_volume_zscore_zero_on_flat_volume(self):
        closes = [40000.0 + i for i in range(50)]
        volumes = [1000.0] * 50  # flat volume → z-score = 0
        result = _compute_ta(closes, volumes)
        assert result["volume_zscore"] == 0.0

    def test_volume_zscore_skipped_below_21_volumes(self):
        closes = [40000.0 + i for i in range(50)]
        volumes = [1000.0] * 15  # too few for z-score window
        result = _compute_ta(closes, volumes)
        assert result["volume_zscore"] == 0.0

    def test_returns_empty_on_empty_input(self):
        assert _compute_ta([], []) == {}


# ---------------------------------------------------------------------------
# build_coin_analysis
# ---------------------------------------------------------------------------


class TestBuildCoinAnalysis:
    def _market(self) -> dict:
        return {"symbol": "BTC", "price_usd": 40500.0, "market_cap": 800e9}

    def test_returns_coin_analysis_instance(self):
        result = build_coin_analysis("BTC", self._market(), [])
        assert isinstance(result, CoinAnalysis)

    def test_symbol_uppercased(self):
        result = build_coin_analysis("btc", self._market(), [])
        assert result.symbol == "BTC"

    def test_price_from_market_data(self):
        result = build_coin_analysis("BTC", self._market(), [])
        assert result.price_usd == 40500.0

    def test_market_cap_from_market_data(self):
        result = build_coin_analysis("BTC", self._market(), [])
        assert result.market_cap == 800e9

    def test_timestamp_is_utc(self):
        result = build_coin_analysis("BTC", self._market(), [])
        assert result.timestamp.tzinfo == timezone.utc

    def test_ta_signals_computed_for_enough_ohlcv(self):
        ohlcv = make_ohlcv_result("BTC", n=50)
        result = build_coin_analysis("BTC", self._market(), ohlcv)
        # RSI should not be the default 50.0 when TA is computed
        assert result.rsi_14 != 50.0 or result.macd_signal != "neutral"

    def test_ta_defaults_when_insufficient_ohlcv(self):
        ohlcv = make_ohlcv_result("BTC", n=10)  # below 35-candle minimum
        result = build_coin_analysis("BTC", self._market(), ohlcv)
        assert result.rsi_14 == 50.0  # default
        assert result.macd_signal == "neutral"  # default
        assert result.bb_position == 0.5  # default

    def test_onchain_fields_from_onchain_data(self):
        onchain = {
            "nvt_signal": 75.0,
            "mvrv_zscore": 2.5,
            "active_addresses_7d": 900_000,
            "whale_accumulation": True,
        }
        result = build_coin_analysis("BTC", self._market(), [], onchain_data=onchain)
        assert result.nvt_signal == 75.0
        assert result.mvrv_zscore == 2.5
        assert result.active_addresses_7d == 900_000
        assert result.whale_accumulation is True

    def test_sentiment_fields_from_sentiment_data(self):
        sentiment = {
            "composite": 0.65,
            "social_volume_24h": 50000,
            "news_sentiment": 0.4,
        }
        result = build_coin_analysis(
            "BTC", self._market(), [], sentiment_data=sentiment
        )
        assert result.sentiment_composite == 0.65
        assert result.social_volume_24h == 50000
        assert result.news_sentiment == 0.4

    def test_fundamental_fields_from_fundamental_data(self):
        fundamentals = {
            "github_commits_30d": 120,
            "dev_activity_score": 8.5,
            "tokenomics_score": 7.0,
        }
        result = build_coin_analysis(
            "BTC", self._market(), [], fundamental_data=fundamentals
        )
        assert result.github_commits_30d == 120
        assert result.dev_activity_score == 8.5
        assert result.tokenomics_score == 7.0

    def test_missing_market_data_defaults_to_zero(self):
        result = build_coin_analysis("ETH", {}, [])
        assert result.price_usd == 0.0
        assert result.market_cap == 0.0

    def test_none_optional_data_handled_safely(self):
        result = build_coin_analysis(
            "BTC",
            self._market(),
            [],
            onchain_data=None,
            sentiment_data=None,
            fundamental_data=None,
        )
        assert result.nvt_signal == 0.0
        assert result.sentiment_composite == 0.0
