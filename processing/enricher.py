"""Cross-dataset enrichment and correlation — merges signals into CoinAnalysis."""

from datetime import datetime, timezone

from core.logger import get_logger
from core.types import CoinAnalysis

logger = get_logger(__name__)


def build_coin_analysis(
    symbol: str,
    market_data: dict,
    ohlcv_data: list[dict],
    onchain_data: dict | None = None,
    sentiment_data: dict | None = None,
    fundamental_data: dict | None = None,
) -> CoinAnalysis:
    """Merge data from multiple sources into a single CoinAnalysis record.

    Args:
        symbol: Coin ticker symbol (e.g. ``"BTC"``).
        market_data: Normalized market data dict from CoinGecko or CMC.
        ohlcv_data: List of normalized OHLCV dicts (oldest → newest).
        onchain_data: Optional dict of on-chain metrics.
        sentiment_data: Optional dict with ``twitter``, ``reddit``, ``news`` keys.
        fundamental_data: Optional dict with GitHub and tokenomics data.

    Returns:
        Populated :class:`~core.types.CoinAnalysis` dataclass.
    """
    closes = [c["close"] for c in ohlcv_data] if ohlcv_data else []
    volumes = [c["volume"] for c in ohlcv_data] if ohlcv_data else []

    ta_signals = _compute_ta(closes, volumes)
    onchain = onchain_data or {}
    sentiment = sentiment_data or {}
    fundamentals = fundamental_data or {}

    return CoinAnalysis(
        symbol=symbol.upper(),
        timestamp=datetime.now(timezone.utc),
        price_usd=float(market_data.get("price_usd", 0)),
        market_cap=float(market_data.get("market_cap", 0)),
        # Technical
        rsi_14=ta_signals.get("rsi", 50.0),
        macd_signal=ta_signals.get("macd_signal", "neutral"),
        bb_position=ta_signals.get("bb_position", 0.5),
        volume_zscore=ta_signals.get("volume_zscore", 0.0),
        # On-chain
        nvt_signal=float(onchain.get("nvt_signal", 0.0)),
        mvrv_zscore=float(onchain.get("mvrv_zscore", 0.0)),
        active_addresses_7d=int(onchain.get("active_addresses_7d", 0)),
        whale_accumulation=bool(onchain.get("whale_accumulation", False)),
        # Sentiment
        sentiment_composite=float(sentiment.get("composite", 0.0)),
        social_volume_24h=int(sentiment.get("social_volume_24h", 0)),
        news_sentiment=float(sentiment.get("news_sentiment", 0.0)),
        # Fundamental
        github_commits_30d=int(fundamentals.get("github_commits_30d", 0)),
        dev_activity_score=float(fundamentals.get("dev_activity_score", 0.0)),
        tokenomics_score=float(fundamentals.get("tokenomics_score", 0.0)),
    )


def _compute_ta(closes: list[float], volumes: list[float]) -> dict:
    """Compute technical signals from close/volume series.

    Minimum candle requirements:
      RSI(14):    15  (14 + 1)
      MACD:       35  (slow=26 + signal=9)
      BB(20):     20
      vol_zscore: 21  (window=20 + 1 current)

    We guard on the MACD minimum (35) because it is the strictest.
    """
    # 26 (slow EMA) + 9 (signal EMA) - 1 = 34; use 35 for one-bar confirmation margin
    _macd_min_candles = 35
    if len(closes) < _macd_min_candles:
        return {}

    from processing.signals.technical import bollinger_bands, macd, rsi
    from processing.signals.technical import volume_zscore as vz

    try:
        return {
            "rsi": rsi(closes),
            "macd_signal": macd(closes).get("crossover", "neutral"),
            "bb_position": bollinger_bands(closes).get("position", 0.5),
            "volume_zscore": vz(volumes) if len(volumes) >= 21 else 0.0,
        }
    except Exception as exc:
        logger.warning("TA computation failed: %s", exc)
        return {}
