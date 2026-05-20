"""Technical analysis indicators — RSI, MACD, Bollinger Bands, OBV."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def rsi(closes: Sequence[float], period: int = 14) -> float:
    """Calculate the most recent RSI value.

    Args:
        closes: Sequence of closing prices (oldest → newest).
        period: Look-back period (default 14).

    Returns:
        RSI value in range [0, 100].

    Raises:
        ValueError: If fewer than ``period + 1`` data points are provided.
    """
    prices = np.array(closes, dtype=float)
    if len(prices) < period + 1:
        raise ValueError(
            f"RSI needs at least {period + 1} data points, got {len(prices)}"
        )

    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])

    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return float(100 - (100 / (1 + rs)))


def macd(
    closes: Sequence[float],
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> dict[str, float | str]:
    """Calculate MACD line, signal line, and histogram.

    Args:
        closes: Sequence of closing prices (oldest → newest).
        fast: Fast EMA period.
        slow: Slow EMA period.
        signal: Signal line EMA period.

    Returns:
        Dict with ``macd``, ``signal``, ``histogram``, and ``crossover`` keys.
    """
    prices = np.array(closes, dtype=float)

    ema_fast = _ema(prices, fast)
    ema_slow = _ema(prices, slow)
    macd_line = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal)
    histogram = macd_line - signal_line

    crossover = "neutral"
    if len(histogram) >= 2:
        if histogram[-2] < 0 and histogram[-1] > 0:
            crossover = "bullish_cross"
        elif histogram[-2] > 0 and histogram[-1] < 0:
            crossover = "bearish_cross"

    return {
        "macd": float(macd_line[-1]),
        "signal": float(signal_line[-1]),
        "histogram": float(histogram[-1]),
        "crossover": crossover,
    }


def bollinger_bands(
    closes: Sequence[float],
    period: int = 20,
    std_dev: float = 2.0,
) -> dict[str, float]:
    """Calculate Bollinger Bands and current price position.

    Args:
        closes: Sequence of closing prices (oldest → newest).
        period: Moving average period (default 20).
        std_dev: Number of standard deviations for band width.

    Returns:
        Dict with ``upper``, ``middle``, ``lower``, and ``position`` (0–1) keys.
    """
    prices = np.array(closes[-period:], dtype=float)
    middle = float(np.mean(prices))
    std = float(np.std(prices, ddof=1))
    upper = middle + std_dev * std
    lower = middle - std_dev * std
    current = float(closes[-1])
    band_range = upper - lower
    position = (current - lower) / band_range if band_range != 0 else 0.5

    return {
        "upper": upper,
        "middle": middle,
        "lower": lower,
        "position": float(np.clip(position, 0.0, 1.0)),
    }


def volume_zscore(volumes: Sequence[float], window: int = 20) -> float:
    """Compute the z-score of the most recent volume vs its rolling window.

    Args:
        volumes: Sequence of volume values (oldest → newest).
        window: Look-back window size.

    Returns:
        Z-score (standard deviations from mean). Positive = above average.
    """
    vols = np.array(volumes[-window:], dtype=float)
    mean = np.mean(vols[:-1])
    std = np.std(vols[:-1], ddof=1)
    if std == 0:
        return 0.0
    return float((vols[-1] - mean) / std)


def obv(closes: Sequence[float], volumes: Sequence[float]) -> float:
    """Calculate On-Balance Volume (OBV).

    Args:
        closes: Sequence of closing prices.
        volumes: Sequence of volume values (same length as closes).

    Returns:
        Current OBV value.
    """
    prices = np.array(closes, dtype=float)
    vols = np.array(volumes, dtype=float)
    direction = np.sign(np.diff(prices))
    direction = np.where(direction == 0, 0, direction)
    return float(np.sum(direction * vols[1:]))


def _ema(data: np.ndarray, period: int) -> np.ndarray:
    """Compute exponential moving average using pandas-style smoothing."""
    k = 2 / (period + 1)
    result = np.empty_like(data)
    result[0] = data[0]
    for i in range(1, len(data)):
        result[i] = data[i] * k + result[i - 1] * (1 - k)
    return result
