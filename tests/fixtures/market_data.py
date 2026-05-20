"""Shared test fixtures — deterministic fake API responses."""

from __future__ import annotations

from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Binance
# ---------------------------------------------------------------------------


def binance_klines_raw(symbol: str = "BTCUSDT", n: int = 5) -> list[list]:
    """Return fake Binance klines API response (list of lists)."""
    base_time = 1_700_000_000_000  # ms
    base_price = 40_000.0
    return [
        [
            base_time + i * 3_600_000,  # open_time
            str(base_price + i * 10),  # open
            str(base_price + i * 10 + 50),  # high
            str(base_price + i * 10 - 50),  # low
            str(base_price + i * 10 + 20),  # close
            "1000.5",  # volume
            base_time + i * 3_600_000 + 3_599_999,  # close_time
            "40000000",  # quote_volume
            500,  # trades
            "600.0",  # taker_buy_base
            "24000000",  # taker_buy_quote
            "0",  # ignore
        ]
        for i in range(n)
    ]


def binance_klines_parsed(symbol: str = "BTCUSDT", n: int = 5) -> list[dict]:
    """Return the expected parsed output from binance_klines_raw."""
    base_time = 1_700_000_000_000
    base_price = 40_000.0
    return [
        {
            "symbol": symbol,
            "open_time": datetime.fromtimestamp(
                (base_time + i * 3_600_000) / 1000, tz=timezone.utc
            ),
            "open": float(base_price + i * 10),
            "high": float(base_price + i * 10 + 50),
            "low": float(base_price + i * 10 - 50),
            "close": float(base_price + i * 10 + 20),
            "volume": 1000.5,
            "close_time": datetime.fromtimestamp(
                (base_time + i * 3_600_000 + 3_599_999) / 1000, tz=timezone.utc
            ),
            "quote_volume": 40_000_000.0,
            "trades": 500,
            "taker_buy_base": 600.0,
            "taker_buy_quote": 24_000_000.0,
        }
        for i in range(n)
    ]


def binance_ticker_24hr_raw(symbol: str = "BTCUSDT") -> dict:
    """Return fake Binance 24hr ticker API response."""
    return {
        "symbol": symbol,
        "priceChange": "500.00",
        "priceChangePercent": "1.25",
        "lastPrice": "40500.00",
        "volume": "25000.000",
        "quoteVolume": "1012500000.0",
        "highPrice": "41000.00",
        "lowPrice": "39800.00",
        "openPrice": "40000.00",
        "count": 150000,
    }


def binance_funding_raw(symbol: str = "BTCUSDT", n: int = 3) -> list[dict]:
    """Return fake Binance funding rate API response."""
    base_time = 1_700_000_000_000
    return [
        {
            "symbol": symbol,
            "fundingRate": str(0.0001 * (i + 1)),
            "fundingTime": base_time + i * 28_800_000,  # 8h intervals
            "markPrice": str(40_000.0 + i * 100),
        }
        for i in range(n)
    ]


def binance_orderbook_raw(symbol: str = "BTCUSDT") -> dict:
    """Return fake Binance orderbook snapshot."""
    return {
        "lastUpdateId": 999999,
        "bids": [["40490.00", "0.5"], ["40489.00", "1.2"], ["40488.00", "2.0"]],
        "asks": [["40500.00", "0.3"], ["40501.00", "0.8"], ["40502.00", "1.5"]],
    }


# ---------------------------------------------------------------------------
# CoinGecko
# ---------------------------------------------------------------------------


def coingecko_markets_raw(coin_id: str = "bitcoin") -> list[dict]:
    """Return fake CoinGecko markets API response."""
    return [
        {
            "id": coin_id,
            "symbol": "btc" if coin_id == "bitcoin" else coin_id[:3],
            "name": coin_id.capitalize(),
            "current_price": 40_500.0,
            "market_cap": 800_000_000_000,
            "market_cap_rank": 1,
            "total_volume": 25_000_000_000,
            "price_change_percentage_24h": 1.25,
            "price_change_percentage_1h_in_currency": 0.1,
            "price_change_percentage_7d_in_currency": -2.5,
            "price_change_percentage_30d_in_currency": 5.0,
            "ath": 69_000.0,
            "ath_change_percentage": -41.3,
            "circulating_supply": 19_500_000,
            "total_supply": 21_000_000,
            "max_supply": 21_000_000,
        }
    ]


def coingecko_ohlcv_raw(coin_id: str = "bitcoin", n: int = 5) -> list[list]:
    """Return fake CoinGecko OHLCV response (list of [ts, o, h, l, c])."""
    base_time = 1_700_000_000_000
    base_price = 40_000.0
    return [
        [
            base_time + i * 86_400_000,
            base_price + i * 20,
            base_price + i * 20 + 100,
            base_price + i * 20 - 100,
            base_price + i * 20 + 30,
        ]
        for i in range(n)
    ]


def coingecko_global_raw() -> dict:
    """Return fake CoinGecko /global API response."""
    return {
        "data": {
            "active_cryptocurrencies": 12000,
            "total_market_cap": {"usd": 1_600_000_000_000},
            "total_volume": {"usd": 80_000_000_000},
            "market_cap_percentage": {"btc": 50.5, "eth": 17.2},
            "market_cap_change_percentage_24h_usd": 1.5,
        }
    }


# ---------------------------------------------------------------------------
# CollectionResult helpers
# ---------------------------------------------------------------------------


def make_ohlcv_result(symbol: str = "BTC", n: int = 30) -> list[dict]:
    """Return normalized OHLCV dicts suitable for signal computation."""
    base = 40_000.0
    results = []
    for i in range(n):
        close = base + (i % 7 - 3) * 200  # oscillating prices
        results.append(
            {
                "symbol": symbol,
                "open_time": f"2024-01-{i+1:02d}T00:00:00+00:00",
                "open": close - 50,
                "high": close + 150,
                "low": close - 150,
                "close": close,
                "volume": 1000 + i * 10,
                "quote_volume": 40_000_000.0,
                "trades": 5000,
            }
        )
    return results
