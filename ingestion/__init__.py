"""Ingestion layer — Layer 1 of the CryptoMind system.

The canonical ticker → CoinGecko slug mapping lives here so that
Pipeline, IngestionManager, and any future consumer share a single source
of truth instead of each defining their own copy.
"""

# Canonical uppercase ticker → CoinGecko coin ID mapping.
# Add new coins here; all consumers import from this module.
TICKER_TO_CG_ID: dict[str, str] = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "SOL": "solana",
    "BNB": "binancecoin",
    "XRP": "ripple",
    "ADA": "cardano",
    "DOGE": "dogecoin",
    "AVAX": "avalanche-2",
    "DOT": "polkadot",
    "MATIC": "matic-network",
    "LINK": "chainlink",
    "UNI": "uniswap",
    "LTC": "litecoin",
    "ATOM": "cosmos",
    "NEAR": "near",
    "APT": "aptos",
    "ARB": "arbitrum",
    "OP": "optimism",
    "INJ": "injective-protocol",
    "SUI": "sui",
}


def ticker_to_cg_id(ticker: str) -> str:
    """Return the CoinGecko coin ID for a ticker symbol.

    Falls back to the lowercase ticker if the symbol is not in the mapping.

    Args:
        ticker: Uppercase ticker (e.g. ``"BTC"``).

    Returns:
        CoinGecko slug (e.g. ``"bitcoin"``), or ``ticker.lower()`` as fallback.
    """
    return TICKER_TO_CG_ID.get(ticker.upper(), ticker.lower())
