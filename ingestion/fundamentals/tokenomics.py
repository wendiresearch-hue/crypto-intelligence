"""Tokenomics collector — supply schedule, vesting, and distribution data."""

from typing import Any

from core.types import CollectionResult
from ingestion.base import BaseCollector


class TokenomicsCollector(BaseCollector):
    """Aggregates tokenomics data from CoinGecko and manual lookups."""

    async def fetch(self, coin_id: str = "bitcoin", **kwargs: Any) -> CollectionResult:
        """Fetch tokenomics data for a coin from CoinGecko.

        Args:
            coin_id: CoinGecko coin ID (e.g. ``"solana"``).

        Returns:
            CollectionResult with supply and market data.
        """
        try:
            import aiohttp
        except ImportError as exc:
            return CollectionResult(errors=[str(exc)])

        url = f"https://api.coingecko.com/api/v3/coins/{coin_id}"
        params = {
            "localization": False,
            "tickers": False,
            "market_data": True,
            "community_data": False,
            "developer_data": False,
        }

        async def _get() -> dict:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as resp:
                    if resp.status != 200:
                        from core.exceptions import IngestionError

                        raise IngestionError(
                            f"CoinGecko coin detail HTTP {resp.status}"
                        )
                    return await resp.json()

        try:
            raw = await self._retry(lambda: _get())
            market_data = raw.get("market_data", {})
            tokenomics = {
                "coin_id": coin_id,
                "symbol": raw.get("symbol", "").upper(),
                "total_supply": market_data.get("total_supply"),
                "max_supply": market_data.get("max_supply"),
                "circulating_supply": market_data.get("circulating_supply"),
                "fully_diluted_valuation": market_data.get(
                    "fully_diluted_valuation", {}
                ).get("usd"),
                "market_cap": market_data.get("market_cap", {}).get("usd"),
            }
            self.logger.info("Tokenomics fetched for %s", coin_id)
            return CollectionResult(data=[tokenomics], metadata={"coin_id": coin_id})
        except Exception as exc:
            self.logger.error("TokenomicsCollector.fetch failed: %s", exc)
            return CollectionResult(errors=[str(exc)])
