"""CoinMarketCap collector — rankings, dominance, and global metrics."""

from typing import Any

import aiohttp

from core.exceptions import APIAuthError, IngestionError, RateLimitError
from core.types import CollectionResult
from ingestion.base import BaseCollector

_BASE_URL = "https://pro-api.coinmarketcap.com/v1"


class CoinMarketCapCollector(BaseCollector):
    """Fetches market data from CoinMarketCap Pro API."""

    def _headers(self) -> dict[str, str]:
        key = self.config.market.cmc_api_key
        if not key:
            raise APIAuthError("CMC_API_KEY is not configured")
        return {"X-CMC_PRO_API_KEY": key, "Accept": "application/json"}

    async def fetch(
        self,
        limit: int = 100,
        convert: str = "USD",
        **kwargs: Any,
    ) -> CollectionResult:
        """Fetch top cryptocurrency listings by market cap.

        Args:
            limit: Number of coins to return (max 5000).
            convert: Quote currency symbol.

        Returns:
            CollectionResult with listing data.
        """
        url = f"{_BASE_URL}/cryptocurrency/listings/latest"
        params: dict[str, str | int] = {
            "limit": limit,
            "convert": convert,
            "sort": "market_cap",
        }

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession(headers=self._headers()) as session:
                async with session.get(url, params=params) as resp:
                    if resp.status == 429:
                        raise RateLimitError("CMC rate limit exceeded")
                    if resp.status in (401, 403):
                        raise APIAuthError("CMC API key invalid or expired")
                    if resp.status != 200:
                        raise IngestionError(f"CMC returned HTTP {resp.status}")
                    body = await resp.json()
                    return body.get("data", [])

        try:
            data = await self._retry(lambda: _get())
            self.logger.info("CMC: fetched %d listings", len(data))
            return CollectionResult(
                data=data, metadata={"convert": convert, "limit": limit}
            )
        except Exception as exc:
            self.logger.error("CoinMarketCapCollector.fetch failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    async def fetch_global_metrics(self) -> CollectionResult:
        """Fetch global cryptocurrency market metrics including BTC dominance.

        Returns:
            CollectionResult with global metrics dict.
        """
        url = f"{_BASE_URL}/global-metrics/quotes/latest"

        async def _get() -> dict:
            async with aiohttp.ClientSession(headers=self._headers()) as session:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        raise IngestionError(f"CMC global metrics HTTP {resp.status}")
                    body = await resp.json()
                    return body.get("data", {})

        try:
            data = await self._retry(lambda: _get())
            return CollectionResult(
                data=[data], metadata={"source": "cmc_global_metrics"}
            )
        except Exception as exc:
            self.logger.error(
                "CoinMarketCapCollector.fetch_global_metrics failed: %s", exc
            )
            return CollectionResult(errors=[str(exc)])
