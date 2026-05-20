"""Etherscan collector — wallet tracking and transaction monitoring."""

from typing import Any

import aiohttp

from core.exceptions import APIAuthError, IngestionError, RateLimitError
from core.types import CollectionResult
from ingestion.base import BaseCollector

_BASE_URL = "https://api.etherscan.io/api"


class EtherscanCollector(BaseCollector):
    """Fetches on-chain Ethereum data from Etherscan API.

    Rate limit: 5 requests/sec (free tier).
    """

    def _key(self) -> str:
        key = self.config.onchain.etherscan_api_key
        if not key:
            raise APIAuthError("ETHERSCAN_API_KEY is not configured")
        return key

    async def fetch(
        self,
        address: str = "",
        **kwargs: Any,
    ) -> CollectionResult:
        """Fetch normal transactions for an Ethereum address.

        Args:
            address: Ethereum wallet address (0x...).

        Returns:
            CollectionResult with transaction list.
        """
        return await self.fetch_transactions(address)

    async def fetch_transactions(
        self,
        address: str,
        start_block: int = 0,
        end_block: int = 99999999,
        limit: int = 100,
    ) -> CollectionResult:
        """Fetch normal transactions for an address.

        Args:
            address: Ethereum wallet address.
            start_block: Block number to start from.
            end_block: Block number to end at.
            limit: Max number of transactions.

        Returns:
            CollectionResult with transaction dicts.
        """
        params: dict[str, str | int] = {
            "module": "account",
            "action": "txlist",
            "address": address,
            "startblock": start_block,
            "endblock": end_block,
            "page": 1,
            "offset": limit,
            "sort": "desc",
            "apikey": self._key(),
        }

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession() as session:
                async with session.get(_BASE_URL, params=params) as resp:
                    if resp.status == 429:
                        raise RateLimitError("Etherscan rate limit exceeded")
                    if resp.status != 200:
                        raise IngestionError(f"Etherscan HTTP {resp.status}")
                    body = await resp.json()
                    if body.get("status") != "1":
                        return []
                    return body.get("result", [])

        try:
            data = await self._retry(lambda: _get())
            self.logger.info("Etherscan: %d txs for %s", len(data), address[:10])
            return CollectionResult(data=data, metadata={"address": address})
        except Exception as exc:
            self.logger.error("EtherscanCollector.fetch_transactions failed: %s", exc)
            return CollectionResult(errors=[str(exc)])
