"""DeFiLlama collector — TVL and DeFi protocol metrics (no API key required)."""

from typing import Any

import aiohttp

from core.exceptions import IngestionError
from core.types import CollectionResult
from ingestion.base import BaseCollector

_BASE_URL = "https://api.llama.fi"


class DefiLlamaCollector(BaseCollector):
    """Fetches DeFi TVL and protocol data from DeFiLlama (public API)."""

    async def fetch(self, protocol: str = "", **kwargs: Any) -> CollectionResult:
        """Fetch TVL data. If protocol is given, returns protocol-specific data;
        otherwise returns global TVL history.

        Args:
            protocol: DeFiLlama protocol slug (e.g. ``"uniswap"``). Leave empty
                      for global TVL.

        Returns:
            CollectionResult with TVL data.
        """
        if protocol:
            return await self.fetch_protocol(protocol)
        return await self.fetch_global_tvl()

    async def fetch_global_tvl(self) -> CollectionResult:
        """Fetch global DeFi TVL history.

        Returns:
            CollectionResult with daily TVL data points.
        """
        url = f"{_BASE_URL}/v2/historicalChainTvl"

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        raise IngestionError(f"DeFiLlama global TVL HTTP {resp.status}")
                    return await resp.json()

        try:
            data = await self._retry(lambda: _get())
            self.logger.info("DeFiLlama: global TVL — %d data points", len(data))
            return CollectionResult(data=data if isinstance(data, list) else [data])
        except Exception as exc:
            self.logger.error("DefiLlamaCollector.fetch_global_tvl failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    async def fetch_protocol(self, protocol: str) -> CollectionResult:
        """Fetch TVL and metadata for a specific protocol.

        Args:
            protocol: DeFiLlama protocol slug.

        Returns:
            CollectionResult with protocol data.
        """
        url = f"{_BASE_URL}/protocol/{protocol}"

        async def _get() -> dict:
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as resp:
                    if resp.status == 404:
                        raise IngestionError(
                            f"DeFiLlama: protocol '{protocol}' not found"
                        )
                    if resp.status != 200:
                        raise IngestionError(f"DeFiLlama protocol HTTP {resp.status}")
                    return await resp.json()

        try:
            data = await self._retry(lambda: _get())
            return CollectionResult(data=[data], metadata={"protocol": protocol})
        except Exception as exc:
            self.logger.error("DefiLlamaCollector.fetch_protocol failed: %s", exc)
            return CollectionResult(errors=[str(exc)])
