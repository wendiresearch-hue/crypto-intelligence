"""Dune Analytics collector — run and retrieve custom SQL queries."""

from typing import Any

import aiohttp

from core.exceptions import APIAuthError, IngestionError
from core.types import CollectionResult
from ingestion.base import BaseCollector

_BASE_URL = "https://api.dune.com/api/v1"


class DuneCollector(BaseCollector):
    """Executes Dune Analytics queries and retrieves results."""

    def _headers(self) -> dict[str, str]:
        key = self.config.onchain.dune_api_key
        if not key:
            raise APIAuthError("DUNE_API_KEY is not configured")
        return {"X-Dune-API-Key": key}

    async def fetch(self, query_id: int = 0, **kwargs: Any) -> CollectionResult:
        """Execute a Dune query and return the latest results.

        Args:
            query_id: Numeric Dune query ID.

        Returns:
            CollectionResult with query result rows.
        """
        return await self.get_query_results(query_id)

    async def execute_query(self, query_id: int) -> str:
        """Trigger a query execution and return the execution ID.

        Args:
            query_id: Dune query ID to execute.

        Returns:
            Execution ID string.
        """
        url = f"{_BASE_URL}/query/{query_id}/execute"

        async with aiohttp.ClientSession(headers=self._headers()) as session:
            async with session.post(url) as resp:
                if resp.status not in (200, 202):
                    raise IngestionError(f"Dune execute HTTP {resp.status}")
                body = await resp.json()
                return body["execution_id"]

    async def get_query_results(self, query_id: int) -> CollectionResult:
        """Fetch the latest cached results for a query without re-executing.

        Args:
            query_id: Dune query ID.

        Returns:
            CollectionResult with result rows.
        """
        url = f"{_BASE_URL}/query/{query_id}/results"

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession(headers=self._headers()) as session:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        raise IngestionError(f"Dune results HTTP {resp.status}")
                    body = await resp.json()
                    return body.get("result", {}).get("rows", [])

        try:
            rows = await self._retry(lambda: _get())
            self.logger.info("Dune query %d: %d rows", query_id, len(rows))
            return CollectionResult(data=rows, metadata={"query_id": query_id})
        except Exception as exc:
            self.logger.error("DuneCollector.get_query_results failed: %s", exc)
            return CollectionResult(errors=[str(exc)])
