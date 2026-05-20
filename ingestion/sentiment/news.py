"""NewsAPI + RSS aggregator for crypto news sentiment."""

from typing import Any

import aiohttp

from core.exceptions import APIAuthError, IngestionError, RateLimitError
from core.types import CollectionResult
from ingestion.base import BaseCollector

_NEWSAPI_URL = "https://newsapi.org/v2/everything"


class NewsCollector(BaseCollector):
    """Fetches crypto news articles from NewsAPI and RSS feeds."""

    def _headers(self) -> dict[str, str]:
        key = self.config.social.newsapi_key
        if not key:
            raise APIAuthError("NEWSAPI_KEY is not configured")
        return {"X-Api-Key": key}

    async def fetch(
        self,
        query: str = "bitcoin OR ethereum OR crypto",
        language: str = "en",
        page_size: int = 50,
        **kwargs: Any,
    ) -> CollectionResult:
        """Fetch recent news articles matching a query.

        Args:
            query: Search query (supports NewsAPI query syntax).
            language: Two-letter language code.
            page_size: Number of articles to return (max 100).

        Returns:
            CollectionResult with article dicts.
        """
        params: dict[str, str | int] = {
            "q": query,
            "language": language,
            "pageSize": page_size,
            "sortBy": "publishedAt",
        }

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession(headers=self._headers()) as session:
                async with session.get(_NEWSAPI_URL, params=params) as resp:
                    if resp.status == 429:
                        raise RateLimitError("NewsAPI rate limit exceeded")
                    if resp.status in (401, 403):
                        raise APIAuthError("NewsAPI key invalid")
                    if resp.status != 200:
                        raise IngestionError(f"NewsAPI HTTP {resp.status}")
                    body = await resp.json()
                    return body.get("articles", [])

        try:
            data = await self._retry(lambda: _get())
            self.logger.info("NewsAPI: %d articles for '%s'", len(data), query)
            return CollectionResult(data=data, metadata={"query": query})
        except Exception as exc:
            self.logger.error("NewsCollector.fetch failed: %s", exc)
            return CollectionResult(errors=[str(exc)])
