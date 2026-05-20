"""Twitter/X API v2 collector — keyword search and recent tweets."""

from typing import Any

import aiohttp

from core.exceptions import APIAuthError, IngestionError, RateLimitError
from core.types import CollectionResult
from ingestion.base import BaseCollector

_BASE_URL = "https://api.twitter.com/2"


class TwitterCollector(BaseCollector):
    """Fetches tweets from Twitter API v2.

    Rate limit: 300 requests per 15 min window (bearer token).
    """

    def _headers(self) -> dict[str, str]:
        token = self.config.social.twitter_bearer_token
        if not token:
            raise APIAuthError("TWITTER_BEARER_TOKEN is not configured")
        return {"Authorization": f"Bearer {token}"}

    async def fetch(
        self, query: str = "bitcoin", max_results: int = 100, **kwargs: Any
    ) -> CollectionResult:
        """Search recent tweets matching a query.

        Args:
            query: Search query string (supports Twitter query syntax).
            max_results: Number of tweets to return (10-100).

        Returns:
            CollectionResult with tweet objects.
        """
        url = f"{_BASE_URL}/tweets/search/recent"
        params: dict[str, str | int] = {
            "query": f"{query} -is:retweet lang:en",
            "max_results": min(max_results, 100),
            "tweet.fields": "created_at,public_metrics,author_id",
        }

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession(headers=self._headers()) as session:
                async with session.get(url, params=params) as resp:
                    if resp.status == 429:
                        raise RateLimitError("Twitter rate limit exceeded")
                    if resp.status in (401, 403):
                        raise APIAuthError("Twitter bearer token invalid")
                    if resp.status != 200:
                        raise IngestionError(f"Twitter API HTTP {resp.status}")
                    body = await resp.json()
                    return body.get("data", [])

        try:
            data = await self._retry(lambda: _get())
            self.logger.info("Twitter: %d tweets for query '%s'", len(data), query)
            return CollectionResult(data=data, metadata={"query": query})
        except Exception as exc:
            self.logger.error("TwitterCollector.fetch failed: %s", exc)
            return CollectionResult(errors=[str(exc)])
