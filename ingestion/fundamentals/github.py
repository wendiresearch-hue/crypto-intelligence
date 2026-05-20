"""GitHub collector — commit activity, contributors, and dev metrics."""

from typing import Any

import aiohttp

from core.exceptions import IngestionError, RateLimitError
from core.types import CollectionResult
from ingestion.base import BaseCollector

_BASE_URL = "https://api.github.com"


class GitHubCollector(BaseCollector):
    """Fetches GitHub repository activity metrics.

    Rate limit: 60 req/hour (unauthenticated), 5000 req/hour (authenticated).
    """

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/vnd.github.v3+json"}
        token = self.config.social.twitter_bearer_token  # reuse GH token if set via env
        if token:
            headers["Authorization"] = f"token {token}"
        return headers

    async def fetch(
        self, repo: str = "bitcoin/bitcoin", **kwargs: Any
    ) -> CollectionResult:
        """Fetch commit activity for a repository.

        Args:
            repo: GitHub ``owner/repo`` string.

        Returns:
            CollectionResult with weekly commit data.
        """
        return await self.fetch_commit_activity(repo)

    async def fetch_commit_activity(self, repo: str) -> CollectionResult:
        """Fetch the last 52 weeks of commit activity.

        Args:
            repo: GitHub ``owner/repo`` string.

        Returns:
            CollectionResult with commit count per week.
        """
        url = f"{_BASE_URL}/repos/{repo}/stats/commit_activity"

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession(headers=self._headers()) as session:
                async with session.get(url) as resp:
                    if resp.status == 429:
                        raise RateLimitError("GitHub rate limit exceeded")
                    if resp.status == 202:
                        return []  # GitHub is computing — retry later
                    if resp.status != 200:
                        raise IngestionError(f"GitHub HTTP {resp.status}")
                    return await resp.json()

        try:
            data = await self._retry(lambda: _get())
            total_commits = sum(w.get("total", 0) for w in data) if data else 0
            self.logger.info("GitHub %s: %d commits (52w)", repo, total_commits)
            return CollectionResult(
                data=data, metadata={"repo": repo, "total_commits_52w": total_commits}
            )
        except Exception as exc:
            self.logger.error("GitHubCollector.fetch_commit_activity failed: %s", exc)
            return CollectionResult(errors=[str(exc)])

    async def fetch_contributors(self, repo: str, limit: int = 30) -> CollectionResult:
        """Fetch top contributors for a repository.

        Args:
            repo: GitHub ``owner/repo`` string.
            limit: Number of contributors to return.

        Returns:
            CollectionResult with contributor data.
        """
        url = f"{_BASE_URL}/repos/{repo}/contributors"
        params = {"per_page": limit, "anon": False}

        async def _get() -> list[dict]:
            async with aiohttp.ClientSession(headers=self._headers()) as session:
                async with session.get(url, params=params) as resp:
                    if resp.status != 200:
                        raise IngestionError(f"GitHub contributors HTTP {resp.status}")
                    return await resp.json()

        try:
            data = await self._retry(lambda: _get())
            return CollectionResult(data=data, metadata={"repo": repo})
        except Exception as exc:
            self.logger.error("GitHubCollector.fetch_contributors failed: %s", exc)
            return CollectionResult(errors=[str(exc)])
