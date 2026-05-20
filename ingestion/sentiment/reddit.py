"""Reddit PRAW collector — subreddit posts and comment sentiment."""

from typing import Any

from core.exceptions import APIAuthError, IngestionError
from core.types import CollectionResult
from ingestion.base import BaseCollector


class RedditCollector(BaseCollector):
    """Fetches posts from crypto subreddits via PRAW (sync) wrapped in asyncio."""

    def _get_reddit(self) -> Any:
        """Return an authenticated PRAW Reddit instance."""
        try:
            import praw  # type: ignore[import-untyped]
        except ImportError as exc:
            raise IngestionError(
                "praw is not installed — run: pip install praw"
            ) from exc

        cfg = self.config.social
        if not cfg.reddit_client_id or not cfg.reddit_client_secret:
            raise APIAuthError("REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET not configured")

        return praw.Reddit(
            client_id=cfg.reddit_client_id,
            client_secret=cfg.reddit_client_secret,
            user_agent="crypto-intel/0.1",
        )

    async def fetch(
        self,
        subreddit: str = "cryptocurrency",
        limit: int = 50,
        sort: str = "hot",
        **kwargs: Any,
    ) -> CollectionResult:
        """Fetch posts from a subreddit.

        Args:
            subreddit: Subreddit name without the ``r/`` prefix.
            limit: Number of posts to fetch (max 100).
            sort: Sort order — ``"hot"``, ``"new"``, ``"top"``.

        Returns:
            CollectionResult with post dicts.
        """
        import asyncio

        def _sync_fetch() -> list[dict]:
            reddit = self._get_reddit()
            sub = reddit.subreddit(subreddit)
            posts_iter = getattr(sub, sort)(limit=limit)
            return [
                {
                    "id": p.id,
                    "title": p.title,
                    "score": p.score,
                    "upvote_ratio": p.upvote_ratio,
                    "num_comments": p.num_comments,
                    "created_utc": p.created_utc,
                    "url": p.url,
                    "selftext": p.selftext[:500],
                }
                for p in posts_iter
            ]

        try:
            loop = asyncio.get_event_loop()
            data = await loop.run_in_executor(None, _sync_fetch)
            self.logger.info("Reddit r/%s: %d posts (%s)", subreddit, len(data), sort)
            return CollectionResult(
                data=data, metadata={"subreddit": subreddit, "sort": sort}
            )
        except Exception as exc:
            self.logger.error("RedditCollector.fetch failed: %s", exc)
            return CollectionResult(errors=[str(exc)])
