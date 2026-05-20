"""Web search tool — Tavily integration with async support and graceful fallback.

Design principles:
- ``is_configured`` guards every call so agents never crash when the key is absent.
- ``search()`` runs the synchronous Tavily client in a thread pool so it does not
  block the asyncio event loop during parallel agent execution.
- Results are lightweight ``SearchResult`` dataclasses; ``format_for_prompt()``
  converts them into LLM-ready text so agents can ground their reasoning in
  retrieved facts rather than hallucinated news.
- When Tavily is unavailable a clearly-labelled fallback message is returned so
  callers can distinguish "search ran but found nothing" from "search not configured".

Usage in agents::

    ws = WebSearch()
    if ws.is_configured:
        results = await ws.search_news("Solana")
        context = ws.format_for_prompt(results)
    else:
        context = ws.UNCONFIGURED_MSG
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, cast

from core.config import get_config
from core.exceptions import APIAuthError, IngestionError
from core.logger import get_logger

logger = get_logger(__name__)

# Shown in LLM prompt when Tavily is not configured
_UNCONFIGURED_MSG = (
    "[Web search unavailable — TAVILY_API_KEY not configured. "
    "Analysis is based on training data only. Verify claims independently.]"
)


@dataclass(frozen=True)
class SearchResult:
    """Single web search result.

    Attributes:
        title: Page / article title.
        url: Source URL.
        content: Extracted text snippet.
        score: Relevance score (0–1) from Tavily.
    """

    title: str
    url: str
    content: str
    score: float = 0.0


class WebSearch:
    """Async wrapper around the Tavily search API.

    Args:
        api_key: Tavily API key.  Defaults to ``TAVILY_API_KEY`` env var.
        max_results: Default number of results per search.
        search_depth: ``"basic"`` (fast) or ``"advanced"`` (more thorough).
    """

    UNCONFIGURED_MSG: str = _UNCONFIGURED_MSG

    def __init__(
        self,
        api_key: str | None = None,
        max_results: int = 5,
        search_depth: str = "basic",
    ) -> None:
        cfg = get_config()
        # None → use env/config; "" → explicitly empty (unconfigured)
        self._api_key = (
            api_key if api_key is not None else (cfg.search.tavily_api_key or "")
        )
        self.max_results = max_results
        self.search_depth = search_depth

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @property
    def is_configured(self) -> bool:
        """True if a non-empty API key is available."""
        return bool(self._api_key)

    async def search(
        self,
        query: str,
        max_results: int | None = None,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
    ) -> list[SearchResult]:
        """Execute a web search and return structured results.

        Runs the synchronous Tavily client inside ``asyncio.to_thread()``
        so the event loop stays unblocked.

        Args:
            query: Free-text search query.
            max_results: Override the instance default.
            include_domains: Restrict results to these domains.
            exclude_domains: Exclude these domains from results.

        Returns:
            List of :class:`SearchResult` objects, sorted by relevance.

        Raises:
            APIAuthError: When the API key is not configured.
            IngestionError: On network or API errors.
        """
        if not self.is_configured:
            raise APIAuthError("TAVILY_API_KEY is not configured")

        n = max_results if max_results is not None else self.max_results

        def _sync_search() -> list[dict[str, Any]]:
            try:
                from tavily import TavilyClient  # type: ignore[import-untyped]
            except ImportError as exc:
                raise IngestionError(
                    "tavily-python not installed — run: pip install tavily-python"
                ) from exc

            client = TavilyClient(api_key=self._api_key)
            kwargs: dict[str, Any] = {
                "query": query,
                "max_results": n,
                "search_depth": self.search_depth,
            }
            if include_domains:
                kwargs["include_domains"] = include_domains
            if exclude_domains:
                kwargs["exclude_domains"] = exclude_domains

            response = client.search(**kwargs)
            return response.get("results", [])

        try:
            raw: list[dict] = await asyncio.to_thread(_sync_search)
            results = [
                SearchResult(
                    title=r.get("title", ""),
                    url=r.get("url", ""),
                    content=r.get("content", ""),
                    score=float(r.get("score", 0)),
                )
                for r in raw
            ]
            logger.info(
                "WebSearch: '%s' → %d results (depth=%s)",
                query[:60],
                len(results),
                self.search_depth,
            )
            return results
        except (APIAuthError, IngestionError):
            raise
        except Exception as exc:
            raise IngestionError(f"Tavily search failed: {exc}") from exc

    async def search_news(
        self,
        coin: str,
        days: int = 2,
        max_results: int | None = None,
    ) -> list[SearchResult]:
        """Search for recent news and developments about a cryptocurrency.

        Runs two complementary queries (news + on-chain / technical) and
        returns the merged, de-duplicated results ranked by score.

        Args:
            coin: Full name or ticker (e.g. ``"Bitcoin"`` or ``"BTC"``).
            days: Recency filter in days (passed as a query hint).
            max_results: Override the instance default per query.

        Returns:
            Merged :class:`SearchResult` list.
        """
        if not self.is_configured:
            return []

        n = max_results or self.max_results
        queries = [
            f"{coin} cryptocurrency news latest {days} days",
            f"{coin} price analysis on-chain metrics",
        ]

        tasks = [self.search(q, max_results=n) for q in queries]
        all_results_nested = await asyncio.gather(*tasks, return_exceptions=True)

        seen_urls: set[str] = set()
        merged: list[SearchResult] = []
        for batch in all_results_nested:
            if isinstance(batch, Exception):
                logger.warning("WebSearch news query failed: %s", batch)
                continue
            batch_results = cast(
                list[SearchResult], batch
            )  # narrowed after Exception check
            for r in batch_results:
                if isinstance(r, dict):
                    r = SearchResult(
                        title=r.get("title", ""),
                        url=r.get("url", ""),
                        content=r.get("content", ""),
                        score=float(r.get("score", 0)),
                    )
                if r.url not in seen_urls:
                    seen_urls.add(r.url)
                    merged.append(r)

        # Sort by score descending, keep top N
        merged.sort(key=lambda r: r.score, reverse=True)
        return merged[: n * 2]

    # ------------------------------------------------------------------
    # Formatting for LLM injection
    # ------------------------------------------------------------------

    @staticmethod
    def format_for_prompt(results: list[SearchResult], max_chars: int = 3000) -> str:
        """Format search results as an LLM-ready context block.

        Args:
            results: Search results to format.
            max_chars: Hard truncation to stay within token budgets.

        Returns:
            Formatted string ready for LLM prompt injection, or
            :attr:`UNCONFIGURED_MSG` if the list is empty.
        """
        if not results:
            return _UNCONFIGURED_MSG

        lines: list[str] = ["=== WEB SEARCH RESULTS ==="]
        total = 0

        for i, r in enumerate(results, 1):
            snippet = (
                f"[{i}] {r.title}\n"
                f"URL: {r.url}\n"
                f"Relevance: {r.score:.2f}\n"
                f"{r.content}\n"
                f"---\n"
            )
            if total + len(snippet) > max_chars:
                break
            lines.append(snippet)
            total += len(snippet)

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Module-level convenience function (backward compatible)
# ---------------------------------------------------------------------------


async def search(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Search the web using Tavily.  Backward-compatible shim.

    Args:
        query: Search query.
        max_results: Number of results.

    Returns:
        List of dicts with ``title``, ``url``, ``content``, ``score`` keys.

    Raises:
        APIAuthError: If TAVILY_API_KEY is not configured.
        IngestionError: On API errors.
    """
    ws = WebSearch(max_results=max_results)
    results = await ws.search(query)
    return [
        {"title": r.title, "url": r.url, "content": r.content, "score": str(r.score)}
        for r in results
    ]
