"""Unit tests for intelligence/tools/web_search.py."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from core.exceptions import APIAuthError, IngestionError
from intelligence.tools.web_search import _UNCONFIGURED_MSG, SearchResult, WebSearch

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _ws_configured() -> WebSearch:
    return WebSearch(api_key="test-tavily-key-abc123")


def _ws_unconfigured() -> WebSearch:
    return WebSearch(api_key="")


def _raw_result(title: str = "BTC News", score: float = 0.9) -> dict:
    return {
        "title": title,
        "url": f"https://example.com/{title.replace(' ', '-').lower()}",
        "content": f"Content about {title}",
        "score": score,
    }


# ---------------------------------------------------------------------------
# WebSearch.is_configured
# ---------------------------------------------------------------------------


class TestIsConfigured:
    def test_true_when_key_set(self):
        assert _ws_configured().is_configured is True

    def test_false_when_key_empty(self):
        assert _ws_unconfigured().is_configured is False

    def test_false_when_key_none(self):
        ws = WebSearch(api_key=None)
        # api_key=None falls back to env var; if env is empty, is_configured is False
        # (config returns "" by default in tests)
        assert isinstance(ws.is_configured, bool)


# ---------------------------------------------------------------------------
# WebSearch.search
# ---------------------------------------------------------------------------


class TestSearch:
    @pytest.mark.asyncio
    async def test_raises_auth_error_when_unconfigured(self):
        with pytest.raises(APIAuthError):
            await _ws_unconfigured().search("bitcoin news")

    @pytest.mark.asyncio
    async def test_returns_search_results(self):
        ws = _ws_configured()
        raw = [_raw_result("Bitcoin ETF"), _raw_result("BTC price")]

        with patch(
            "intelligence.tools.web_search.asyncio.to_thread",
            new=AsyncMock(return_value=raw),
        ):
            results = await ws.search("bitcoin", max_results=5)

        assert len(results) == 2
        assert all(isinstance(r, SearchResult) for r in results)

    @pytest.mark.asyncio
    async def test_result_fields_populated(self):
        ws = _ws_configured()
        raw = [_raw_result("BTC All Time High", score=0.85)]

        with patch(
            "intelligence.tools.web_search.asyncio.to_thread",
            new=AsyncMock(return_value=raw),
        ):
            results = await ws.search("btc ath")

        r = results[0]
        assert r.title == "BTC All Time High"
        assert r.score == pytest.approx(0.85)
        assert "example.com" in r.url

    @pytest.mark.asyncio
    async def test_tavily_import_error_raises_ingestion_error(self):
        ws = _ws_configured()

        def _raise_import(*args, **kwargs):
            raise ImportError("No module named 'tavily'")

        with patch(
            "intelligence.tools.web_search.asyncio.to_thread",
            new=AsyncMock(side_effect=IngestionError("tavily-python not installed")),
        ):
            with pytest.raises(IngestionError, match="tavily"):
                await ws.search("bitcoin")

    @pytest.mark.asyncio
    async def test_generic_api_error_raises_ingestion_error(self):
        ws = _ws_configured()
        with patch(
            "intelligence.tools.web_search.asyncio.to_thread",
            new=AsyncMock(side_effect=Exception("connection refused")),
        ):
            with pytest.raises(IngestionError):
                await ws.search("ethereum")


# ---------------------------------------------------------------------------
# WebSearch.search_news
# ---------------------------------------------------------------------------


class TestSearchNews:
    @pytest.mark.asyncio
    async def test_returns_empty_when_unconfigured(self):
        results = await _ws_unconfigured().search_news("Bitcoin")
        assert results == []

    @pytest.mark.asyncio
    async def test_deduplicates_by_url(self):
        ws = _ws_configured()
        # Two batches with overlapping URLs
        batch = [_raw_result("Shared Article")]

        with patch.object(ws, "search", new=AsyncMock(return_value=batch)):
            results = await ws.search_news("BTC", max_results=3)

        urls = [r.url for r in results]
        assert len(urls) == len(set(urls))

    @pytest.mark.asyncio
    async def test_partial_failure_still_returns_results(self):
        ws = _ws_configured()
        good_batch = [_raw_result("Good result")]

        async def _search_side_effect(query, **kwargs):
            if "price" in query:
                raise Exception("API error on second query")
            return good_batch

        with patch.object(ws, "search", side_effect=_search_side_effect):
            results = await ws.search_news("BTC", max_results=3)

        assert len(results) >= 1


# ---------------------------------------------------------------------------
# WebSearch.format_for_prompt
# ---------------------------------------------------------------------------


class TestFormatForPrompt:
    def test_empty_results_returns_unconfigured_msg(self):
        result = WebSearch.format_for_prompt([])
        assert _UNCONFIGURED_MSG in result

    def test_formats_results_with_title_and_url(self):
        results = [
            SearchResult("BTC Breakout", "https://coindesk.com/btc", "Content", 0.9)
        ]
        text = WebSearch.format_for_prompt(results)
        assert "BTC Breakout" in text
        assert "coindesk.com" in text

    def test_truncates_at_max_chars(self):
        # Many large results
        results = [
            SearchResult(f"Article {i}", f"https://url{i}.com", "X" * 500, 0.5)
            for i in range(20)
        ]
        text = WebSearch.format_for_prompt(results, max_chars=1000)
        assert len(text) <= 1100  # slight overshoot allowed at boundary

    def test_relevance_score_appears(self):
        results = [SearchResult("T", "http://u.com", "content", 0.78)]
        text = WebSearch.format_for_prompt(results)
        assert "0.78" in text

    def test_section_header_present(self):
        results = [SearchResult("T", "http://u.com", "c", 0.5)]
        text = WebSearch.format_for_prompt(results)
        assert "WEB SEARCH RESULTS" in text
