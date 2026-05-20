"""Research Agent — grounded news and event synthesis using web search.

The agent no longer asks the LLM to hallucinate news from training data.
Instead it:
  1. Fetches real search results from Tavily (when configured).
  2. Injects those results as grounding context in the LLM prompt.
  3. Asks the LLM to *synthesize* the retrieved content, not generate from memory.

When Tavily is not configured a clear note is injected into the prompt so the
LLM knows it must caveat its output accordingly — avoiding silent hallucination.

Output contract: {coin, raw_research, items[], sources[], confidence}
"""

from __future__ import annotations

import re
from typing import Any

from anthropic.types import TextBlock

from core.types import AgentOutput
from intelligence.agents.base_agent import BaseAgent
from intelligence.prompts.system_prompts import RESEARCH_AGENT_SYSTEM_PROMPT
from intelligence.tools.web_search import WebSearch


class ResearchAgent(BaseAgent):
    """Gathers grounded news, events, and on-chain developments for a coin."""

    @property
    def system_prompt(self) -> str:
        return RESEARCH_AGENT_SYSTEM_PROMPT

    @staticmethod
    def _derive_confidence(text: str) -> float:
        """Score output quality from text content alone.

        Args:
            text: LLM response text to evaluate.

        Returns:
            Confidence float in [0.0, 0.90].  Returns 0.1 for short/empty output.
        """
        if len(text) < 100:
            return 0.1
        has_source = bool(re.search(r'"source"\s*:', text, re.IGNORECASE))
        has_relevance = bool(re.search(r"relevance_score", text, re.IGNORECASE))
        has_timestamp = bool(re.search(r"\d{4}-\d{2}-\d{2}", text))
        struct_bonus = 0.15 * has_source + 0.10 * has_relevance + 0.05 * has_timestamp
        return round(min(0.90, 0.40 + struct_bonus), 3)

    async def run(self, coin: str = "Bitcoin", **kwargs: Any) -> AgentOutput:
        """Gather grounded research for a coin via web search + LLM synthesis.

        Flow:
          1. Try Tavily web search for recent news and on-chain developments.
          2. Format retrieved content as LLM grounding context.
          3. Ask the LLM to synthesize the context into structured research items.

        Args:
            coin: Full coin name or ticker (e.g. ``"Solana"``).

        Returns:
            AgentOutput with:
            - ``content["raw_research"]``: Full LLM synthesis text.
            - ``content["items"]``: Parsed structured items (when Tavily is available).
            - ``content["search_grounded"]``: True if real search results were used.
            - ``sources``: List of source URLs from web search.
        """
        ws = WebSearch()
        search_results = []
        sources: list[str] = []

        if ws.is_configured:
            try:
                search_results = await ws.search_news(coin, days=2)
                sources = [r.url for r in search_results if r.url]
                self.logger.info(
                    "ResearchAgent: %d search results for %s", len(search_results), coin
                )
            except Exception as exc:
                self.logger.warning("ResearchAgent: web search failed: %s", exc)

        search_context = (
            ws.format_for_prompt(search_results)
            if search_results
            else ws.UNCONFIGURED_MSG
        )
        search_grounded = bool(search_results)

        messages = [
            {
                "role": "user",
                "content": (
                    f"You are researching {coin} for an institutional crypto brief.\n\n"
                    f"RETRIEVED CONTEXT (ground your analysis on this):\n{search_context}\n\n"
                    "Based ONLY on the retrieved content above, produce structured research items.\n"
                    "For each item output:\n"
                    '{\n  "source": "...",\n  "timestamp": "ISO-8601 or approximate",\n'
                    '  "content": "brief factual summary (max 100 words)",\n'
                    '  "relevance_score": 0.0-1.0,\n  "url": "..."\n}\n\n'
                    "If the retrieved context is unavailable or insufficient, "
                    "say INSUFFICIENT DATA — do not invent facts."
                ),
            }
        ]

        try:
            response = await self._acall_llm(messages, max_tokens=2048)
            text = next(
                (b.text for b in response.content if isinstance(b, TextBlock)), ""
            )
            items = _parse_items(text)
            text_conf = ResearchAgent._derive_confidence(text)
            grounding_bonus = 0.25 if search_grounded else 0.0
            n_bonus = min(0.10, len(search_results) * 0.02)
            confidence = round(min(0.90, text_conf + grounding_bonus + n_bonus), 3)

            self.logger.info(
                "ResearchAgent: %s complete (grounded=%s confidence=%.2f items=%d)",
                coin,
                search_grounded,
                confidence,
                len(items),
            )
            return self._build_output(
                content={
                    "coin": coin,
                    "raw_research": text,
                    "items": items,
                    "search_grounded": search_grounded,
                },
                confidence=confidence,
                sources=sources or ["llm_synthesis"],
            )
        except Exception as exc:
            return self._error_output(exc)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_items(text: str) -> list[dict]:
    """Extract JSON-like research items from the LLM response.

    Looks for ``{"source": ...}`` blocks using a simple regex.  Returns an
    empty list when the LLM produces free-form prose.
    """
    import json

    items = []
    # Find all {...} blocks that look like structured items
    for match in re.finditer(r"\{[^{}]+\}", text, re.DOTALL):
        try:
            obj = json.loads(match.group())
            if "source" in obj or "content" in obj:
                items.append(obj)
        except (json.JSONDecodeError, ValueError):
            pass
    return items
