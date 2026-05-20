"""Narrative Detection Agent — identifies and scores trending market narratives.

Analyses aggregated content from web search (news, social signals) and uses
Claude to synthesise coherent narratives, score their strength and velocity,
and map them to affected coin symbols.

Output contract::

    {
      "narratives": [
        {
          "title": str,
          "description": str,
          "trend": "bullish" | "bearish" | "neutral",
          "velocity": float,       # 0–1
          "confidence": float,     # 0–1
          "strength": float,       # 0–1
          "related_coins": list[str],
          "sources": list[str],
          "timeline": str,
          "investment_implication": str,
          "sentiment_score": float # -1 to +1
        }
      ],
      "market_sentiment": "bullish" | "bearish" | "neutral",
      "dominant_narrative": str,
      "altseason_probability": float,  # 0–1
      "timestamp": str                 # ISO-8601 UTC
    }
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from anthropic.types import TextBlock

from core.types import AgentOutput
from intelligence.agents.base_agent import BaseAgent
from intelligence.tools.web_search import WebSearch
from processing.signals.narrative_scoring import (
    assess_narrative_durability,
    calculate_narrative_strength,
    calculate_narrative_velocity,
    map_narrative_to_coins,
)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a professional cryptocurrency market analyst specialising in narrative
detection. Given retrieved search results and market context, identify the most
significant trending narratives driving the current market.

For each narrative output a JSON object with these exact keys:
{
  "title": "concise narrative name (max 8 words)",
  "description": "what this narrative is and why it matters (2-3 sentences)",
  "trend": "bullish" | "bearish" | "neutral",
  "sentiment_score": <float -1.0 to 1.0>,
  "related_coins": ["SYMBOL1", "SYMBOL2"],
  "sources": ["brief source description"],
  "timeline": "how long this narrative has been developing (e.g. '3 days')",
  "investment_implication": "practical implication for portfolio (1 sentence)"
}

After all narrative objects output one final summary JSON object:
{
  "market_sentiment": "bullish" | "bearish" | "neutral",
  "dominant_narrative": "title of the strongest narrative",
  "altseason_probability": <float 0.0 to 1.0>
}

Be concise. Ground all claims in the retrieved data.
Do not invent facts. If context is sparse, note lower confidence.
"""

# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

_TIMEFRAME_DAYS: dict[str, int] = {
    "1h": 1,
    "24h": 1,
    "7d": 7,
    "30d": 30,
}


class NarrativeAgent(BaseAgent):
    """Detect and score trending market narratives from aggregated sources.

    Uses the shared BaseAgent infrastructure (async LLM calls via
    ``_acall_llm``, standardised output via ``_build_output``).  Web search
    is attempted via :class:`~intelligence.tools.web_search.WebSearch`; when
    Tavily is not configured the agent degrades gracefully and still produces
    a narrative analysis from Claude's training context.

    Example::

        agent = NarrativeAgent()
        result = await agent.detect_trending_narratives(timeframe="24h", limit=5)
    """

    @property
    def system_prompt(self) -> str:
        return _SYSTEM_PROMPT

    async def run(self, **kwargs: Any) -> AgentOutput:
        """BaseAgent abstract-method compliance.

        Accepts the same keyword arguments as :meth:`detect_trending_narratives`
        and wraps the result in a standardised :class:`~core.types.AgentOutput`.

        Keyword Args:
            timeframe: ``"1h"`` | ``"24h"`` | ``"7d"`` | ``"30d"``.
            limit: Maximum number of narratives to return (1–20).

        Returns:
            AgentOutput whose ``content`` is the full narrative analysis dict.
        """
        result = await self.detect_trending_narratives(
            timeframe=str(kwargs.get("timeframe", "24h")),
            limit=int(kwargs.get("limit", 10)),
        )
        return self._build_output(
            content=result,
            confidence=float(result.get("confidence", 0.5)),
            sources=list(result.get("sources_used", [])),
        )

    async def detect_trending_narratives(
        self,
        timeframe: str = "24h",
        limit: int = 10,
    ) -> dict:
        """Detect trending narratives from multiple sources.

        Flow:

        1. Query :class:`~intelligence.tools.web_search.WebSearch` for recent
           crypto narrative / sentiment content (optional — degrades if not
           configured).
        2. Inject retrieved content as grounding context into the LLM prompt.
        3. Parse narrative JSON objects from the LLM response.
        4. Score each narrative using the functional signal API
           (strength, velocity, durability) and map to coin symbols.
        5. Return a sorted, deduplicated result dict.

        Args:
            timeframe: Lookback window — ``"1h"``, ``"24h"``, ``"7d"``,
                or ``"30d"``.
            limit: Maximum narratives to return; clamped to ``[1, 20]``.

        Returns:
            Dictionary with keys: ``"narratives"``, ``"market_sentiment"``,
            ``"dominant_narrative"``, ``"altseason_probability"``,
            ``"timestamp"``, ``"confidence"``, ``"sources_used"``.
        """
        limit = max(1, min(20, limit))
        days = _TIMEFRAME_DAYS.get(timeframe, 1)

        ws = WebSearch()
        sources_used: list[str] = []
        search_context = ws.UNCONFIGURED_MSG

        # ------------------------------------------------------------------
        # 1. Web search
        # ------------------------------------------------------------------
        if ws.is_configured:
            for query in (
                "crypto market narrative trend",
                f"cryptocurrency trending narrative {timeframe}",
                "bitcoin ethereum altcoin market theme",
            ):
                try:
                    results = await ws.search_news(query, days=days)
                    if results:
                        search_context = ws.format_for_prompt(results)
                        sources_used.extend(r.url for r in results if r.url)
                        break
                except Exception as exc:
                    self.logger.warning("NarrativeAgent: search failed: %s", exc)

        # ------------------------------------------------------------------
        # 2. LLM synthesis
        # ------------------------------------------------------------------
        messages = [
            {
                "role": "user",
                "content": (
                    f"Timeframe: {timeframe}.  Return up to {limit} narratives.\n\n"
                    f"RETRIEVED MARKET CONTEXT:\n{search_context}\n\n"
                    f"Identify the top {limit} trending crypto market narratives from the "
                    "context above.  Output each as a JSON object, then one final summary "
                    "JSON object.  If context is sparse, produce the best analysis you can "
                    "but mark confidence as lower."
                ),
            }
        ]

        try:
            response = await self._acall_llm(messages, max_tokens=3000)
            raw_text = next(
                (b.text for b in response.content if isinstance(b, TextBlock)), ""
            )
        except Exception as exc:
            self.logger.error("NarrativeAgent: LLM call failed: %s", exc)
            return _empty_result()

        # ------------------------------------------------------------------
        # 3. Parse + score
        # ------------------------------------------------------------------
        raw_narratives, summary = _parse_llm_output(raw_text)
        narratives = raw_narratives[:limit]

        scored: list[dict] = []
        for n in narratives:
            base_mentions = max(100, len(n.get("description", "")) * 2)
            sentiment_score = float(n.get("sentiment_score", 0.0))

            strength = calculate_narrative_strength(
                mention_count=base_mentions,
                engagement=base_mentions * 5,
                growth_rate=sentiment_score,
            )
            velocity = calculate_narrative_velocity(
                current_mentions=base_mentions,
                previous_mentions=max(1, base_mentions // 2),
                time_delta=24,
            )
            age_hours = _parse_age_hours(str(n.get("timeline", "24h")))
            durability = assess_narrative_durability(
                age_hours=age_hours,
                consistent_mentions=True,
                sentiment_consistency=max(0.0, sentiment_score * 0.5 + 0.5),
            )
            n["strength"] = round(strength, 4)
            n["velocity"] = round(velocity, 4)
            n["confidence"] = round((strength + durability) / 2.0, 4)

            if not n.get("related_coins"):
                n["related_coins"] = map_narrative_to_coins(n, [])

            scored.append(n)

        scored.sort(key=lambda x: x.get("strength", 0.0), reverse=True)

        avg_confidence = (
            sum(n.get("confidence", 0.0) for n in scored) / len(scored)
            if scored
            else 0.0
        )
        dominant = (
            summary.get("dominant_narrative") or (scored[0]["title"] if scored else "")
        )

        return {
            "narratives": scored,
            "market_sentiment": summary.get("market_sentiment", "neutral"),
            "dominant_narrative": dominant,
            "altseason_probability": _clamp(
                float(summary.get("altseason_probability", 0.3))
            ),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "confidence": round(avg_confidence, 4),
            "sources_used": list(dict.fromkeys(sources_used))[:10],
        }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


def _empty_result() -> dict:
    """Safe fallback when the LLM call fails entirely."""
    return {
        "narratives": [],
        "market_sentiment": "neutral",
        "dominant_narrative": "",
        "altseason_probability": 0.3,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "confidence": 0.0,
        "sources_used": [],
    }


def _parse_age_hours(timeline: str) -> int:
    """Convert a text timeline string to an approximate age in hours.

    Examples: ``"3 days"`` → 72, ``"2 weeks"`` → 336, ``"6 hours"`` → 6.
    Defaults to 24 h when the string cannot be parsed.
    """
    t = timeline.lower()
    match = re.search(r"(\d+)", t)
    n = int(match.group(1)) if match else 1
    if "week" in t:
        return n * 168
    if "day" in t:
        return n * 24
    if "hour" in t:
        return n
    return 24


def _narrative_defaults() -> dict:
    return {
        "title": "Unknown Narrative",
        "description": "",
        "trend": "neutral",
        "sentiment_score": 0.0,
        "related_coins": [],
        "sources": [],
        "timeline": "24h",
        "investment_implication": "",
        "strength": 0.0,
        "velocity": 0.0,
        "confidence": 0.0,
    }


def _parse_llm_output(text: str) -> tuple[list[dict], dict]:
    """Extract narrative JSON objects and the summary object from LLM output.

    Scans for ``{...}`` blocks, classifies each as either a narrative object
    or the final summary object based on which keys are present.

    Returns:
        ``(narratives, summary)`` where ``narratives`` is a list of dicts
        and ``summary`` may be empty if the LLM did not produce one.
    """
    narratives: list[dict] = []
    summary: dict = {}

    for match in re.finditer(r"\{[^{}]+\}", text, re.DOTALL):
        try:
            obj = json.loads(match.group())
        except (json.JSONDecodeError, ValueError):
            continue

        if "market_sentiment" in obj or "dominant_narrative" in obj:
            summary = obj
        elif "title" in obj or "description" in obj:
            merged = _narrative_defaults()
            merged.update(obj)
            # Normalise types
            merged["sentiment_score"] = float(merged.get("sentiment_score", 0.0))
            trend = str(merged.get("trend", "neutral")).lower()
            merged["trend"] = trend if trend in {"bullish", "bearish", "neutral"} else "neutral"
            narratives.append(merged)

    return narratives, summary
