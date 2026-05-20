"""Automated daily market brief generator.

DailyBriefReporter is a proper BaseAgent subclass so it:
- Uses the shared _acall_llm() (non-blocking, async-safe)
- Has a declared system prompt
- Returns AgentOutput from run() for pipeline consistency
- Exposes generate() as a convenience method returning the brief text
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from anthropic.types import TextBlock

from core.logger import get_logger
from core.types import AgentOutput, CoinAnalysis
from intelligence.agents.base_agent import BaseAgent
from intelligence.prompts.analysis_templates import daily_brief_prompt
from intelligence.prompts.system_prompts import DAILY_BRIEF_SYSTEM_PROMPT
from storage.document_store import DocumentStore

logger = get_logger(__name__)


class DailyBriefReporter(BaseAgent):
    """Generates and persists the institutional morning market brief.

    Inherits from BaseAgent to use the shared async LLM infrastructure
    rather than instantiating a raw Anthropic client.
    """

    def __init__(self) -> None:
        super().__init__()
        self.store = DocumentStore()

    @property
    def system_prompt(self) -> str:
        return DAILY_BRIEF_SYSTEM_PROMPT

    async def run(self, **kwargs: Any) -> AgentOutput:
        """BaseAgent abstract method compliance.

        Accepts the same keyword arguments as :meth:`generate`.

        Returns:
            AgentOutput wrapping the brief text.
        """
        analyses: list[CoinAnalysis] = kwargs.get("analyses", [])
        key_events: list[str] | None = kwargs.get("key_events")
        narratives: list[dict] | None = kwargs.get("narratives")
        brief_text = await self.generate(analyses, key_events, narratives)
        return self._build_output(
            content={"brief": brief_text},
            confidence=0.8,
            sources=["market_data", "pipeline"],
        )

    async def generate(
        self,
        analyses: list[CoinAnalysis],
        key_events: list[str] | None = None,
        narratives: list[dict] | None = None,
    ) -> str:
        """Generate and persist the morning market brief.

        Args:
            analyses: CoinAnalysis records for all tracked coins.
            key_events: Optional list of notable events from last 24 h.

        Returns:
            Generated brief text.
        """
        market_snapshot = self._format_market_snapshot(analyses)
        top_movers = self._format_top_movers(analyses)
        events_text = "\n".join(
            f"- {e}" for e in (key_events or ["No major events recorded"])
        )
        narratives_text = self._format_narratives(narratives)

        prompt = daily_brief_prompt(market_snapshot, top_movers, events_text)
        if narratives_text:
            prompt = f"{prompt}\n\nTRENDING NARRATIVES:\n{narratives_text}"
        messages = [{"role": "user", "content": prompt}]

        try:
            response = await self._acall_llm(messages, max_tokens=2048)
            brief_text = next(
                (b.text for b in response.content if isinstance(b, TextBlock)), ""
            )
        except Exception as exc:
            logger.error("DailyBriefReporter LLM call failed: %s", exc)
            brief_text = f"Brief generation failed: {exc}"

        report_id = f"daily_brief_{datetime.now(timezone.utc).strftime('%Y%m%d')}"
        self.store.save_report(
            report_id=report_id,
            report_type="daily_brief",
            content=brief_text,
            confidence=0.8,
        )
        logger.info("Daily brief generated and saved: %s", report_id)
        return brief_text

    # ------------------------------------------------------------------
    # Data formatting helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_market_snapshot(analyses: list[CoinAnalysis]) -> str:
        if not analyses:
            return "No market data available"
        lines = [
            f"{a.symbol}: ${a.price_usd:,.2f} | MCap ${a.market_cap/1e9:.1f}B | "
            f"RSI {a.rsi_14:.0f} | Sentiment {a.sentiment_composite:+.2f}"
            for a in analyses
        ]
        return "\n".join(lines)

    @staticmethod
    def _format_narratives(narratives: list[dict] | None) -> str:
        """Format top 3 narratives for inclusion in the brief prompt."""
        if not narratives:
            return ""
        lines: list[str] = []
        for n in narratives[:3]:
            title = n.get("title", "Unknown")
            trend = n.get("trend", "neutral")
            coins = ", ".join(n.get("related_coins", [])[:3])
            lines.append(f"- {title} ({trend}){f' → {coins}' if coins else ''}")
        return "\n".join(lines)

    @staticmethod
    def _format_top_movers(analyses: list[CoinAnalysis]) -> str:
        if not analyses:
            return "No data"
        ranked = sorted(analyses, key=lambda a: a.sentiment_composite, reverse=True)
        gainers = ranked[:3]
        losers = ranked[-3:]
        parts = ["TOP POSITIVE SENTIMENT:"]
        parts += [f"  {a.symbol}: {a.sentiment_composite:+.2f}" for a in gainers]
        parts += ["TOP NEGATIVE SENTIMENT:"]
        parts += [f"  {a.symbol}: {a.sentiment_composite:+.2f}" for a in losers]
        return "\n".join(parts)
