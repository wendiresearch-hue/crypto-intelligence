"""Multi-agent task router and synthesis coordinator."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

from core.logger import get_logger
from core.types import AgentOutput, CoinAnalysis
from intelligence.agents.analysis_agent import AnalysisAgent
from intelligence.agents.memory_agent import MemoryAgent
from intelligence.agents.reasoning_agent import ReasoningAgent
from intelligence.agents.research_agent import ResearchAgent

logger = get_logger(__name__)


class Coordinator:
    """Orchestrates parallel agent execution and synthesizes results."""

    def __init__(self) -> None:
        self.research = ResearchAgent()
        self.analysis = AnalysisAgent()
        self.reasoning = ReasoningAgent()
        self.memory = MemoryAgent()

    async def analyze_coin(
        self,
        coin: str,
        coin_analysis: CoinAnalysis | None = None,
    ) -> dict[str, Any]:
        """Run the full parallel agent pipeline for a coin and synthesize.

        Research, Analysis, and Memory agents run concurrently via
        ``asyncio.gather()``.  Their outputs feed the ReasoningAgent for
        synthesis.

        Args:
            coin: Full coin name or ticker (e.g. ``"Solana"`` or ``"SOL"``).
            coin_analysis: Pre-computed CoinAnalysis from the processing
                pipeline.  When provided, the AnalysisAgent receives real
                signal data.  When absent, a degraded placeholder is used
                and a warning is logged.

        Returns:
            Dict with ``research``, ``analysis``, ``memory``, ``synthesis``
            keys, each containing the corresponding
            :class:`~core.types.AgentOutput`.
        """
        logger.info("Coordinator: starting parallel analysis for %s", coin)

        if coin_analysis is None:
            logger.warning(
                "Coordinator: no CoinAnalysis provided for %s — "
                "AnalysisAgent will run in degraded mode (no signal data)",
                coin,
            )

        # ------------------------------------------------------------------
        # Parallel phase: Research, Analysis, Memory run concurrently.
        # All three are I/O-bound (LLM + vector DB) so gather gives real
        # concurrency once _acall_llm() offloads to asyncio.to_thread().
        # ------------------------------------------------------------------
        analysis_coro = (
            self.analysis.run(analysis=coin_analysis)
            if coin_analysis is not None
            else self._degraded_analysis(coin)
        )

        research_task = asyncio.create_task(self.research.run(coin=coin))
        analysis_task = asyncio.create_task(analysis_coro)
        memory_task = asyncio.create_task(
            self.memory.run(query=f"{coin} market setup analysis")
        )

        raw_research, raw_analysis, raw_memory = await asyncio.gather(
            research_task,
            analysis_task,
            memory_task,
            return_exceptions=True,
        )

        # Wrap any task-level exceptions into safe AgentOutput objects
        research_out = self._safe(raw_research, "ResearchAgent")
        analysis_out = self._safe(raw_analysis, "AnalysisAgent")
        memory_out = self._safe(raw_memory, "MemoryAgent")

        # ------------------------------------------------------------------
        # Sequential phase: ReasoningAgent synthesizes all three outputs.
        # Memory context is now passed so the agent can weight historical
        # base rates alongside live research and signal data.
        # ------------------------------------------------------------------
        synthesis_out = await self.reasoning.run(
            research_output=research_out,
            analysis_output=analysis_out,
            memory_output=memory_out,
            coin=coin,
        )

        logger.info("Coordinator: synthesis complete for %s", coin)
        return {
            "research": research_out,
            "analysis": analysis_out,
            "memory": memory_out,
            "synthesis": synthesis_out,
        }

    async def get_narratives(
        self,
        timeframe: str = "24h",
        limit: int = 10,
    ) -> AgentOutput:
        """Run narrative detection and return an AgentOutput.

        Delegates to :class:`~intelligence.agents.narrative_agent.NarrativeAgent`.
        This method is a convenience wrapper so callers don't need to import
        the agent directly.

        Args:
            timeframe: Lookback window — ``"1h"``, ``"24h"``, ``"7d"``, ``"30d"``.
            limit: Maximum narratives to return (1–20).

        Returns:
            AgentOutput whose ``content`` contains the narrative analysis dict.
        """
        from intelligence.agents.narrative_agent import NarrativeAgent

        agent = NarrativeAgent()
        return await agent.run(timeframe=timeframe, limit=limit)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    async def _degraded_analysis(coin: str) -> AgentOutput:
        """Return a low-confidence placeholder when no CoinAnalysis is available.

        Uses ``async def`` so it can be passed directly to
        ``asyncio.create_task()`` without the removed ``asyncio.coroutine()``.
        Python 3.10 / 3.11 / 3.12 compatible.

        Args:
            coin: Coin name, used in the logged note.

        Returns:
            AgentOutput with confidence=0.0 signalling degraded mode.
        """
        return AgentOutput(
            agent_name="AnalysisAgent",
            timestamp=datetime.now(timezone.utc),
            content={
                "note": f"No CoinAnalysis provided for {coin} — run Pipeline first",
                "degraded": True,
            },
            confidence=0.0,
        )

    @staticmethod
    def _safe(result: Any, agent_name: str) -> AgentOutput:
        """Wrap a task result, converting exceptions to error AgentOutputs.

        Args:
            result: Return value from ``asyncio.gather(..., return_exceptions=True)``.
            agent_name: Name used in the error envelope.

        Returns:
            The original AgentOutput, or an error AgentOutput if ``result``
            is an exception.
        """
        if isinstance(result, Exception):
            logger.error("%s task raised: %s", agent_name, result)
            return AgentOutput(
                agent_name=agent_name,
                timestamp=datetime.now(timezone.utc),
                errors=[str(result)],
            )
        return result
