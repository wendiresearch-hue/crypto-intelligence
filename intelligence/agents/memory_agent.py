"""Memory Agent — pattern library and historical context provider.

Output format: {similar_setup, date, outcome, confidence_similarity}
"""

from __future__ import annotations

from typing import Any

from core.types import AgentOutput
from intelligence.agents.base_agent import BaseAgent
from intelligence.prompts.system_prompts import MEMORY_AGENT_SYSTEM_PROMPT


class MemoryAgent(BaseAgent):
    """Retrieves semantically similar historical setups from the vector store."""

    @property
    def system_prompt(self) -> str:
        return MEMORY_AGENT_SYSTEM_PROMPT

    async def run(
        self,
        query: str = "",
        top_k: int = 5,
        **kwargs: Any,
    ) -> AgentOutput:
        """Retrieve historical setups similar to the current market context.

        Args:
            query: Description of the current setup to match against.
            top_k: Number of similar setups to return.

        Returns:
            AgentOutput with list of similar historical setups.
        """
        if not query:
            return self._build_output(content={"similar_setups": []}, confidence=0.0)

        similar_setups = await self._vector_search(query, top_k)

        return self._build_output(
            content={"query": query, "similar_setups": similar_setups},
            confidence=0.6 if similar_setups else 0.0,
            sources=["vector_store"],
        )

    async def store(self, setup_description: str, outcome: str, metadata: dict) -> None:
        """Store a completed trade setup and its outcome for future recall.

        Args:
            setup_description: Natural language description of the market setup.
            outcome: What happened (e.g. ``"BTC +15% in 7 days"``).
            metadata: Additional structured data (date, coin, indicators, etc.).
        """
        try:
            from storage.vector_store import VectorStore

            store = VectorStore()
            await store.add(
                text=f"{setup_description}\nOutcome: {outcome}",
                metadata={**metadata, "outcome": outcome},
            )
            self.logger.info("Memory stored: %s...", setup_description[:50])
        except Exception as exc:
            self.logger.error("MemoryAgent.store failed: %s", exc)

    async def _vector_search(self, query: str, top_k: int) -> list[dict]:
        """Query the vector store for similar setups."""
        try:
            from storage.vector_store import VectorStore

            store = VectorStore()
            results = await store.search(query=query, top_k=top_k)
            return results
        except Exception as exc:
            self.logger.warning(
                "Vector search failed (store may not be initialized): %s", exc
            )
            return []
