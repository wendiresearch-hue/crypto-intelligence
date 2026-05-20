"""Reasoning Agent — chain-of-thought hypothesis testing and synthesis.

CoT structure (from CLAUDE.md):
1. State hypothesis clearly
2. List supporting evidence (weighted)
3. List contradicting evidence (weighted)
4. Identify key uncertainties
5. Assign probability to hypothesis
6. State the most actionable insight
"""

from __future__ import annotations

import re
from typing import Any

from anthropic.types import TextBlock

from core.types import AgentOutput
from intelligence.agents.base_agent import BaseAgent
from intelligence.prompts.system_prompts import REASONING_AGENT_SYSTEM_PROMPT


class ReasoningAgent(BaseAgent):
    """Synthesizes research, analysis, and memory context into actionable insights."""

    @property
    def system_prompt(self) -> str:
        return REASONING_AGENT_SYSTEM_PROMPT

    async def run(
        self,
        research_output: AgentOutput | None = None,
        analysis_output: AgentOutput | None = None,
        memory_output: AgentOutput | None = None,
        coin: str = "unknown",
        **kwargs: Any,
    ) -> AgentOutput:
        """Synthesize research, analysis, and memory into a reasoned conclusion.

        Args:
            research_output: Output from ResearchAgent (recent news/events).
            analysis_output: Output from AnalysisAgent (technical signals).
            memory_output: Output from MemoryAgent (historical pattern matches).
            coin: Coin name for context labelling.

        Returns:
            AgentOutput with structured CoT synthesis, bull/bear theses,
            recommendation, and a parsed confidence score.
        """
        research_text = self._extract_text(
            research_output, "raw_research", "No research available"
        )
        analysis_text = self._extract_text(
            analysis_output, "signal_text", "No analysis available"
        )
        memory_text = self._extract_memory_text(memory_output)

        messages = [
            {
                "role": "user",
                "content": self._build_prompt(
                    coin, research_text, analysis_text, memory_text
                ),
            }
        ]

        try:
            response = await self._acall_llm(messages, max_tokens=3000)
            text = next(
                (b.text for b in response.content if isinstance(b, TextBlock)), ""
            )
            confidence = self._extract_confidence(text)
            self.logger.info(
                "ReasoningAgent completed for %s (confidence=%.2f)", coin, confidence
            )
            return self._build_output(
                content={
                    "coin": coin,
                    "synthesis": text,
                    "recommendation": self._extract_recommendation(text),
                },
                confidence=confidence,
                sources=["research_agent", "analysis_agent", "memory_agent"],
            )
        except Exception as exc:
            return self._error_output(exc)

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        coin: str,
        research_text: str,
        analysis_text: str,
        memory_text: str,
    ) -> str:
        memory_section = (
            f"\n=== HISTORICAL PATTERNS (MemoryAgent) ===\n{memory_text}\n"
            if memory_text
            else ""
        )
        return (
            f"Synthesize the following inputs for {coin} into a structured "
            "investment thesis using the 6-step chain-of-thought framework.\n\n"
            f"=== RESEARCH (ResearchAgent) ===\n{research_text}\n\n"
            f"=== ANALYSIS (AnalysisAgent) ===\n{analysis_text}\n"
            f"{memory_section}\n"
            "Required output (label each section exactly):\n"
            "1. HYPOTHESIS: [clear directional statement]\n"
            "2. SUPPORTING EVIDENCE: [weighted list — H/M/L reliability]\n"
            "3. CONTRADICTING EVIDENCE: [weighted list — be intellectually honest]\n"
            "4. KEY UNCERTAINTIES: [what could make you wrong]\n"
            "5. PROBABILITY: [0-100%]\n"
            "6. ACTIONABLE INSIGHT: [one sentence]\n"
            "7. BULL THESIS: [If X and Y hold, then Z by <timeframe>, "
            "invalidated if <level>]\n"
            "8. BEAR THESIS: [If X and Y hold, then Z by <timeframe>, "
            "invalidated if <level>]\n"
            "9. RECOMMENDATION: [strong_buy|buy|hold|sell|strong_sell]\n"
            "10. CONFIDENCE: [0.0-1.0]"
        )

    # ------------------------------------------------------------------
    # Extraction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_text(output: AgentOutput | None, key: str, fallback: str) -> str:
        if output is None or output.errors:
            return fallback
        return output.content.get(key, fallback)

    @staticmethod
    def _extract_memory_text(memory_output: AgentOutput | None) -> str:
        """Format memory agent results for inclusion in the synthesis prompt."""
        if memory_output is None or memory_output.errors:
            return ""
        setups = memory_output.content.get("similar_setups", [])
        if not setups:
            return ""
        lines = []
        for s in setups[:3]:  # top 3 matches to keep prompt manageable
            text = s.get("text", "")
            dist = s.get("distance", 1.0)
            similarity = round(1.0 - dist, 2)
            lines.append(f"- (similarity={similarity}) {text[:200]}")
        return "\n".join(lines)

    @staticmethod
    def _extract_confidence(text: str) -> float:
        """Parse CONFIDENCE from structured CoT output."""
        # Match "CONFIDENCE: 0.75" or "10. CONFIDENCE: 0.75"
        matches = re.findall(
            r"(?:^|\s)CONFIDENCE[:\s]+([0-9]*\.?[0-9]+)",
            text,
            re.IGNORECASE | re.MULTILINE,
        )
        if matches:
            return float(max(0.0, min(1.0, float(matches[-1]))))
        return 0.5

    @staticmethod
    def _extract_recommendation(text: str) -> str:
        """Parse RECOMMENDATION from structured CoT output."""
        m = re.search(
            r"RECOMMENDATION[:\s]+(strong_buy|buy|hold|sell|strong_sell)",
            text,
            re.IGNORECASE,
        )
        return m.group(1).lower() if m else "hold"
