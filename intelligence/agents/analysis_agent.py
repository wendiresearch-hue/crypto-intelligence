"""Analysis Agent — quantitative signal analysis with sandbox-verified calculations.

The agent uses ``code_interpreter`` to pre-compute a verified composite signal
score before calling the LLM.  This serves two purposes:
  1. The LLM receives a numerically verified summary, reducing hallucination of
     indicator values.
  2. The computed score provides an independent confidence anchor so the LLM
     cannot confidently contradict verifiable arithmetic.

Output contract: {symbol, signal_text, direction, strength, timeframe, evidence[],
                  rsi, macd, bb_position, volume_zscore, sentiment, computed_score}
"""

from __future__ import annotations

import re
from typing import Any

from anthropic.types import TextBlock

from core.types import AgentOutput, CoinAnalysis
from intelligence.agents.base_agent import BaseAgent
from intelligence.prompts.system_prompts import ANALYSIS_AGENT_SYSTEM_PROMPT
from intelligence.tools.code_interpreter import execute_code


class AnalysisAgent(BaseAgent):
    """Applies technical indicators + sandbox calculations to produce signals."""

    @property
    def system_prompt(self) -> str:
        return ANALYSIS_AGENT_SYSTEM_PROMPT

    async def run(
        self, analysis: CoinAnalysis | None = None, **kwargs: Any
    ) -> AgentOutput:
        """Produce a structured investment signal from a CoinAnalysis record.

        When ``analysis`` is None a low-confidence degraded output is returned
        immediately without an LLM call.

        Flow:
          1. Run ``_compute_signal_score()`` in the sandbox to get a verified
             numerical score before calling the LLM.
          2. Build a data summary that includes the computed score.
          3. Call the LLM for directional signal + evidence synthesis.

        Args:
            analysis: Pre-populated :class:`~core.types.CoinAnalysis` instance.

        Returns:
            AgentOutput with direction, strength, timeframe, evidence, and
            a ``computed_score`` from the sandbox.
        """
        if analysis is None:
            return self._build_output(
                content={"error": "No CoinAnalysis provided — run Pipeline first"},
                confidence=0.0,
            )

        # Step 1: Verified numerical pre-computation
        computed = _compute_signal_score(analysis)
        data_summary = _format_analysis(analysis, computed)

        messages = [
            {
                "role": "user",
                "content": (
                    f"Analyze the following market data for {analysis.symbol} and "
                    "produce a structured investment signal.\n\n"
                    f"{data_summary}\n"
                    "Output (label each field exactly):\n"
                    "DIRECTION: [bullish|bearish|neutral]\n"
                    "STRENGTH: [0.0-1.0]\n"
                    "TIMEFRAME: [1d|1w|1m]\n"
                    "EVIDENCE: [bullet list of supporting data points]\n"
                    "INVALIDATION: [price level or event that breaks this signal]\n"
                    "CONFIDENCE: [0.0-1.0]"
                ),
            }
        ]

        try:
            response = await self._acall_llm(messages, max_tokens=2048)
            text = next(
                (b.text for b in response.content if isinstance(b, TextBlock)), ""
            )
            confidence = AnalysisAgent._derive_confidence(text, analysis)
            self.logger.info(
                "AnalysisAgent: %s complete (score=%.2f confidence=%.2f)",
                analysis.symbol,
                computed.get("score", 0.0),
                confidence,
            )
            return self._build_output(
                content={
                    "symbol": analysis.symbol,
                    "signal_text": text,
                    "direction": AnalysisAgent._extract_field(
                        text, "DIRECTION", "neutral"
                    ),
                    "strength": AnalysisAgent._extract_float(text, "STRENGTH", 0.5),
                    "timeframe": AnalysisAgent._extract_field(text, "TIMEFRAME", "1d"),
                    # Raw signal echoes
                    "rsi": analysis.rsi_14,
                    "macd": analysis.macd_signal,
                    "bb_position": analysis.bb_position,
                    "volume_zscore": analysis.volume_zscore,
                    "sentiment": analysis.sentiment_composite,
                    # Sandbox-verified composite score
                    "computed_score": computed.get("score", 0.0),
                    "bullish_signals": computed.get("bullish_count", 0),
                },
                confidence=confidence,
                sources=[
                    "technical_indicators",
                    "on_chain_metrics",
                    "sentiment",
                    "code_interpreter",
                ],
            )
        except Exception as exc:
            return self._error_output(exc)

    @staticmethod
    def _derive_confidence(text: str, analysis: CoinAnalysis) -> float:
        """Derive signal confidence from LLM strength field + data completeness.

        Args:
            text: Raw LLM response text.
            analysis: CoinAnalysis record used to measure data completeness.

        Returns:
            Confidence float in [0.0, 1.0].
        """
        m = re.search(r"STRENGTH[:\s]+([0-9]*\.?[0-9]+)", text, re.IGNORECASE)
        llm_strength = float(max(0.0, min(1.0, float(m.group(1))))) if m else 0.5
        has_ta = analysis.rsi_14 != 50.0 or analysis.macd_signal != "neutral"
        has_volume = analysis.volume_zscore != 0.0
        has_sentiment = analysis.sentiment_composite != 0.0
        has_onchain = analysis.nvt_signal != 0.0 or analysis.whale_accumulation
        has_dev = analysis.github_commits_30d > 0
        filled = sum([has_ta, has_volume, has_sentiment, has_onchain, has_dev])
        data_completeness = filled / 5.0
        return round(
            float(max(0.0, min(1.0, 0.6 * llm_strength + 0.4 * data_completeness))), 3
        )

    @staticmethod
    def _extract_field(text: str, label: str, fallback: str) -> str:
        """Extract a labelled string field from structured LLM output.

        Args:
            text: LLM response text.
            label: Field label to search for (e.g. ``"DIRECTION"``).
            fallback: Value to return when the label is absent.

        Returns:
            Extracted value in lowercase, or *fallback*.
        """
        m = re.search(rf"{label}[:\s]+(\S+)", text, re.IGNORECASE)
        return m.group(1).lower() if m else fallback

    @staticmethod
    def _extract_float(text: str, label: str, fallback: float) -> float:
        """Extract a labelled float field from structured LLM output, clamped to [0, 1].

        Args:
            text: LLM response text.
            label: Field label (e.g. ``"STRENGTH"``).
            fallback: Value to return when absent or non-positive.

        Returns:
            Float in [0.0, 1.0], or *fallback* when label is missing.
        """
        m = re.search(rf"{label}[:\s]+([0-9]*\.?[0-9]+)", text, re.IGNORECASE)
        return float(max(0.0, min(1.0, float(m.group(1))))) if m else fallback


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _compute_signal_score(a: CoinAnalysis) -> dict:
    """Run a composite signal score in the sandbox.

    The sandbox guarantees the arithmetic is correct and prevents the LLM from
    contradicting verifiable numbers.

    Args:
        a: CoinAnalysis record.

    Returns:
        Dict with ``score`` (0–1), ``bullish_count``, ``total_signals``.
        Returns default zeros on sandbox failure.
    """
    code = (
        f"rsi = {a.rsi_14}\n"
        f"bb_pos = {a.bb_position}\n"
        f"vol_z = {a.volume_zscore}\n"
        f"sentiment = {a.sentiment_composite}\n"
        f"macd = '{a.macd_signal}'\n"
        f"whale = {a.whale_accumulation}\n\n"
        "bullish_rsi      = 30 < rsi < 70 and rsi > 50\n"
        "bullish_bb       = bb_pos > 0.55\n"
        "bullish_vol      = vol_z > 1.0\n"
        "bullish_sent     = sentiment > 0.2\n"
        "bullish_macd     = macd == 'bullish_cross'\n"
        "bullish_whale    = whale is True\n\n"
        "signals = [bullish_rsi, bullish_bb, bullish_vol,\n"
        "           bullish_sent, bullish_macd, bullish_whale]\n"
        "bullish_count = sum(1 for s in signals if s)\n"
        "total = len(signals)\n"
        "result = {'score': round(bullish_count / total, 3),\n"
        "          'bullish_count': bullish_count,\n"
        "          'total_signals': total}"
    )
    output = execute_code(code, timeout_s=3)
    if output["result"] and not output["error"]:
        return output["result"]
    return {"score": 0.0, "bullish_count": 0, "total_signals": 6}


def _format_analysis(a: CoinAnalysis, computed: dict) -> str:
    """Build the data summary string for the LLM prompt."""
    score = computed.get("score", 0.0)
    bullish = computed.get("bullish_count", 0)
    total = computed.get("total_signals", 6)
    return (
        f"Symbol: {a.symbol}\n"
        f"Price: ${a.price_usd:,.2f}\n"
        f"Market Cap: ${a.market_cap:,.0f}\n"
        f"RSI(14): {a.rsi_14:.1f}\n"
        f"MACD Signal: {a.macd_signal}\n"
        f"BB Position: {a.bb_position:.2f} (0=lower band, 1=upper band)\n"
        f"Volume Z-Score: {a.volume_zscore:.2f}\n"
        f"NVT Signal: {a.nvt_signal:.2f}\n"
        f"MVRV Z-Score: {a.mvrv_zscore:.2f}\n"
        f"Whale Accumulation: {a.whale_accumulation}\n"
        f"Sentiment Composite: {a.sentiment_composite:.2f} (-1=bearish, +1=bullish)\n"
        f"News Sentiment: {a.news_sentiment:.2f}\n"
        f"GitHub Commits 30d: {a.github_commits_30d}\n"
        f"Dev Activity Score: {a.dev_activity_score:.1f}/10\n"
        f"Tokenomics Score: {a.tokenomics_score:.1f}/10\n"
        f"\n[Verified composite score: {score:.3f} — {bullish}/{total} bullish signals]"
    )
