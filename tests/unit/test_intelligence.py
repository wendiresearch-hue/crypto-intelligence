"""Unit tests for the intelligence layer.

All Anthropic API calls are mocked via unittest.mock so these tests run
offline without an API key.  The mock returns a realistic Message object
shape that agents parse.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from anthropic.types import TextBlock

from core.types import AgentOutput, CoinAnalysis

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_coin_analysis(
    symbol: str = "BTC",
    price: float = 40500.0,
    rsi: float = 62.0,
    macd: str = "bullish_cross",
    bb: float = 0.7,
    vol_z: float = 1.5,
    sentiment: float = 0.4,
) -> CoinAnalysis:
    return CoinAnalysis(
        symbol=symbol,
        timestamp=datetime.now(timezone.utc),
        price_usd=price,
        market_cap=800e9,
        rsi_14=rsi,
        macd_signal=macd,
        bb_position=bb,
        volume_zscore=vol_z,
        sentiment_composite=sentiment,
        news_sentiment=0.3,
        github_commits_30d=45,
        dev_activity_score=7.5,
    )


def _mock_llm_response(text: str) -> MagicMock:
    """Build a fake anthropic.types.Message with a single text content block."""
    msg = MagicMock()
    msg.content = [TextBlock(text=text, type="text")]
    return msg


def _patch_acall(agent_instance: Any, response_text: str) -> AsyncMock:
    """Patch _acall_llm on an agent instance and return the mock."""
    mock = AsyncMock(return_value=_mock_llm_response(response_text))
    agent_instance._acall_llm = mock
    return mock


# ---------------------------------------------------------------------------
# BaseAgent
# ---------------------------------------------------------------------------


class TestBaseAgent:
    """Tests for infrastructure methods on BaseAgent."""

    def _make_agent(self):
        from intelligence.agents.research_agent import ResearchAgent

        with patch("anthropic.Anthropic"):
            return ResearchAgent()

    def test_build_output_clamps_confidence_above_1(self):
        agent = self._make_agent()
        out = agent._build_output(content={}, confidence=1.5)
        assert out.confidence == 1.0

    def test_build_output_clamps_confidence_below_0(self):
        agent = self._make_agent()
        out = agent._build_output(content={}, confidence=-0.5)
        assert out.confidence == 0.0

    def test_build_output_sets_agent_name(self):
        agent = self._make_agent()
        out = agent._build_output(content={})
        assert out.agent_name == "ResearchAgent"

    def test_build_output_timestamp_is_utc(self):
        agent = self._make_agent()
        out = agent._build_output(content={})
        assert out.timestamp.tzinfo == timezone.utc

    def test_error_output_has_error_message(self):
        agent = self._make_agent()
        out = agent._error_output(ValueError("test error"))
        assert "test error" in out.errors[0]

    def test_error_output_has_zero_confidence(self):
        agent = self._make_agent()
        out = agent._error_output(RuntimeError("boom"))
        assert out.confidence == 0.0

    def test_error_output_has_no_content(self):
        agent = self._make_agent()
        out = agent._error_output(Exception("x"))
        assert out.content == {}

    def test_error_output_timestamp_is_utc(self):
        agent = self._make_agent()
        out = agent._error_output(Exception("x"))
        assert out.timestamp.tzinfo == timezone.utc


# ---------------------------------------------------------------------------
# ResearchAgent
# ---------------------------------------------------------------------------


class TestResearchAgent:
    def _make(self):
        from intelligence.agents.research_agent import ResearchAgent

        with patch("anthropic.Anthropic"):
            return ResearchAgent()

    @pytest.mark.asyncio
    async def test_run_returns_agent_output(self):
        agent = self._make()
        _patch_acall(agent, "Some research text about Bitcoin developments.")
        result = await agent.run(coin="Bitcoin")
        assert isinstance(result, AgentOutput)

    @pytest.mark.asyncio
    async def test_run_populates_raw_research(self):
        agent = self._make()
        _patch_acall(agent, "Research content here.")
        result = await agent.run(coin="BTC")
        assert result.content["raw_research"] == "Research content here."

    @pytest.mark.asyncio
    async def test_run_coin_echoed_in_content(self):
        agent = self._make()
        _patch_acall(agent, "some text")
        result = await agent.run(coin="Ethereum")
        assert result.content["coin"] == "Ethereum"

    @pytest.mark.asyncio
    async def test_run_returns_error_output_on_exception(self):
        agent = self._make()
        agent._acall_llm = AsyncMock(side_effect=RuntimeError("API down"))
        result = await agent.run(coin="BTC")
        assert result.errors
        assert "API down" in result.errors[0]

    def test_derive_confidence_empty_text(self):
        from intelligence.agents.research_agent import ResearchAgent

        assert ResearchAgent._derive_confidence("") == 0.1

    def test_derive_confidence_short_text(self):
        from intelligence.agents.research_agent import ResearchAgent

        assert ResearchAgent._derive_confidence("short") == 0.1

    def test_derive_confidence_structured_text(self):
        from intelligence.agents.research_agent import ResearchAgent

        # Must be > 100 chars to pass the short-text guard (returns 0.1 if < 100)
        text = (
            '{"source": "CoinDesk", "timestamp": "2024-01-15T10:00:00Z", '
            '"content": "Bitcoin ETF approval expected soon.", '
            '"relevance_score": 0.85, "url": "https://coindesk.com/article"}'
        )
        assert len(text) > 100, "test fixture must be > 100 chars"
        conf = ResearchAgent._derive_confidence(text)
        assert conf > 0.5

    @pytest.mark.asyncio
    async def test_run_calls_acall_llm(self):
        agent = self._make()
        mock = _patch_acall(agent, "research text")
        await agent.run(coin="SOL")
        mock.assert_called_once()


# ---------------------------------------------------------------------------
# AnalysisAgent
# ---------------------------------------------------------------------------


class TestAnalysisAgent:
    def _make(self):
        from intelligence.agents.analysis_agent import AnalysisAgent

        with patch("anthropic.Anthropic"):
            return AnalysisAgent()

    @pytest.mark.asyncio
    async def test_run_none_analysis_returns_degraded(self):
        agent = self._make()
        result = await agent.run(analysis=None)
        assert result.confidence == 0.0
        assert "No CoinAnalysis provided" in result.content["error"]

    @pytest.mark.asyncio
    async def test_run_with_analysis_calls_llm(self):
        agent = self._make()
        mock = _patch_acall(agent, "DIRECTION: bullish\nSTRENGTH: 0.75\n")
        ca = _make_coin_analysis()
        await agent.run(analysis=ca)
        mock.assert_called_once()

    @pytest.mark.asyncio
    async def test_run_parses_direction(self):
        agent = self._make()
        _patch_acall(agent, "DIRECTION: bearish\nSTRENGTH: 0.6\nTIMEFRAME: 1d\n")
        result = await agent.run(analysis=_make_coin_analysis())
        assert result.content["direction"] == "bearish"

    @pytest.mark.asyncio
    async def test_run_parses_strength(self):
        agent = self._make()
        _patch_acall(agent, "DIRECTION: bullish\nSTRENGTH: 0.82\nTIMEFRAME: 1w\n")
        result = await agent.run(analysis=_make_coin_analysis())
        assert result.content["strength"] == pytest.approx(0.82)

    @pytest.mark.asyncio
    async def test_run_echoes_rsi_in_content(self):
        agent = self._make()
        _patch_acall(agent, "DIRECTION: neutral\nSTRENGTH: 0.5\n")
        ca = _make_coin_analysis(rsi=67.5)
        result = await agent.run(analysis=ca)
        assert result.content["rsi"] == pytest.approx(67.5)

    @pytest.mark.asyncio
    async def test_run_returns_error_on_exception(self):
        agent = self._make()
        agent._acall_llm = AsyncMock(side_effect=ConnectionError("timeout"))
        result = await agent.run(analysis=_make_coin_analysis())
        assert result.errors

    def test_derive_confidence_full_data(self):
        from intelligence.agents.analysis_agent import AnalysisAgent

        ca = _make_coin_analysis(
            rsi=62.0, macd="bullish_cross", vol_z=1.5, sentiment=0.4
        )
        conf = AnalysisAgent._derive_confidence("STRENGTH: 0.8\n", ca)
        assert conf > 0.5

    def test_derive_confidence_default_data(self):
        from intelligence.agents.analysis_agent import AnalysisAgent

        ca = CoinAnalysis(
            symbol="BTC",
            timestamp=datetime.now(timezone.utc),
            price_usd=40000.0,
            market_cap=800e9,
        )
        conf = AnalysisAgent._derive_confidence("STRENGTH: 0.5\n", ca)
        # All fields are default → low data completeness → lower confidence
        assert conf < 0.6

    def test_extract_field_found(self):
        from intelligence.agents.analysis_agent import AnalysisAgent

        assert (
            AnalysisAgent._extract_field("DIRECTION: bullish", "DIRECTION", "neutral")
            == "bullish"
        )

    def test_extract_field_missing(self):
        from intelligence.agents.analysis_agent import AnalysisAgent

        assert (
            AnalysisAgent._extract_field("no match here", "DIRECTION", "neutral")
            == "neutral"
        )

    def test_extract_float_clamped(self):
        from intelligence.agents.analysis_agent import AnalysisAgent

        # Value above 1.0 is clamped to 1.0
        assert AnalysisAgent._extract_float("STRENGTH: 1.5", "STRENGTH", 0.5) == 1.0
        # Negative values are not valid strength; the regex does not capture the minus
        # sign, so there is no match and the fallback is returned (correct behaviour —
        # STRENGTH is defined as [0.0-1.0]; negative input is treated as absent).
        assert AnalysisAgent._extract_float("STRENGTH: -0.3", "STRENGTH", 0.5) == 0.5


# ---------------------------------------------------------------------------
# ReasoningAgent
# ---------------------------------------------------------------------------


class TestReasoningAgent:
    def _make(self):
        from intelligence.agents.reasoning_agent import ReasoningAgent

        with patch("anthropic.Anthropic"):
            return ReasoningAgent()

    def _agent_output(self, content: dict, confidence: float = 0.7) -> AgentOutput:
        return AgentOutput(
            agent_name="test",
            timestamp=datetime.now(timezone.utc),
            content=content,
            confidence=confidence,
        )

    @pytest.mark.asyncio
    async def test_run_returns_agent_output(self):
        agent = self._make()
        _patch_acall(agent, "1. HYPOTHESIS: BTC bullish\n10. CONFIDENCE: 0.72\n")
        result = await agent.run(coin="BTC")
        assert isinstance(result, AgentOutput)

    @pytest.mark.asyncio
    async def test_run_extracts_confidence(self):
        agent = self._make()
        _patch_acall(agent, "10. CONFIDENCE: 0.78")
        result = await agent.run(coin="BTC")
        assert result.confidence == pytest.approx(0.78)

    @pytest.mark.asyncio
    async def test_run_extracts_recommendation(self):
        agent = self._make()
        _patch_acall(agent, "9. RECOMMENDATION: buy\n10. CONFIDENCE: 0.65")
        result = await agent.run(coin="ETH")
        assert result.content["recommendation"] == "buy"

    @pytest.mark.asyncio
    async def test_run_falls_back_confidence_when_absent(self):
        agent = self._make()
        _patch_acall(agent, "Some synthesis without a confidence score.")
        result = await agent.run(coin="SOL")
        assert result.confidence == pytest.approx(0.5)

    @pytest.mark.asyncio
    async def test_run_uses_research_text(self):
        agent = self._make()
        mock = _patch_acall(agent, "CONFIDENCE: 0.6")
        research = self._agent_output({"raw_research": "BTC ETF approved"})
        await agent.run(research_output=research, coin="BTC")
        prompt = mock.call_args[0][0][0]["content"]
        assert "BTC ETF approved" in prompt

    @pytest.mark.asyncio
    async def test_run_uses_analysis_text(self):
        agent = self._make()
        mock = _patch_acall(agent, "CONFIDENCE: 0.6")
        analysis = self._agent_output({"signal_text": "DIRECTION: bullish"})
        await agent.run(analysis_output=analysis, coin="BTC")
        prompt = mock.call_args[0][0][0]["content"]
        assert "DIRECTION: bullish" in prompt

    @pytest.mark.asyncio
    async def test_run_incorporates_memory_context(self):
        agent = self._make()
        mock = _patch_acall(agent, "CONFIDENCE: 0.7")
        memory = self._agent_output(
            {"similar_setups": [{"text": "BTC RSI oversold bounce", "distance": 0.1}]}
        )
        await agent.run(memory_output=memory, coin="BTC")
        prompt = mock.call_args[0][0][0]["content"]
        assert "BTC RSI oversold bounce" in prompt

    @pytest.mark.asyncio
    async def test_run_handles_none_inputs_gracefully(self):
        agent = self._make()
        _patch_acall(agent, "CONFIDENCE: 0.5")
        result = await agent.run(
            research_output=None, analysis_output=None, memory_output=None, coin="BTC"
        )
        assert isinstance(result, AgentOutput)
        assert not result.errors

    @pytest.mark.asyncio
    async def test_run_returns_error_on_exception(self):
        agent = self._make()
        agent._acall_llm = AsyncMock(side_effect=RuntimeError("LLM down"))
        result = await agent.run(coin="BTC")
        assert result.errors

    def test_extract_confidence_normal(self):
        from intelligence.agents.reasoning_agent import ReasoningAgent

        assert ReasoningAgent._extract_confidence("CONFIDENCE: 0.75") == pytest.approx(
            0.75
        )

    def test_extract_confidence_clamped_high(self):
        from intelligence.agents.reasoning_agent import ReasoningAgent

        assert ReasoningAgent._extract_confidence("CONFIDENCE: 1.5") == 1.0

    def test_extract_confidence_missing_returns_half(self):
        from intelligence.agents.reasoning_agent import ReasoningAgent

        assert ReasoningAgent._extract_confidence("no confidence here") == 0.5

    def test_extract_memory_text_empty(self):
        from intelligence.agents.reasoning_agent import ReasoningAgent

        out = AgentOutput(
            agent_name="m",
            timestamp=datetime.now(timezone.utc),
            content={"similar_setups": []},
        )
        assert ReasoningAgent._extract_memory_text(out) == ""

    def test_extract_memory_text_with_setups(self):
        from intelligence.agents.reasoning_agent import ReasoningAgent

        out = AgentOutput(
            agent_name="m",
            timestamp=datetime.now(timezone.utc),
            content={
                "similar_setups": [{"text": "BTC breakout pattern", "distance": 0.15}]
            },
        )
        result = ReasoningAgent._extract_memory_text(out)
        assert "BTC breakout pattern" in result
        assert "0.85" in result  # similarity = 1 - 0.15


# ---------------------------------------------------------------------------
# Coordinator
# ---------------------------------------------------------------------------


class TestCoordinator:
    def _make(self):
        from intelligence.coordinator import Coordinator

        with patch("anthropic.Anthropic"):
            return Coordinator()

    @pytest.mark.asyncio
    async def test_analyze_coin_returns_all_keys(self):
        coordinator = self._make()
        _patch_acall(coordinator.research, "research text")
        _patch_acall(coordinator.analysis, "DIRECTION: bullish\nSTRENGTH: 0.7\n")
        coordinator.memory._vector_search = AsyncMock(return_value=[])
        _patch_acall(coordinator.reasoning, "CONFIDENCE: 0.72\nRECOMMENDATION: buy")

        result = await coordinator.analyze_coin(
            "BTC", coin_analysis=_make_coin_analysis()
        )
        assert set(result.keys()) == {"research", "analysis", "memory", "synthesis"}

    @pytest.mark.asyncio
    async def test_analyze_coin_no_analysis_uses_degraded(self):
        coordinator = self._make()
        _patch_acall(coordinator.research, "research text")
        coordinator.memory._vector_search = AsyncMock(return_value=[])
        _patch_acall(coordinator.reasoning, "CONFIDENCE: 0.5")

        result = await coordinator.analyze_coin("ETH", coin_analysis=None)
        analysis_out = result["analysis"]
        assert analysis_out.confidence == 0.0
        assert analysis_out.content.get("degraded") is True

    @pytest.mark.asyncio
    async def test_analyze_coin_passes_memory_to_reasoning(self):
        coordinator = self._make()
        _patch_acall(coordinator.research, "research text")
        _patch_acall(coordinator.analysis, "DIRECTION: neutral")
        coordinator.memory._vector_search = AsyncMock(
            return_value=[{"text": "historical BTC pattern", "distance": 0.2}]
        )
        reasoning_mock = _patch_acall(coordinator.reasoning, "CONFIDENCE: 0.65")

        await coordinator.analyze_coin("BTC", coin_analysis=_make_coin_analysis())

        # Verify memory_output was passed (it's a kwarg in ReasoningAgent.run)
        call_kwargs = reasoning_mock.call_args
        # The mock captures the messages list; the memory context appears in the prompt
        prompt = call_kwargs[0][0][0]["content"]
        assert "historical BTC pattern" in prompt

    @pytest.mark.asyncio
    async def test_agent_exception_wrapped_in_safe_output(self):
        coordinator = self._make()
        coordinator.research._acall_llm = AsyncMock(
            side_effect=RuntimeError("network error")
        )
        coordinator.memory._vector_search = AsyncMock(return_value=[])
        _patch_acall(coordinator.analysis, "DIRECTION: neutral")
        _patch_acall(coordinator.reasoning, "CONFIDENCE: 0.5")

        result = await coordinator.analyze_coin(
            "BTC", coin_analysis=_make_coin_analysis()
        )
        assert result["research"].errors
        assert "network error" in result["research"].errors[0]

    @pytest.mark.asyncio
    async def test_degraded_analysis_static_method(self):
        from intelligence.coordinator import Coordinator

        out = await Coordinator._degraded_analysis("SOL")
        assert isinstance(out, AgentOutput)
        assert out.confidence == 0.0
        assert out.content.get("degraded") is True

    def test_safe_wraps_exception(self):
        from intelligence.coordinator import Coordinator

        out = Coordinator._safe(ValueError("boom"), "TestAgent")
        assert isinstance(out, AgentOutput)
        assert out.errors

    def test_safe_passes_through_agent_output(self):
        from intelligence.coordinator import Coordinator

        orig = AgentOutput(
            agent_name="X", timestamp=datetime.now(timezone.utc), confidence=0.8
        )
        assert Coordinator._safe(orig, "X") is orig


# ---------------------------------------------------------------------------
# DailyBriefReporter
# ---------------------------------------------------------------------------


class TestDailyBriefReporter:
    def _make(self):
        from output.reporters.daily_brief import DailyBriefReporter

        with patch("anthropic.Anthropic"), patch(
            "storage.document_store.DocumentStore"
        ):
            return DailyBriefReporter()

    @pytest.mark.asyncio
    async def test_generate_returns_string(self):
        reporter = self._make()
        _patch_acall(reporter, "## CRYPTO INTELLIGENCE BRIEF\nMarket: neutral")
        result = await reporter.generate(analyses=[_make_coin_analysis()])
        assert isinstance(result, str)
        assert "CRYPTO INTELLIGENCE BRIEF" in result

    @pytest.mark.asyncio
    async def test_generate_empty_analyses(self):
        reporter = self._make()
        _patch_acall(reporter, "Brief content")
        result = await reporter.generate(analyses=[])
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_generate_handles_llm_error_gracefully(self):
        reporter = self._make()
        reporter._acall_llm = AsyncMock(side_effect=RuntimeError("LLM timeout"))
        result = await reporter.generate(analyses=[_make_coin_analysis()])
        assert "Brief generation failed" in result

    @pytest.mark.asyncio
    async def test_run_returns_agent_output(self):
        reporter = self._make()
        _patch_acall(reporter, "Brief text")
        result = await reporter.run(analyses=[_make_coin_analysis()])
        assert isinstance(result, AgentOutput)
        assert "brief" in result.content

    def test_format_market_snapshot_with_analyses(self):
        from output.reporters.daily_brief import DailyBriefReporter

        ca = _make_coin_analysis(price=40500.0)
        result = DailyBriefReporter._format_market_snapshot([ca])
        assert "BTC" in result
        assert "40,500" in result

    def test_format_market_snapshot_empty(self):
        from output.reporters.daily_brief import DailyBriefReporter

        result = DailyBriefReporter._format_market_snapshot([])
        assert "No market data" in result


# ---------------------------------------------------------------------------
# DeepDiveReporter
# ---------------------------------------------------------------------------


class TestDeepDiveReporter:
    def _make(self):
        from output.reporters.deep_dive import DeepDiveReporter

        with patch("anthropic.Anthropic"), patch(
            "storage.document_store.DocumentStore"
        ):
            return DeepDiveReporter()

    @pytest.mark.asyncio
    async def test_analyze_with_provided_coin_analysis(self):
        reporter = self._make()
        ca = _make_coin_analysis()

        _patch_acall(reporter.coordinator.research, "research text")
        _patch_acall(
            reporter.coordinator.analysis, "DIRECTION: bullish\nSTRENGTH: 0.7\n"
        )
        reporter.coordinator.memory._vector_search = AsyncMock(return_value=[])
        _patch_acall(
            reporter.coordinator.reasoning,
            "CONFIDENCE: 0.72\nRECOMMENDATION: buy\nSynthesis here.",
        )

        with patch.object(reporter.store, "save_report"):
            report = await reporter.analyze("BTC", coin_analysis=ca)

        assert "BTC" in report
        assert "DATA SNAPSHOT" in report

    @pytest.mark.asyncio
    async def test_analyze_fetches_pipeline_when_no_analysis(self):
        reporter = self._make()
        ca = _make_coin_analysis()

        _patch_acall(reporter.coordinator.research, "research text")
        _patch_acall(
            reporter.coordinator.analysis, "DIRECTION: neutral\nSTRENGTH: 0.5\n"
        )
        reporter.coordinator.memory._vector_search = AsyncMock(return_value=[])
        _patch_acall(
            reporter.coordinator.reasoning, "CONFIDENCE: 0.60\nRECOMMENDATION: hold"
        )

        with (
            patch(
                "output.reporters.deep_dive.DeepDiveReporter._fetch_coin_analysis",
                new=AsyncMock(return_value=ca),
            ),
            patch.object(reporter.store, "save_report"),
        ):
            report = await reporter.analyze("BTC", coin_analysis=None)

        assert "BTC" in report

    @pytest.mark.asyncio
    async def test_analyze_degrades_gracefully_when_pipeline_fails(self):
        reporter = self._make()

        _patch_acall(reporter.coordinator.research, "research text")
        reporter.coordinator.memory._vector_search = AsyncMock(return_value=[])
        _patch_acall(
            reporter.coordinator.reasoning, "CONFIDENCE: 0.40\nRECOMMENDATION: hold"
        )

        with (
            patch(
                "output.reporters.deep_dive.DeepDiveReporter._fetch_coin_analysis",
                new=AsyncMock(return_value=None),
            ),
            patch.object(reporter.store, "save_report"),
        ):
            report = await reporter.analyze("ETH", coin_analysis=None)

        assert "ETH" in report
        assert "## ANALYSIS" in report

    def test_format_report_with_analysis(self):
        from output.reporters.deep_dive import DeepDiveReporter

        with patch("anthropic.Anthropic"), patch(
            "storage.document_store.DocumentStore"
        ):
            reporter = DeepDiveReporter()
        ca = _make_coin_analysis(price=40500.0)
        report = reporter._format_report("BTC", ca, "Synthesis text here")
        assert "BTC DEEP DIVE" in report
        assert "40,500" in report
        assert "Synthesis text here" in report

    def test_format_report_without_analysis(self):
        from output.reporters.deep_dive import DeepDiveReporter

        with patch("anthropic.Anthropic"), patch(
            "storage.document_store.DocumentStore"
        ):
            reporter = DeepDiveReporter()
        report = reporter._format_report("ETH", None, "Synthesis only")
        assert "ETH DEEP DIVE" in report
        assert "DATA SNAPSHOT" not in report
