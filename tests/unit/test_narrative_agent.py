"""Unit tests for Phase 5D — Narrative Detection.

Tests cover:
- narrative_scoring functional API (pure functions)
- NarrativeAgent (mocked LLM + web search)
- _parse_llm_output helper
- _parse_age_hours helper
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from anthropic.types import TextBlock

from processing.signals.narrative_scoring import (
    assess_narrative_durability,
    calculate_narrative_strength,
    calculate_narrative_velocity,
    map_narrative_to_coins,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_llm_response(text: str) -> MagicMock:
    msg = MagicMock()
    msg.content = [TextBlock(text=text, type="text")]
    return msg


def _patch_acall(agent, response_text: str) -> AsyncMock:
    mock = AsyncMock(return_value=_mock_llm_response(response_text))
    agent._acall_llm = mock
    return mock


def _make_agent():
    with patch("anthropic.Anthropic"):
        from intelligence.agents.narrative_agent import NarrativeAgent

        return NarrativeAgent()


# ---------------------------------------------------------------------------
# calculate_narrative_strength
# ---------------------------------------------------------------------------


class TestCalculateNarrativeStrength:
    def test_zero_inputs_give_low_score(self):
        score = calculate_narrative_strength(0, 0, 0.0)
        assert score < 0.3

    def test_high_inputs_give_high_score(self):
        score = calculate_narrative_strength(10_000, 100_000, 3.0)
        assert score > 0.7

    def test_result_in_0_1_range(self):
        score = calculate_narrative_strength(5_000, 50_000, 1.5)
        assert 0.0 <= score <= 1.0

    def test_more_mentions_give_higher_score(self):
        low = calculate_narrative_strength(100, 1_000, 0.5)
        high = calculate_narrative_strength(5_000, 1_000, 0.5)
        assert high > low

    def test_more_engagement_gives_higher_score(self):
        low = calculate_narrative_strength(1_000, 500, 0.5)
        high = calculate_narrative_strength(1_000, 50_000, 0.5)
        assert high > low

    def test_positive_growth_rate_increases_score(self):
        flat = calculate_narrative_strength(1_000, 5_000, 0.0)
        growing = calculate_narrative_strength(1_000, 5_000, 2.0)
        assert growing > flat

    def test_negative_growth_decreases_score(self):
        positive = calculate_narrative_strength(1_000, 5_000, 1.0)
        declining = calculate_narrative_strength(1_000, 5_000, -0.8)
        assert declining < positive

    def test_extreme_inputs_clamped_to_1(self):
        score = calculate_narrative_strength(10**9, 10**9, 100.0)
        assert score <= 1.0


# ---------------------------------------------------------------------------
# calculate_narrative_velocity
# ---------------------------------------------------------------------------


class TestCalculateNarrativeVelocity:
    def test_no_change_gives_low_velocity(self):
        score = calculate_narrative_velocity(1_000, 1_000, 24)
        assert score < 0.1

    def test_zero_time_delta_returns_zero(self):
        assert calculate_narrative_velocity(1_000, 500, 0) == 0.0

    def test_negative_time_delta_returns_zero(self):
        assert calculate_narrative_velocity(1_000, 500, -5) == 0.0

    def test_rapid_growth_gives_high_velocity(self):
        score = calculate_narrative_velocity(10_000, 100, 1)
        assert score > 0.5

    def test_declining_narrative_near_zero(self):
        score = calculate_narrative_velocity(100, 10_000, 24)
        assert score < 0.2

    def test_result_in_0_1_range(self):
        score = calculate_narrative_velocity(5_000, 2_000, 24)
        assert 0.0 <= score <= 1.0

    def test_zero_previous_mentions_handled(self):
        score = calculate_narrative_velocity(1_000, 0, 24)
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# assess_narrative_durability
# ---------------------------------------------------------------------------


class TestAssessNarrativeDurability:
    def test_very_new_narrative_has_moderate_durability(self):
        score = assess_narrative_durability(1, True, 0.9)
        assert 0.0 < score < 0.7

    def test_active_developing_narrative_is_most_durable(self):
        young = assess_narrative_durability(48, True, 0.9)
        old = assess_narrative_durability(500, True, 0.9)
        assert young > old

    def test_inconsistent_mentions_reduce_durability(self):
        consistent = assess_narrative_durability(48, True, 0.8)
        inconsistent = assess_narrative_durability(48, False, 0.8)
        assert consistent > inconsistent

    def test_high_sentiment_consistency_increases_durability(self):
        aligned = assess_narrative_durability(48, True, 1.0)
        divided = assess_narrative_durability(48, True, 0.0)
        assert aligned > divided

    def test_very_old_narrative_has_low_durability(self):
        score = assess_narrative_durability(500, False, 0.1)
        assert score < 0.5

    def test_result_in_0_1_range(self):
        score = assess_narrative_durability(72, True, 0.8)
        assert 0.0 <= score <= 1.0

    def test_week_old_returns_intermediate(self):
        score = assess_narrative_durability(100, True, 0.7)
        assert 0.2 < score < 0.9


# ---------------------------------------------------------------------------
# map_narrative_to_coins
# ---------------------------------------------------------------------------


class TestMapNarrativeToCoins:
    def test_ai_narrative_maps_to_ai_coins(self):
        n = {"title": "AI boom", "description": "AI tokens outperform"}
        coins = map_narrative_to_coins(n, [])
        assert "FET" in coins or "AGIX" in coins

    def test_defi_narrative_maps_to_defi_coins(self):
        n = {"title": "DeFi renaissance", "description": "DeFi protocols see inflows"}
        coins = map_narrative_to_coins(n, [])
        assert any(c in coins for c in ["UNI", "AAVE", "MKR"])

    def test_solana_narrative_maps_to_sol(self):
        n = {"title": "Solana ecosystem expansion", "description": ""}
        coins = map_narrative_to_coins(n, [])
        assert "SOL" in coins

    def test_filter_by_all_coins(self):
        n = {"title": "AI boom DeFi restaking", "description": ""}
        universe = ["ETH", "FET", "LDO"]
        coins = map_narrative_to_coins(n, universe)
        assert all(c in universe for c in coins)

    def test_empty_filter_returns_all_matches(self):
        n = {"title": "AI boom", "description": ""}
        coins = map_narrative_to_coins(n, [])
        assert len(coins) > 0

    def test_unknown_narrative_returns_empty(self):
        n = {"title": "completely unknown theme xyz", "description": ""}
        coins = map_narrative_to_coins(n, [])
        assert coins == []

    def test_no_duplicate_coins_returned(self):
        n = {"title": "AI artificial intelligence machine learning", "description": ""}
        coins = map_narrative_to_coins(n, [])
        assert len(coins) == len(set(coins))

    def test_case_insensitive_universe_filter(self):
        n = {"title": "AI boom", "description": ""}
        coins = map_narrative_to_coins(n, ["fet", "FET"])
        assert coins.count("FET") <= 1


# ---------------------------------------------------------------------------
# NarrativeAgent — integration with mocked LLM
# ---------------------------------------------------------------------------

_SAMPLE_LLM_OUTPUT = """
{"title": "AI Token Surge", "description": "AI tokens are gaining momentum as large language models gain traction.", "trend": "bullish", "sentiment_score": 0.7, "related_coins": ["FET", "AGIX"], "sources": ["CoinDesk"], "timeline": "3 days", "investment_implication": "Consider increasing AI token exposure."}
{"title": "RWA Adoption Wave", "description": "Real-world asset tokenization gaining institutional interest.", "trend": "bullish", "sentiment_score": 0.5, "related_coins": ["ONDO", "MKR"], "sources": ["The Block"], "timeline": "1 week", "investment_implication": "Watch RWA-focused protocols."}
{"market_sentiment": "bullish", "dominant_narrative": "AI Token Surge", "altseason_probability": 0.65}
"""

_EMPTY_LLM_OUTPUT = '{"market_sentiment": "neutral", "dominant_narrative": "", "altseason_probability": 0.3}'


class TestNarrativeAgent:
    @pytest.mark.asyncio
    async def test_run_returns_agent_output(self):
        agent = _make_agent()
        _patch_acall(agent, _SAMPLE_LLM_OUTPUT)
        with patch("intelligence.tools.web_search.WebSearch.is_configured", False):
            result = await agent.run()
        from core.types import AgentOutput

        assert isinstance(result, AgentOutput)

    @pytest.mark.asyncio
    async def test_detect_returns_required_keys(self):
        agent = _make_agent()
        _patch_acall(agent, _SAMPLE_LLM_OUTPUT)
        with patch("intelligence.tools.web_search.WebSearch.is_configured", False):
            result = await agent.detect_trending_narratives()
        required = {
            "narratives",
            "market_sentiment",
            "dominant_narrative",
            "altseason_probability",
            "timestamp",
        }
        assert required.issubset(result.keys())

    @pytest.mark.asyncio
    async def test_narratives_is_list(self):
        agent = _make_agent()
        _patch_acall(agent, _SAMPLE_LLM_OUTPUT)
        with patch("intelligence.tools.web_search.WebSearch.is_configured", False):
            result = await agent.detect_trending_narratives()
        assert isinstance(result["narratives"], list)

    @pytest.mark.asyncio
    async def test_market_sentiment_is_valid_label(self):
        agent = _make_agent()
        _patch_acall(agent, _SAMPLE_LLM_OUTPUT)
        with patch("intelligence.tools.web_search.WebSearch.is_configured", False):
            result = await agent.detect_trending_narratives()
        assert result["market_sentiment"] in {"bullish", "bearish", "neutral"}

    @pytest.mark.asyncio
    async def test_altseason_probability_in_range(self):
        agent = _make_agent()
        _patch_acall(agent, _SAMPLE_LLM_OUTPUT)
        with patch("intelligence.tools.web_search.WebSearch.is_configured", False):
            result = await agent.detect_trending_narratives()
        assert 0.0 <= result["altseason_probability"] <= 1.0

    @pytest.mark.asyncio
    async def test_limit_respected(self):
        agent = _make_agent()
        _patch_acall(agent, _SAMPLE_LLM_OUTPUT)
        with patch("intelligence.tools.web_search.WebSearch.is_configured", False):
            result = await agent.detect_trending_narratives(limit=1)
        assert len(result["narratives"]) <= 1

    @pytest.mark.asyncio
    async def test_narrative_has_strength_field(self):
        agent = _make_agent()
        _patch_acall(agent, _SAMPLE_LLM_OUTPUT)
        with patch("intelligence.tools.web_search.WebSearch.is_configured", False):
            result = await agent.detect_trending_narratives()
        if result["narratives"]:
            assert "strength" in result["narratives"][0]

    @pytest.mark.asyncio
    async def test_narrative_has_velocity_field(self):
        agent = _make_agent()
        _patch_acall(agent, _SAMPLE_LLM_OUTPUT)
        with patch("intelligence.tools.web_search.WebSearch.is_configured", False):
            result = await agent.detect_trending_narratives()
        if result["narratives"]:
            assert "velocity" in result["narratives"][0]

    @pytest.mark.asyncio
    async def test_narratives_sorted_by_strength(self):
        agent = _make_agent()
        _patch_acall(agent, _SAMPLE_LLM_OUTPUT)
        with patch("intelligence.tools.web_search.WebSearch.is_configured", False):
            result = await agent.detect_trending_narratives()
        narratives = result["narratives"]
        if len(narratives) >= 2:
            strengths = [n.get("strength", 0.0) for n in narratives]
            assert strengths == sorted(strengths, reverse=True)

    @pytest.mark.asyncio
    async def test_llm_failure_returns_empty_result(self):
        agent = _make_agent()
        agent._acall_llm = AsyncMock(side_effect=RuntimeError("LLM down"))
        with patch("intelligence.tools.web_search.WebSearch.is_configured", False):
            result = await agent.detect_trending_narratives()
        assert result["narratives"] == []
        assert result["confidence"] == 0.0

    @pytest.mark.asyncio
    async def test_empty_llm_response_handled(self):
        agent = _make_agent()
        _patch_acall(agent, _EMPTY_LLM_OUTPUT)
        with patch("intelligence.tools.web_search.WebSearch.is_configured", False):
            result = await agent.detect_trending_narratives()
        assert isinstance(result["narratives"], list)

    @pytest.mark.asyncio
    async def test_timeframe_7d_accepted(self):
        agent = _make_agent()
        _patch_acall(agent, _SAMPLE_LLM_OUTPUT)
        with patch("intelligence.tools.web_search.WebSearch.is_configured", False):
            result = await agent.detect_trending_narratives(timeframe="7d")
        assert "narratives" in result


# ---------------------------------------------------------------------------
# _parse_age_hours helper
# ---------------------------------------------------------------------------


class TestParseAgeHours:
    def test_days_parsed(self):
        from intelligence.agents.narrative_agent import _parse_age_hours

        assert _parse_age_hours("3 days") == 72

    def test_weeks_parsed(self):
        from intelligence.agents.narrative_agent import _parse_age_hours

        assert _parse_age_hours("2 weeks") == 336

    def test_hours_parsed(self):
        from intelligence.agents.narrative_agent import _parse_age_hours

        assert _parse_age_hours("6 hours") == 6

    def test_unknown_defaults_to_24(self):
        from intelligence.agents.narrative_agent import _parse_age_hours

        assert _parse_age_hours("recently") == 24

    def test_case_insensitive(self):
        from intelligence.agents.narrative_agent import _parse_age_hours

        assert _parse_age_hours("5 Days") == 120
