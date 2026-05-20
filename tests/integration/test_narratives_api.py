"""Integration tests for the narratives API endpoint.

GET /api/v1/narratives

NarrativeAgent (and its LLM + web-search dependencies) are mocked so tests
run without API keys or network access.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Shared narrative payload used by most happy-path tests
# ---------------------------------------------------------------------------

_NARRATIVE_RESULT = {
    "narratives": [
        {
            "title": "AI Token Surge",
            "description": "AI tokens outperform on model-release hype.",
            "trend": "bullish",
            "velocity": 0.72,
            "confidence": 0.68,
            "strength": 0.75,
            "related_coins": ["FET", "AGIX", "RENDER"],
            "sources": ["CoinDesk"],
            "timeline": "3 days",
            "investment_implication": "Consider rotating into AI tokens.",
            "sentiment_score": 0.65,
        },
        {
            "title": "RWA Adoption Wave",
            "description": "Real-world assets gain institutional traction.",
            "trend": "bullish",
            "velocity": 0.55,
            "confidence": 0.60,
            "strength": 0.62,
            "related_coins": ["ONDO", "MKR"],
            "sources": ["The Block"],
            "timeline": "1 week",
            "investment_implication": "Watch RWA-focused protocols.",
            "sentiment_score": 0.45,
        },
    ],
    "market_sentiment": "bullish",
    "dominant_narrative": "AI Token Surge",
    "altseason_probability": 0.65,
    "timestamp": "2026-05-20T00:00:00+00:00",
    "confidence": 0.64,
    "sources_used": ["https://coindesk.com/article1"],
}

_EMPTY_RESULT = {
    "narratives": [],
    "market_sentiment": "neutral",
    "dominant_narrative": "",
    "altseason_probability": 0.3,
    "timestamp": "2026-05-20T00:00:00+00:00",
    "confidence": 0.0,
    "sources_used": [],
}


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client():
    from output.api.app import create_app

    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _mock_agent(return_value: dict):
    """Patch NarrativeAgent.detect_trending_narratives inside the route."""
    return patch(
        "output.api.routes.narratives.NarrativeAgent",
        autospec=True,
        return_value=_AgentStub(return_value),
    )


class _AgentStub:
    """Minimal stub that satisfies the route's usage of NarrativeAgent."""

    def __init__(self, result: dict) -> None:
        self._result = result

    async def detect_trending_narratives(self, **_kw) -> dict:
        return self._result


# ---------------------------------------------------------------------------
# Happy-path tests
# ---------------------------------------------------------------------------


class TestNarrativesEndpointSuccess:
    def test_returns_200(self, client):
        with _mock_agent(_NARRATIVE_RESULT):
            resp = client.get("/api/v1/narratives")
        assert resp.status_code == 200

    def test_narratives_is_list(self, client):
        with _mock_agent(_NARRATIVE_RESULT):
            resp = client.get("/api/v1/narratives")
        assert isinstance(resp.json()["narratives"], list)

    def test_market_sentiment_is_valid_label(self, client):
        with _mock_agent(_NARRATIVE_RESULT):
            resp = client.get("/api/v1/narratives")
        assert resp.json()["market_sentiment"] in {"bullish", "bearish", "neutral"}

    def test_dominant_narrative_is_string(self, client):
        with _mock_agent(_NARRATIVE_RESULT):
            resp = client.get("/api/v1/narratives")
        assert isinstance(resp.json()["dominant_narrative"], str)

    def test_altseason_probability_in_range(self, client):
        with _mock_agent(_NARRATIVE_RESULT):
            resp = client.get("/api/v1/narratives")
        val = resp.json()["altseason_probability"]
        assert 0.0 <= val <= 1.0

    def test_timestamp_present(self, client):
        with _mock_agent(_NARRATIVE_RESULT):
            resp = client.get("/api/v1/narratives")
        assert "timestamp" in resp.json()

    def test_narrative_item_has_title(self, client):
        with _mock_agent(_NARRATIVE_RESULT):
            resp = client.get("/api/v1/narratives")
        first = resp.json()["narratives"][0]
        assert "title" in first and first["title"]

    def test_narrative_item_trend_is_valid(self, client):
        with _mock_agent(_NARRATIVE_RESULT):
            resp = client.get("/api/v1/narratives")
        for n in resp.json()["narratives"]:
            assert n["trend"] in {"bullish", "bearish", "neutral"}

    def test_narrative_item_strength_in_range(self, client):
        with _mock_agent(_NARRATIVE_RESULT):
            resp = client.get("/api/v1/narratives")
        for n in resp.json()["narratives"]:
            assert 0.0 <= n["strength"] <= 1.0

    def test_narrative_item_velocity_in_range(self, client):
        with _mock_agent(_NARRATIVE_RESULT):
            resp = client.get("/api/v1/narratives")
        for n in resp.json()["narratives"]:
            assert 0.0 <= n["velocity"] <= 1.0

    def test_narrative_item_related_coins_is_list(self, client):
        with _mock_agent(_NARRATIVE_RESULT):
            resp = client.get("/api/v1/narratives")
        for n in resp.json()["narratives"]:
            assert isinstance(n["related_coins"], list)

    def test_timeframe_query_param_accepted(self, client):
        with _mock_agent(_NARRATIVE_RESULT):
            resp = client.get("/api/v1/narratives?timeframe=7d")
        assert resp.status_code == 200

    def test_limit_query_param_accepted(self, client):
        with _mock_agent(_NARRATIVE_RESULT):
            resp = client.get("/api/v1/narratives?limit=5")
        assert resp.status_code == 200

    def test_empty_narratives_returns_200(self, client):
        with _mock_agent(_EMPTY_RESULT):
            resp = client.get("/api/v1/narratives")
        assert resp.status_code == 200
        assert resp.json()["narratives"] == []

    def test_narrative_sentiment_score_in_range(self, client):
        with _mock_agent(_NARRATIVE_RESULT):
            resp = client.get("/api/v1/narratives")
        for n in resp.json()["narratives"]:
            assert -1.0 <= n["sentiment_score"] <= 1.0


# ---------------------------------------------------------------------------
# Error-handling tests
# ---------------------------------------------------------------------------


class TestNarrativesEndpointErrors:
    def test_invalid_timeframe_returns_422(self, client):
        resp = client.get("/api/v1/narratives?timeframe=invalid")
        assert resp.status_code == 422

    def test_limit_too_large_returns_422(self, client):
        resp = client.get("/api/v1/narratives?limit=99")
        assert resp.status_code == 422

    def test_limit_zero_returns_422(self, client):
        resp = client.get("/api/v1/narratives?limit=0")
        assert resp.status_code == 422

    def test_agent_exception_returns_500(self, client):
        with patch(
            "output.api.routes.narratives.NarrativeAgent",
            side_effect=RuntimeError("agent exploded"),
        ):
            resp = client.get("/api/v1/narratives")
        assert resp.status_code == 500

    def test_500_body_has_detail(self, client):
        with patch(
            "output.api.routes.narratives.NarrativeAgent",
            side_effect=RuntimeError("agent exploded"),
        ):
            resp = client.get("/api/v1/narratives")
        assert "detail" in resp.json()
