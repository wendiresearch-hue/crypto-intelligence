"""Narratives routes mounted at ``/api/v1``.

Endpoints
---------
GET /api/v1/narratives   Detect trending market narratives.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from core.logger import get_logger
from intelligence.agents.narrative_agent import NarrativeAgent
from output.api.schemas import NarrativeItem, NarrativesResponse

router = APIRouter()
logger = get_logger(__name__)


@router.get("/narratives", response_model=NarrativesResponse)
async def get_narratives(
    timeframe: str = Query(default="24h", pattern="^(1h|24h|7d|30d)$"),
    limit: int = Query(default=10, ge=1, le=20),
) -> NarrativesResponse:
    """Detect trending crypto market narratives and assess overall sentiment.

    Aggregates content from web search (news, social signals) and uses an LLM
    to synthesise coherent narratives.  Each narrative is scored for strength,
    velocity, and confidence before coin-mapping is applied.

    Query params:
        timeframe: Lookback window — ``"1h"``, ``"24h"``, ``"7d"``, ``"30d"``.
        limit: Number of narratives to return (1–20, default 10).

    Returns:
        :class:`~output.api.schemas.NarrativesResponse` with all narrative
        fields populated.

    Raises:
        500: Unexpected narrative detection error.
    """
    try:
        agent = NarrativeAgent()
        result = await agent.detect_trending_narratives(timeframe=timeframe, limit=limit)

        narrative_items = [
            NarrativeItem(
                title=n.get("title", ""),
                description=n.get("description", ""),
                trend=n.get("trend", "neutral"),
                velocity=float(n.get("velocity", 0.0)),
                confidence=float(n.get("confidence", 0.0)),
                strength=float(n.get("strength", 0.0)),
                related_coins=list(n.get("related_coins", [])),
                sources=list(n.get("sources", [])),
                timeline=str(n.get("timeline", "")),
                investment_implication=str(n.get("investment_implication", "")),
                sentiment_score=float(n.get("sentiment_score", 0.0)),
            )
            for n in result.get("narratives", [])
        ]

        return NarrativesResponse(
            narratives=narrative_items,
            market_sentiment=str(result.get("market_sentiment", "neutral")),
            dominant_narrative=str(result.get("dominant_narrative", "")),
            altseason_probability=float(result.get("altseason_probability", 0.3)),
            timestamp=str(result.get("timestamp", "")),
        )

    except Exception as exc:
        logger.error("GET /api/v1/narratives failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
