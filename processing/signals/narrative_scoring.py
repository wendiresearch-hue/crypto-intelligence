"""Narrative strength, velocity, durability, and coin-mapping metrics.

Pure stateless functions — accept plain scalars and strings, return floats or
lists.  All scores are normalised to ``[0, 1]`` so they can be composed or
compared without rescaling.

Typical usage::

    from processing.signals.narrative_scoring import (
        calculate_narrative_strength,
        calculate_narrative_velocity,
        assess_narrative_durability,
        map_narrative_to_coins,
    )

    strength = calculate_narrative_strength(5_000, 40_000, 1.5)
    velocity = calculate_narrative_velocity(5_000, 2_000, 24)
    durability = assess_narrative_durability(48, True, 0.8)
    coins = map_narrative_to_coins({"title": "AI boom", "description": ""}, [])
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def calculate_narrative_strength(
    mention_count: int,
    engagement: int,
    growth_rate: float,
) -> float:
    """Calculate overall narrative strength on a 0–1 scale.

    Combines raw volume (mentions), audience interaction (engagement), and
    momentum (growth_rate) into a single strength indicator.

    Args:
        mention_count: Total mentions/posts about this narrative.
        engagement: Aggregate engagement signal (likes + shares + comments).
        growth_rate: Recent growth relative to baseline — e.g. ``2.0`` means
            the narrative doubled.  Negative values indicate decline.

    Returns:
        Strength score in ``[0, 1]``.
    """
    # Volume component: log scale, 10 000 mentions ≈ 1.0
    vol_component = _clamp(math.log1p(max(0, mention_count)) / math.log1p(10_000))

    # Engagement component: log scale, 100 000 engagement ≈ 1.0
    eng_component = _clamp(math.log1p(max(0, engagement)) / math.log1p(100_000))

    # Growth component: map growth_rate → [0, 1]
    # -1.0 (shrinking) → 0.0 | 0.0 (flat) → 0.25 | 1.0 (2×) → 0.5 | 3.0 (4×) → 1.0
    growth_component = _clamp((growth_rate + 1.0) / 4.0)

    score = vol_component * 0.40 + eng_component * 0.35 + growth_component * 0.25
    return round(_clamp(score), 4)


def calculate_narrative_velocity(
    current_mentions: int,
    previous_mentions: int,
    time_delta: int,
) -> float:
    """Measure how fast a narrative is spreading on a 0–1 scale.

    A high velocity indicates rapid mention growth relative to the prior period.
    Zero velocity means no change; values near 1.0 indicate viral spread.

    Args:
        current_mentions: Mention count in the current measurement period.
        previous_mentions: Mention count in the previous period of equal length.
        time_delta: Duration of each period in hours.  Must be > 0; returns
            ``0.0`` when zero or negative.

    Returns:
        Velocity score in ``[0, 1]``.
    """
    if time_delta <= 0:
        return 0.0

    # Absolute rate of change per hour (normalised against 1 000 mentions/h)
    delta = current_mentions - previous_mentions
    rate = delta / max(1, time_delta)
    rate_component = _clamp(rate / 1_000.0)

    # Proportional growth component (guards against small-count noise)
    if previous_mentions > 0:
        proportional = _clamp((current_mentions / previous_mentions - 1.0) / 5.0)
        velocity = rate_component * 0.60 + proportional * 0.40
    else:
        velocity = rate_component

    return round(_clamp(velocity), 4)


def assess_narrative_durability(
    age_hours: int,
    consistent_mentions: bool,
    sentiment_consistency: float,
) -> float:
    """Estimate whether a narrative will persist or fade on a 0–1 scale.

    Young, consistently growing narratives with aligned sentiment tend to be
    more durable than old or erratic ones.

    Args:
        age_hours: How long the narrative has been active in hours.
        consistent_mentions: ``True`` if mention volume has been steady or
            growing, ``False`` if erratic or declining.
        sentiment_consistency: Fraction of sources that agree on the sentiment
            direction (0 = completely divided, 1 = unanimous).

    Returns:
        Durability score in ``[0, 1]``.
    """
    # Age component: 0–2 h is fragile; 12–72 h is the active sweet spot;
    # > 168 h without new catalysts implies fading
    if age_hours < 2:
        age_component = 0.30
    elif age_hours <= 72:
        age_component = 0.80
    elif age_hours <= 168:
        age_component = 0.50
    else:
        age_component = 0.20

    consistency_component = 0.80 if consistent_mentions else 0.30
    sent_component = _clamp(float(sentiment_consistency))

    score = age_component * 0.40 + consistency_component * 0.35 + sent_component * 0.25
    return round(_clamp(score), 4)


# ---------------------------------------------------------------------------
# Keyword → coin mapping
# ---------------------------------------------------------------------------

_NARRATIVE_KEYWORD_MAP: dict[str, list[str]] = {
    "ai": ["FET", "RENDER", "AGIX", "GRT", "OCEAN", "TAO"],
    "artificial intelligence": ["FET", "RENDER", "AGIX", "GRT", "OCEAN", "TAO"],
    "machine learning": ["FET", "AGIX", "GRT"],
    "rwa": ["ONDO", "MKR", "CENTRIFUGE", "MAPLE", "TRU"],
    "real world asset": ["ONDO", "MKR", "CENTRIFUGE", "MAPLE", "TRU"],
    "defi": ["UNI", "AAVE", "MKR", "COMP", "SNX", "CRV"],
    "solana": ["SOL", "JUP", "BONK", "JTO", "PYTH", "MAGIC"],
    "ethereum": ["ETH", "STETH", "LDO", "ENS", "RPL"],
    "layer 2": ["ARB", "OP", "MATIC", "IMX", "ZKS"],
    "l2": ["ARB", "OP", "MATIC", "IMX", "ZKS"],
    "bitcoin": ["BTC", "WBTC", "RBTC"],
    "btc": ["BTC", "WBTC"],
    "gaming": ["AXS", "GALA", "IMX", "MAGIC", "SUPER", "RON"],
    "nft": ["BLUR", "LOOKS", "IMX", "FLOW", "APE"],
    "staking": ["LDO", "RPL", "EIGEN", "ETHFI", "SWISE"],
    "restaking": ["EIGEN", "ETHFI", "SWISE"],
    "governance": ["MKR", "COMP", "UNI", "AAVE", "SNX"],
    "privacy": ["XMR", "ZEC", "SCRT", "ROSE"],
    "cross-chain": ["DOT", "ATOM", "RUNE", "AXL"],
    "interoperability": ["DOT", "ATOM", "RUNE", "AXL", "NEAR"],
    "dao": ["MKR", "COMP", "UNI", "ENS"],
    "meme": ["DOGE", "SHIB", "PEPE", "WIF", "BONK"],
    "whale": ["BTC", "ETH", "SOL"],
    "institutional": ["BTC", "ETH"],
    "etf": ["BTC", "ETH"],
    "regulation": ["XRP", "BNB", "SOL"],
}


def map_narrative_to_coins(
    narrative: dict,
    all_coins: list[str],
) -> list[str]:
    """Identify coins likely to be impacted by a narrative.

    Matches keywords from the narrative's title and description against a
    curated keyword → coin mapping.  Returns only coins present in
    ``all_coins`` when that list is non-empty, otherwise returns all matched
    coins without filtering.

    Args:
        narrative: Narrative dict with at least a ``"title"`` and optional
            ``"description"`` key.
        all_coins: List of coin symbols to restrict the result to.  Pass an
            empty list to return all matches without filtering.

    Returns:
        Deduplicated, uppercase list of matched coin symbols in match order.
    """
    title = str(narrative.get("title", "")).lower()
    desc = str(narrative.get("description", "")).lower()
    combined = f"{title} {desc}"

    matched: list[str] = []
    for keyword, coins in _NARRATIVE_KEYWORD_MAP.items():
        if keyword in combined:
            matched.extend(coins)

    # Deduplicate while preserving insertion order
    seen: set[str] = set()
    unique: list[str] = []
    for coin in matched:
        if coin not in seen:
            seen.add(coin)
            unique.append(coin)

    if all_coins:
        coin_universe = {c.upper() for c in all_coins}
        unique = [c for c in unique if c.upper() in coin_universe]

    return unique


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _clamp(value: float) -> float:
    """Clamp value to [0, 1]."""
    return min(1.0, max(0.0, value))
