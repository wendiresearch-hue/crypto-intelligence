"""Composite sentiment scoring — combines Twitter, Reddit, and news signals."""

from __future__ import annotations

from typing import Sequence

# Weights for each sentiment source
_WEIGHTS = {
    "twitter": 0.35,
    "reddit": 0.30,
    "news": 0.35,
}


def composite_sentiment(
    twitter_score: float | None,
    reddit_score: float | None,
    news_score: float | None,
) -> float:
    """Compute a weighted composite sentiment score in [-1, +1].

    Missing sources (None) are excluded and the remaining weights are
    renormalized so the output always stays in [-1, +1].

    Args:
        twitter_score: Sentiment in [-1, +1] from Twitter analysis.
        reddit_score: Sentiment in [-1, +1] from Reddit analysis.
        news_score: Sentiment in [-1, +1] from news headlines.

    Returns:
        Weighted composite score in [-1, +1], or 0.0 if all inputs are None.
    """
    sources = {
        "twitter": twitter_score,
        "reddit": reddit_score,
        "news": news_score,
    }
    available = {k: v for k, v in sources.items() if v is not None}
    if not available:
        return 0.0

    total_weight = sum(_WEIGHTS[k] for k in available)
    weighted_sum = sum(_WEIGHTS[k] * v for k, v in available.items())
    return round(weighted_sum / total_weight, 4)


def score_text_batch(texts: Sequence[str]) -> float:
    """Score a list of text snippets using a simple lexicon approach.

    Falls back to VADER if ``vaderSentiment`` is installed, otherwise uses
    a minimal keyword counter.

    Args:
        texts: List of raw text strings to score.

    Returns:
        Mean sentiment score in [-1, +1].
    """
    if not texts:
        return 0.0

    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        analyzer = SentimentIntensityAnalyzer()
        scores = [analyzer.polarity_scores(t)["compound"] for t in texts]
        return round(sum(scores) / len(scores), 4)
    except ImportError:
        return _keyword_score(texts)


def _keyword_score(texts: Sequence[str]) -> float:
    """Minimal keyword-based scorer when VADER is not available."""
    positive = {
        "bullish",
        "moon",
        "buy",
        "breakout",
        "rally",
        "surge",
        "up",
        "gain",
        "pump",
    }
    negative = {
        "bearish",
        "dump",
        "sell",
        "crash",
        "drop",
        "down",
        "loss",
        "fear",
        "liquidate",
    }

    total = 0.0
    for text in texts:
        words = set(text.lower().split())
        pos = len(words & positive)
        neg = len(words & negative)
        if pos + neg > 0:
            total += (pos - neg) / (pos + neg)
    return round(total / len(texts), 4)
