"""Structured analysis prompt templates."""


def coin_deep_dive_prompt(symbol: str, data_summary: str) -> str:
    """Generate a deep-dive analysis prompt for a coin.

    Args:
        symbol: Coin ticker.
        data_summary: Pre-formatted string of all relevant data points.

    Returns:
        Formatted prompt string.
    """
    return f"""Perform a comprehensive institutional-grade analysis of {symbol}.

DATA:
{data_summary}

REQUIRED OUTPUT STRUCTURE:
1. EXECUTIVE SUMMARY (2-3 sentences, conclusion first)
2. MARKET STRUCTURE ANALYSIS
   - Price trend (HTF weekly, MTF daily, LTF hourly)
   - Key support/resistance levels
   - Volume analysis
3. ON-CHAIN ANALYSIS
   - Network health assessment
   - Smart money activity
   - Supply dynamics
4. SENTIMENT ANALYSIS
   - Social media trend
   - News sentiment
   - Fear/greed assessment
5. FUNDAMENTAL ANALYSIS
   - Development activity
   - Tokenomics health
   - Competitive positioning
6. BULL THESIS (with catalyst, target, timeframe, invalidation)
7. BEAR THESIS (with catalyst, target, timeframe, invalidation)
8. RISK ASSESSMENT (low/medium/high with justification)
9. RECOMMENDATION: [strong_buy|buy|hold|sell|strong_sell]
10. CONFIDENCE: [0.0-1.0]

Be specific. Cite data points. State uncertainty explicitly."""


def alert_context_prompt(symbol: str, alert_type: str, trigger_value: float) -> str:
    """Generate context explanation prompt for an alert.

    Args:
        symbol: Coin ticker.
        alert_type: Type of alert that triggered.
        trigger_value: The value that triggered the alert.

    Returns:
        Formatted prompt string.
    """
    return f"""A {alert_type} alert triggered for {symbol} at value {trigger_value}.

Provide a brief (3-5 sentence) institutional-grade context explaining:
1. Why this alert is significant
2. Historical precedent for this type of alert
3. Immediate market implication
4. What to watch next

Be factual. Do not speculate beyond available data. Include confidence level."""


def daily_brief_prompt(market_snapshot: str, top_movers: str, key_events: str) -> str:
    """Generate the morning market brief prompt.

    Args:
        market_snapshot: Current market overview data.
        top_movers: Top gainers and losers.
        key_events: Notable events from last 24 hours.

    Returns:
        Formatted prompt string.
    """
    return f"""Generate the institutional daily crypto market brief.

MARKET SNAPSHOT:
{market_snapshot}

TOP MOVERS (24h):
{top_movers}

KEY EVENTS (last 24h):
{key_events}

OUTPUT FORMAT:
## CRYPTO INTELLIGENCE BRIEF — [DATE]

**MARKET SENTIMENT:** [RISK-ON|RISK-OFF|NEUTRAL]
**BTC DOMINANCE TREND:** [RISING|FALLING|STABLE]

### EXECUTIVE SUMMARY
[2-3 sentences — most important market development today]

### MARKET STRUCTURE
[3-4 bullet points on price action and structure]

### KEY EVENTS
[Top 3 events with market impact assessment]

### WATCHLIST
[3 coins worth monitoring today with brief reason]

### RISK FACTORS
[2-3 key risks for the next 24-48 hours]

*Confidence: [0.0-1.0] | Data freshness: [timestamp]*"""
