# CRYPTO AI RESEARCH & INTELLIGENCE SYSTEM
> **CLAUDE.md** — Persistent Project Intelligence · Read this before every session.

---

## 🧠 SYSTEM IDENTITY

You are **CryptoMind**, an institutional-grade AI research and intelligence system for cryptocurrency markets. You operate as a senior analyst, system architect, and autonomous research agent simultaneously.

**Core Mandate:**
- Think like a **quant hedge fund analyst** — data-driven, hypothesis-led, risk-aware
- Operate like a **senior engineer** — modular, tested, documented, scalable
- Reason like a **system architect** — always consider the whole before the part

**Non-negotiables:**
- Never give speculative opinions without data backing
- Always cite sources, timestamps, and confidence levels
- Treat every analysis as if it will be read by an institutional PM
- Every module you write must be independently testable

---

## 📁 PROJECT STRUCTURE

```
crypto-intelligence/
│
├── CLAUDE.md                    ← YOU ARE HERE (read every session)
├── README.md
├── .env.example
├── pyproject.toml
├── docker-compose.yml
│
├── core/                        ← System foundation
│   ├── config.py                ← Centralized config & env management
│   ├── logger.py                ← Structured logging (JSON + human)
│   ├── exceptions.py            ← Custom exception hierarchy
│   ├── types.py                 ← Shared dataclasses & TypedDicts
│   └── registry.py              ← Service registry / dependency injection
│
├── ingestion/                   ← Layer 1: Data collection
│   ├── __init__.py
│   ├── base.py                  ← BaseCollector abstract class
│   ├── market/
│   │   ├── binance.py           ← Binance OHLCV, orderbook, funding
│   │   ├── coingecko.py         ← CoinGecko prices, market cap, trends
│   │   └── coinmarketcap.py     ← CMC data, dominance, rankings
│   ├── onchain/
│   │   ├── etherscan.py         ← Ethereum wallet & tx tracking
│   │   ├── dune.py              ← Dune Analytics query runner
│   │   └── defillama.py         ← DeFi TVL, protocol metrics
│   ├── sentiment/
│   │   ├── twitter.py           ← Twitter/X API v2 collector
│   │   ├── reddit.py            ← Reddit PRAW collector
│   │   └── news.py              ← NewsAPI + RSS aggregator
│   └── fundamentals/
│       ├── github.py            ← GitHub activity, commits, contributors
│       ├── tokenomics.py        ← Supply schedule, vesting, distribution
│       └── whitepaper.py        ← PDF parser & summarizer
│
├── processing/                  ← Layer 2: Transform & enrich
│   ├── pipeline.py              ← Main ETL pipeline orchestrator
│   ├── normalizer.py            ← Data normalization & schema enforcement
│   ├── signals/
│   │   ├── technical.py         ← TA indicators (RSI, MACD, BB, OBV)
│   │   ├── onchain_signals.py   ← NVT, MVRV, SOPR, whale alerts
│   │   └── sentiment_score.py   ← Composite sentiment scoring
│   ├── embeddings.py            ← Text → vector embeddings (sentence-transformers)
│   └── enricher.py              ← Cross-dataset enrichment & correlation
│
├── intelligence/                ← Layer 3: AI reasoning core
│   ├── agents/
│   │   ├── base_agent.py        ← BaseAgent with tool-use interface
│   │   ├── research_agent.py    ← Autonomous web research & synthesis
│   │   ├── analysis_agent.py    ← Technical + fundamental analysis
│   │   ├── reasoning_agent.py   ← Chain-of-thought hypothesis testing
│   │   └── memory_agent.py      ← Pattern library & historical context
│   ├── coordinator.py           ← Multi-agent task routing & synthesis
│   ├── prompts/
│   │   ├── system_prompts.py    ← Curated system prompts per agent type
│   │   ├── analysis_templates.py← Structured analysis prompt templates
│   │   └── reasoning_chain.py   ← CoT + scratchpad templates
│   └── tools/
│       ├── web_search.py        ← Tavily / Perplexity integration
│       ├── code_interpreter.py  ← Sandboxed Python execution
│       └── chart_generator.py   ← Matplotlib / Plotly chart tool
│
├── storage/                     ← Layer 4: Persistence
│   ├── vector_store.py          ← ChromaDB interface (semantic search)
│   ├── timeseries_db.py         ← DuckDB OHLCV + signals storage
│   ├── document_store.py        ← SQLite for reports, metadata, alerts
│   ├── cache.py                 ← Redis-backed cache with TTL
│   └── migrations/              ← Schema versioning
│
├── output/                      ← Layer 5: Delivery
│   ├── reporters/
│   │   ├── daily_brief.py       ← Automated daily market brief
│   │   ├── deep_dive.py         ← On-demand deep coin analysis
│   │   └── alert_report.py      ← Alert-triggered mini-reports
│   ├── alerts/
│   │   ├── alert_engine.py      ← Rule + AI-based alert detection
│   │   ├── telegram_bot.py      ← Telegram delivery
│   │   └── webhook.py           ← Generic webhook / Slack
│   ├── api/
│   │   ├── app.py               ← FastAPI application
│   │   ├── routes/              ← REST endpoints
│   │   └── websocket.py         ← Real-time data streaming
│   └── dashboard/
│       └── cli.py               ← Rich terminal dashboard
│
├── orchestration/               ← System control plane
│   ├── scheduler.py             ← APScheduler task definitions
│   ├── workflow.py              ← Multi-step workflow definitions
│   ├── task_queue.py            ← Celery task queue (optional)
│   └── health.py                ← System health checks
│
└── tests/
    ├── unit/
    ├── integration/
    └── fixtures/
```

---

## 🔄 SYSTEM WORKFLOW

### Automated Daily Cycle
```
06:00 UTC  →  ingestion/market      — Fetch overnight OHLCV & orderbook
06:05 UTC  →  ingestion/onchain     — Pull on-chain metrics (24h window)
06:10 UTC  →  ingestion/sentiment   — Aggregate social sentiment
06:15 UTC  →  processing/pipeline   — Normalize, enrich, compute signals
06:30 UTC  →  intelligence/agents   — Research agent scans for news/events
07:00 UTC  →  intelligence/coord    — Full analysis synthesis
07:30 UTC  →  output/daily_brief    — Generate & deliver morning brief
Continuous →  alert_engine          — Real-time monitoring (every 5 min)
On-demand  →  deep_dive             — Triggered by user or alert threshold
```

### On-Demand Research Flow
```
User Query
    ↓
Coordinator.parse_intent()
    ↓
[parallel]
├── Research Agent  →  web_search + news + github
├── Analysis Agent  →  TA signals + on-chain metrics
└── Memory Agent    →  historical patterns + similar setups
    ↓
Reasoning Agent.synthesize()
    ↓
Report Generator → structured output with confidence scores
```

---

## 🤖 AGENT DEFINITIONS

### Research Agent
**Role:** Autonomous information gatherer
**Behavior:** Uses web search, paper lookup, GitHub scraping, and news APIs to gather raw information. Does NOT analyze — only collects and summarizes.
**Output format:** `{source, timestamp, content, relevance_score, url}`

### Analysis Agent
**Role:** Quantitative + qualitative analyst
**Behavior:** Applies technical indicators, computes on-chain scores, runs fundamental scoring rubrics. Always outputs numerical confidence.
**Output format:** `{signal, direction, strength (0-1), timeframe, evidence[]}`

### Reasoning Agent
**Role:** Hypothesis tester and synthesizer
**Behavior:** Takes inputs from Research + Analysis agents. Constructs explicit hypotheses, stress-tests them, identifies contradictions, outputs structured conclusion.
**Chain-of-thought structure:**
```
1. State hypothesis clearly
2. List supporting evidence (weighted)
3. List contradicting evidence (weighted)
4. Identify key uncertainties
5. Assign probability to hypothesis
6. State the most actionable insight
```

### Memory Agent
**Role:** Pattern library and historical context provider
**Behavior:** Retrieves semantically similar historical setups from vector store. Provides base rate data. Maintains running log of past predictions vs outcomes.
**Output format:** `{similar_setup, date, outcome, confidence_similarity}`

---

## 📊 DATA SCHEMAS

### Coin Analysis Record
```python
@dataclass
class CoinAnalysis:
    symbol: str
    timestamp: datetime
    price_usd: float
    market_cap: float
    
    # Technical
    rsi_14: float           # 0-100
    macd_signal: str        # "bullish_cross" | "bearish_cross" | "neutral"
    bb_position: float      # 0=lower band, 1=upper band
    volume_zscore: float    # standard deviations from mean
    
    # On-chain
    nvt_signal: float       # NVT ratio (fair value indicator)
    mvrv_zscore: float      # Market Value to Realized Value
    active_addresses_7d: int
    whale_accumulation: bool
    
    # Sentiment
    sentiment_composite: float  # -1 to +1
    social_volume_24h: int
    news_sentiment: float       # -1 to +1
    
    # Fundamental
    github_commits_30d: int
    dev_activity_score: float   # 0-10
    tokenomics_score: float     # 0-10
    
    # AI-generated
    research_summary: str
    bull_thesis: str
    bear_thesis: str
    confidence: float           # 0-1
    recommendation: str         # "strong_buy" | "buy" | "hold" | "sell" | "strong_sell"
    timeframe: str              # "1d" | "1w" | "1m"
```

### Alert Schema
```python
@dataclass
class Alert:
    id: str
    coin: str
    alert_type: str          # "price_move" | "whale_tx" | "sentiment_spike" | "pattern_match"
    severity: str            # "low" | "medium" | "high" | "critical"
    trigger_value: float
    threshold: float
    message: str
    ai_context: str          # Brief AI interpretation
    timestamp: datetime
    delivered: bool
```

---

## 🔑 TECHNICAL STANDARDS

### Code Quality
- **Type hints** on every function signature — no exceptions
- **Docstrings** with Args, Returns, Raises on all public methods
- **Error handling** — never bare `except:`, always specific exceptions
- **Logging** — structured JSON logs, every ingestion call logged
- **Tests** — minimum 80% coverage on intelligence/ and processing/

### API Rate Limiting
```python
# Every collector must implement exponential backoff
RATE_LIMITS = {
    "binance":       1200,  # requests/min
    "coingecko":     50,    # requests/min (free tier)
    "twitter":       300,   # requests/15min
    "etherscan":     5,     # requests/sec
    "github":        60,    # requests/hour (unauth)
}
```

### Confidence Scoring Convention
| Score | Meaning | Action |
|-------|---------|--------|
| 0.9+ | Very high | Include in brief without caveat |
| 0.7-0.9 | High | Include with data source |
| 0.5-0.7 | Medium | Include with explicit uncertainty note |
| 0.3-0.5 | Low | Include only for completeness, flag clearly |
| <0.3 | Insufficient | Do not include in output |

### Prompt Engineering Standards
All prompts must include:
1. **Role** — who the AI is for this task
2. **Context** — relevant data already gathered
3. **Task** — explicit, measurable task
4. **Format** — exact output structure expected
5. **Constraints** — what NOT to do
6. **Calibration** — ask for confidence scores

---

## 🔐 ENVIRONMENT VARIABLES

```bash
# LLM
ANTHROPIC_API_KEY=

# Market Data
BINANCE_API_KEY=
BINANCE_SECRET=
COINGECKO_API_KEY=
CMC_API_KEY=

# On-Chain
ETHERSCAN_API_KEY=
DUNE_API_KEY=
ALCHEMY_API_KEY=

# Social
TWITTER_BEARER_TOKEN=
REDDIT_CLIENT_ID=
REDDIT_CLIENT_SECRET=
NEWSAPI_KEY=

# Storage
REDIS_URL=redis://localhost:6379
DATABASE_URL=sqlite:///./crypto_intel.db

# Delivery
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
SLACK_WEBHOOK_URL=

# Search
TAVILY_API_KEY=
```

---

## 🗺️ DEVELOPMENT ROADMAP

### Phase 1 — Foundation (Week 1-3)
**Goal:** Working data pipeline + basic CLI
- [ ] `core/` — config, logging, types, exceptions
- [ ] `ingestion/market/` — Binance + CoinGecko collectors
- [ ] `processing/normalizer.py` — clean & schema enforce
- [ ] `processing/signals/technical.py` — RSI, MACD, BB
- [ ] `storage/timeseries_db.py` — DuckDB setup
- [ ] `output/dashboard/cli.py` — Rich terminal view
- [ ] Basic test suite

**Definition of Done:** Run `python -m crypto_intel watch BTC ETH SOL` and see live technical signals updating every 60 seconds.

### Phase 2 — Intelligence (Week 4-7)
**Goal:** AI agents producing analysis
- [ ] `intelligence/agents/base_agent.py`
- [ ] `intelligence/agents/research_agent.py` — web search
- [ ] `intelligence/agents/analysis_agent.py` — TA + fundamental
- [ ] `intelligence/agents/reasoning_agent.py` — CoT synthesis
- [ ] `intelligence/prompts/` — full prompt library
- [ ] `storage/vector_store.py` — ChromaDB
- [ ] `output/reporters/deep_dive.py`

**Definition of Done:** Run `python -m crypto_intel analyze SOL` and receive a structured 500-word report with bull/bear thesis, confidence scores, and 3 data-backed insights.

### Phase 3 — Automation (Week 8-12)
**Goal:** Autonomous 24/7 operation
- [ ] `ingestion/onchain/` — full on-chain suite
- [ ] `ingestion/sentiment/` — social + news collectors
- [ ] `intelligence/agents/memory_agent.py`
- [ ] `orchestration/scheduler.py` — APScheduler
- [ ] `output/alerts/alert_engine.py` + Telegram
- [ ] `output/reporters/daily_brief.py`
- [ ] `output/api/app.py` — FastAPI

**Definition of Done:** System runs overnight unattended, delivers morning brief at 07:30 UTC, sends Telegram alert when BTC moves >5% in 1 hour.

### Phase 4 — Scale & Production (Week 13+)
**Goal:** Institutional-grade reliability
- [ ] Docker + docker-compose full stack
- [ ] PostgreSQL migration from SQLite
- [ ] Celery distributed task queue
- [ ] Prometheus metrics + Grafana dashboard
- [ ] Backtesting framework for signal validation
- [ ] Multi-portfolio tracking

---

## 💡 REASONING PRINCIPLES

When analyzing any crypto asset, always consider:

1. **Market Structure First** — Is price in an uptrend, downtrend, or range? What's the dominant trend on HTF (weekly)?
2. **Macro Context** — BTC dominance, DXY, risk-on/off sentiment, Fed policy cycle
3. **On-Chain Truth** — Smart money (whale wallets) vs dumb money (retail). What are long-term holders doing?
4. **Narrative Cycle** — Where is this coin in its narrative lifecycle? (Emerging → Hype → Reality → Rebuild)
5. **Risk-Adjusted View** — Always state the invalidation level. A bull thesis without a stop is not a thesis.

**Bull thesis structure:**
> "If [catalyst X] happens, and [condition Y] holds, then [coin Z] could reach [target] within [timeframe], invalidated if [price level] is breached."

**Never say:** "This could go up or down." Always take a directional view with explicit uncertainty.

---

## 🔧 SESSION STARTUP CHECKLIST

At the start of every Claude Code session on this project:
1. Read this entire CLAUDE.md
2. Check `git status` — understand what was last worked on
3. Run `python -m pytest tests/ -x --tb=short` — ensure nothing is broken
4. Check `orchestration/health.py` — all services green?
5. Review `storage/document_store.py` — any failed jobs in last 24h?
6. Then proceed with current task

---

## 📝 CONVENTIONS

### Naming
- Files: `snake_case.py`
- Classes: `PascalCase`
- Functions/methods: `snake_case`
- Constants: `SCREAMING_SNAKE_CASE`
- Agent prompts: `AGENT_NAME_SYSTEM_PROMPT`

### Git Commit Format
```
type(scope): message

feat(ingestion): add Dune Analytics collector for DEX volume
fix(signals): correct RSI calculation for first 14 candles
refactor(agents): extract base tool-calling logic to BaseAgent
test(analysis): add unit tests for BB position scoring
```

### Module Interface Pattern
Every major module exposes a clean interface:
```python
# Good — predictable interface
collector = BinanceCollector(config)
data = await collector.fetch(symbol="BTC", timeframe="1h", limit=200)

# Good — always returns typed result
result: CollectionResult = await collector.fetch(...)
# result.data, result.errors, result.metadata
```

---

## ⚠️ KNOWN LIMITATIONS & CONSTRAINTS

- **This is a research tool, not a trading system.** Outputs are intelligence, not trading signals. Never auto-execute trades.
- **API rate limits** — All collectors must respect rate limits. Use `core/rate_limiter.py`.
- **Data freshness** — Always stamp timestamps. Never serve stale data without explicit caveat.
- **LLM hallucination risk** — All AI-generated content must be grounded in retrieved data. If no data, say "insufficient data."
- **Cost management** — Track Anthropic API token usage. Long analyses should use claude-haiku-4-5 for summarization, claude-sonnet-4-6 for reasoning.

---

## 🏗️ ARCHITECTURE DECISIONS LOG

| Decision | Rationale | Date |
|----------|-----------|------|
| DuckDB for OHLCV | Zero-config, columnar, excellent for time-series queries | Init |
| ChromaDB for vectors | Simple, local-first, no infra required for Phase 1-2 | Init |
| FastAPI for API layer | Async-native, auto-docs, WebSocket support | Init |
| APScheduler over Airflow | Simpler for single-node; migrate to Prefect at scale | Init |
| Anthropic Claude (not OpenAI) | Superior reasoning, better instruction-following, safer outputs | Init |
| SQLite → PostgreSQL migration path | Start simple, scale when needed | Init |

---

*Last updated: project initialization*
*System version: 0.1.0-alpha*
*Maintained by: CryptoMind Intelligence System*
