# CryptoMind Intelligence System

Institutional-grade crypto research and intelligence platform. Combines market data, on-chain metrics, social sentiment, and AI reasoning agents into actionable investment intelligence.

## Quick Start

```bash
# 1. Install dependencies
pip install -e ".[dev]"

# 2. Configure environment
cp .env.example .env
# Edit .env with your API keys

# 3. Live terminal dashboard
python -m output.dashboard.cli BTC ETH SOL

# 4. Deep-dive analysis
python -c "import asyncio; from output.reporters.deep_dive import DeepDiveReporter; asyncio.run(DeepDiveReporter().analyze('BTC'))"

# 5. Run API server
uvicorn output.api.app:app --reload
```

## Architecture

```
ingestion/  →  processing/  →  intelligence/  →  output/
(collect)      (normalize)     (AI agents)        (deliver)
```

## Development Roadmap

- **Phase 1** — Foundation: data pipeline + CLI ✓
- **Phase 2** — Intelligence: AI agents + deep-dive reports
- **Phase 3** — Automation: scheduler + alerts + Telegram
- **Phase 4** — Scale: Docker + PostgreSQL + Prometheus

## Tech Stack

- **LLM:** Anthropic Claude (Sonnet for reasoning, Haiku for summarization)
- **Time-series DB:** DuckDB
- **Vector store:** ChromaDB
- **API:** FastAPI + WebSockets
- **Scheduling:** APScheduler
- **Cache:** Redis
- **Terminal UI:** Rich

## License

MIT
