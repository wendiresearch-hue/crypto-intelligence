# BUG FIX ACTION PLAN — Intelligence Layer Stabilization

> Generated from code analysis on 2026-05-19.
> All issues confirmed by runtime probing on Python 3.12.10.
> Scope: stabilize existing code only — no new features.

---

## FIX 1 — coordinator.py: asyncio.coroutine() removed in Python 3.11+

**File:** `intelligence/coordinator.py`
**Lines:** 46–51
**Severity:** CRITICAL — crashes on every call where `coin_analysis=None`

### Root Cause

```python
# BROKEN — asyncio.coroutine() was deprecated in 3.8, removed in 3.11
analysis_task = asyncio.create_task(
    self.analysis.run(analysis=coin_analysis) if coin_analysis
    else asyncio.coroutine(lambda: self.analysis._build_output(
        content={"note": "No CoinAnalysis provided"}, confidence=0.0
    ))()
)
```

`asyncio.coroutine()` does not exist in Python 3.11+. The no-analysis path crashes with
`AttributeError: module 'asyncio' has no attribute 'coroutine'`.

### Fix

Replace with a proper `async def` coroutine. Two secondary fixes in same file:
1. Move `_now()` inside the class as a `@staticmethod` — module-level helper for a
   class-internal concern is sloppy architecture.
2. Log a warning when `coin_analysis=None` so callers know the analysis path is degraded.

### Compatibility

Must work on Python 3.10, 3.11, 3.12. Use only standard `async def` — no deprecated APIs.

---

## FIX 2 — base_agent.py: _call_llm() blocks the event loop

**File:** `intelligence/agents/base_agent.py`
**Lines:** 39–64
**Severity:** HIGH — async parallelism in Coordinator does not work

### Root Cause

```python
def _call_llm(self, messages, ...) -> anthropic.types.Message:  # sync — blocks
    return self.client.messages.create(...)
```

All `agent.run()` are `async def`, but call the blocking `_call_llm()`.
`asyncio.gather()` in the coordinator schedules three tasks concurrently but they
execute serially because each call blocks the event loop thread.

### Fix

Add `async def _acall_llm()` that wraps the blocking call in `asyncio.to_thread()`.
Keep `_call_llm()` as a sync fallback (for tests and non-async contexts).
All agents update their `run()` to use `await self._acall_llm()`.

---

## FIX 3 — coordinator.py: memory_out never passed to ReasoningAgent

**File:** `intelligence/coordinator.py`
**Lines:** 70–74
**Severity:** HIGH — MemoryAgent runs but its output is silently dropped

### Root Cause

```python
research_out, analysis_out, memory_out = await asyncio.gather(...)
# memory_out is fetched but never used
synthesis_out = await self.reasoning.run(
    research_output=research_out,
    analysis_output=analysis_out,
    coin=coin,
    # memory_output=memory_out  ← MISSING
)
```

### Fix

Pass `memory_output=memory_out` to `ReasoningAgent.run()`.
Update `ReasoningAgent.run()` signature to accept and incorporate memory context.

---

## FIX 4 — base_agent.py + agents: hardcoded confidence scores

**Files:** `intelligence/agents/research_agent.py`, `intelligence/agents/analysis_agent.py`
**Severity:** MEDIUM — confidence scores are meaningless constants

### Root Cause

```python
# research_agent.py
return self._build_output(..., confidence=0.7)   # always 0.7, regardless of output

# analysis_agent.py
return self._build_output(..., confidence=0.75)  # always 0.75, regardless of output
```

CLAUDE.md states: "Always output a numerical confidence score (0-1)" — but these are
constants, not computed values.

### Fix

Parse the LLM's own output to extract confidence. ReasoningAgent already does this
correctly with `_extract_confidence()`. Apply the same pattern to Research and Analysis agents.

---

## FIX 5 — coordinator.py + deep_dive.py: Pipeline never feeds CoinAnalysis to agents

**Files:** `intelligence/coordinator.py`, `output/reporters/deep_dive.py`
**Severity:** HIGH — AnalysisAgent receives no data → always confidence=0.0

### Root Cause

`DeepDiveReporter.analyze(coin)` calls `Coordinator.analyze_coin(coin, coin_analysis=None)`.
No caller ever fetches a `CoinAnalysis` from `Pipeline` before calling the coordinator.
The AnalysisAgent gets `None`, produces "No CoinAnalysis provided" with `confidence=0.0`.

### Fix

`DeepDiveReporter.analyze()` must:
1. Call `Pipeline.run([coin])` first to get a `CoinAnalysis`
2. Pass the result to `Coordinator.analyze_coin(coin, coin_analysis=analysis)`

---

## FIX 6 — daily_brief.py: bypasses agent framework, creates raw LLM client

**File:** `output/reporters/daily_brief.py`
**Lines:** 41–53
**Severity:** MEDIUM — architectural inconsistency

### Root Cause

```python
client = anthropic.Anthropic(api_key=cfg.llm.anthropic_api_key)  # raw client
response = client.messages.create(...)                            # no system prompt
```

This bypasses `BaseAgent`, has no structured output, no confidence score,
no error handling, and duplicates client setup that `BaseAgent.__init__` already does.

### Fix

Create a `BriefAgent(BaseAgent)` or use a shared `LLMClient` helper so that
`DailyBriefReporter` uses the agent framework like everything else.

---

## FIX 7 — error paths: __import__ hack across three agents

**Files:** `intelligence/agents/research_agent.py`, `analysis_agent.py`, `reasoning_agent.py`
**Severity:** LOW — code quality

### Root Cause

```python
# error handler in research_agent.py, analysis_agent.py, reasoning_agent.py
timestamp=__import__("datetime").datetime.now(__import__("datetime").timezone.utc)
```

`datetime` and `timezone` are already imported at the top of `base_agent.py`.
This pattern is unnecessary, verbose, and fragile.

### Fix

Use `datetime.now(timezone.utc)` from the already-imported `datetime` module in
`base_agent.py`, or add a `_error_output()` helper to `BaseAgent` that all agents call.

---

## Implementation Order

| # | Fix | File(s) | Priority |
|---|-----|---------|----------|
| 1 | Remove asyncio.coroutine() | coordinator.py | CRITICAL |
| 2 | Async _acall_llm() | base_agent.py + all agents | HIGH |
| 3 | Pass memory_out to ReasoningAgent | coordinator.py + reasoning_agent.py | HIGH |
| 4 | Fix hardcoded confidence | research_agent.py, analysis_agent.py | MEDIUM |
| 5 | Pipeline → Coordinator integration | coordinator.py, deep_dive.py | HIGH |
| 6 | DailyBriefReporter agent framework | daily_brief.py | MEDIUM |
| 7 | Error path __import__ cleanup | all three agents | LOW |

---

## Test Coverage Required

After each fix, add tests to `tests/unit/test_intelligence.py`:
- All agents mocked with `unittest.mock.AsyncMock` for `_acall_llm()`
- Coordinator tests for both `coin_analysis=None` and `coin_analysis=<CoinAnalysis>`
- Integration test: Pipeline → Coordinator → AgentOutput with mocked LLM
