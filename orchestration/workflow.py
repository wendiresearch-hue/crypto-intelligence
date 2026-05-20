"""Multi-step workflow definitions for complex analysis tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine

from core.logger import get_logger

logger = get_logger(__name__)


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class WorkflowStep:
    name: str
    fn: Callable[..., Coroutine]
    args: dict[str, Any] = field(default_factory=dict)
    status: StepStatus = StepStatus.PENDING
    result: Any = None
    error: str | None = None


class Workflow:
    """Sequential workflow executor with step tracking."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.steps: list[WorkflowStep] = []

    def add_step(self, name: str, fn: Callable, **kwargs: Any) -> "Workflow":
        """Append a step to the workflow.

        Args:
            name: Human-readable step name.
            fn: Async callable to execute.
            **kwargs: Arguments to pass to ``fn``.

        Returns:
            Self (for method chaining).
        """
        self.steps.append(WorkflowStep(name=name, fn=fn, args=kwargs))
        return self

    async def run(self, stop_on_failure: bool = True) -> dict[str, Any]:
        """Execute all workflow steps in order.

        Args:
            stop_on_failure: If True, abort remaining steps on first failure.

        Returns:
            Dict mapping step names to their results.
        """
        logger.info("Workflow '%s' starting (%d steps)", self.name, len(self.steps))
        results: dict[str, Any] = {}

        for step in self.steps:
            if step.status == StepStatus.SKIPPED:
                continue

            step.status = StepStatus.RUNNING
            logger.info("Workflow step: %s", step.name)

            try:
                step.result = await step.fn(**step.args)
                step.status = StepStatus.COMPLETED
                results[step.name] = step.result
            except Exception as exc:
                step.status = StepStatus.FAILED
                step.error = str(exc)
                results[step.name] = None
                logger.error("Workflow step '%s' failed: %s", step.name, exc)
                if stop_on_failure:
                    logger.error(
                        "Workflow '%s' aborted after step '%s'", self.name, step.name
                    )
                    break

        completed = sum(1 for s in self.steps if s.status == StepStatus.COMPLETED)
        logger.info(
            "Workflow '%s' done: %d/%d steps completed",
            self.name,
            completed,
            len(self.steps),
        )
        return results


# ---------------------------------------------------------------------------
# AnalysisWorkflow — high-level orchestrator for full daily analysis
# ---------------------------------------------------------------------------


class AnalysisWorkflow:
    """Orchestrates the full daily analysis cycle for a list of coins.

    Wraps pipeline execution, brief generation, alert evaluation, and
    delivery into two methods:

    - :meth:`run_full_daily_analysis` — used by the daily brief cron job
    - :meth:`run_on_demand_analysis` — used for ad-hoc single-coin queries

    All steps use graceful degradation: a failure in one step is logged
    but does not prevent subsequent steps from running.
    """

    async def run_full_daily_analysis(self, symbols: list[str]) -> str:
        """Run the complete daily analysis cycle for multiple coins.

        Steps (all run even if one fails):
        1. Run pipeline for all symbols in parallel.
        2. Generate daily brief via LLM.
        3. Evaluate alert rules against fresh analyses.
        4. Deliver brief via Telegram (if configured).
        5. Deliver triggered alerts via Telegram (if configured).

        Args:
            symbols: Uppercase ticker list.

        Returns:
            Generated brief text, or an error message string if all steps fail.
        """
        from output.alerts.alert_engine import AlertEngine
        from output.alerts.telegram_bot import TelegramBot
        from output.reporters.daily_brief import DailyBriefReporter
        from processing.pipeline import Pipeline

        logger.info("AnalysisWorkflow: starting full daily analysis for %s", symbols)

        # Step 1 — pipeline (parallel per symbol, gather results)
        pipeline = Pipeline()
        try:
            analyses = await pipeline.run(symbols)
            logger.info("AnalysisWorkflow: pipeline produced %d analyses", len(analyses))
        except Exception as exc:
            logger.error("AnalysisWorkflow: pipeline failed: %s", exc)
            analyses = []

        if not analyses:
            return "Analysis unavailable — pipeline returned no results."

        # Step 2 — brief generation
        brief_text = ""
        try:
            reporter = DailyBriefReporter()
            brief_text = await reporter.generate(analyses)
            logger.info("AnalysisWorkflow: brief generated (%d chars)", len(brief_text))
        except Exception as exc:
            logger.error("AnalysisWorkflow: brief generation failed: %s", exc)
            brief_text = f"Brief generation failed: {exc}"

        # Step 3 — alert evaluation
        alerts = []
        try:
            engine = AlertEngine()
            alerts = engine.evaluate(analyses)
            logger.info("AnalysisWorkflow: %d alert(s) triggered", len(alerts))
        except Exception as exc:
            logger.warning("AnalysisWorkflow: alert evaluation failed: %s", exc)

        # Step 4 — deliver brief
        bot = TelegramBot()
        if bot.is_configured and brief_text:
            try:
                await bot.send_message(brief_text)
                logger.info("AnalysisWorkflow: brief delivered via Telegram")
            except Exception as exc:
                logger.warning("AnalysisWorkflow: Telegram brief delivery failed: %s", exc)

        # Step 5 — deliver alerts
        if bot.is_configured and alerts:
            for alert in alerts:
                try:
                    await bot.send_alert(alert)
                except Exception as exc:
                    logger.warning(
                        "AnalysisWorkflow: alert delivery failed for %s: %s",
                        alert.id[:8],
                        exc,
                    )

        logger.info("AnalysisWorkflow: full daily analysis complete")
        return brief_text

    async def run_on_demand_analysis(self, symbol: str) -> dict[str, Any]:
        """Run a quick pipeline analysis for a single coin.

        Does not save results or trigger delivery — intended for ad-hoc queries.

        Args:
            symbol: Uppercase coin ticker (e.g. ``"BTC"``).

        Returns:
            Dict representation of the :class:`~core.types.CoinAnalysis`, or
            ``{"error": "..."}`` if the pipeline returns no results.
        """
        from processing.pipeline import Pipeline

        logger.info("AnalysisWorkflow: on-demand analysis for %s", symbol)
        try:
            pipeline = Pipeline()
            analyses = await pipeline.run([symbol.upper()])
        except Exception as exc:
            logger.error("AnalysisWorkflow: on-demand pipeline failed: %s", exc)
            return {"error": str(exc), "symbol": symbol.upper()}

        if not analyses:
            return {"error": f"No analysis available for {symbol.upper()}", "symbol": symbol.upper()}

        analysis = analyses[0]
        return {
            "symbol": analysis.symbol,
            "price_usd": analysis.price_usd,
            "market_cap": analysis.market_cap,
            "rsi_14": analysis.rsi_14,
            "macd_signal": analysis.macd_signal,
            "bb_position": analysis.bb_position,
            "volume_zscore": analysis.volume_zscore,
            "sentiment_composite": analysis.sentiment_composite,
            "confidence": getattr(analysis, "confidence", None),
            "recommendation": getattr(analysis, "recommendation", None),
            "timestamp": analysis.timestamp.isoformat(),
        }
