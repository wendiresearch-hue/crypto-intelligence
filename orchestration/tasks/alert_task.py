"""Alert check task — evaluate signals and deliver triggered alerts.

Runs every 5 minutes.  Evaluates the latest CoinAnalysis records against
all alert rules (RSI, volume, sentiment, whale, MACD cross), enriches
each alert with AI context, persists to SQLite, and delivers via Telegram.

Individual alert delivery failures are logged and counted but do NOT
abort the rest of the batch — one failed delivery never blocks others.
"""

from __future__ import annotations

from core.logger import get_logger
from orchestration.tasks.base_task import BaseTask, TaskResult
from output.alerts.alert_engine import AlertEngine
from output.alerts.telegram_bot import TelegramBot
from output.reporters.alert_report import AlertReporter
from processing.pipeline import Pipeline
from storage.document_store import DocumentStore

logger = get_logger(__name__)


class AlertCheckTask(BaseTask):
    """Evaluates signals, generates alerts, and delivers them."""

    async def run(self, symbols: list[str]) -> TaskResult:
        """Run one alert-check cycle for all symbols.

        Args:
            symbols: Uppercase ticker list to evaluate.

        Returns:
            :class:`~orchestration.tasks.base_task.TaskResult` with
            ``items_processed`` = number of alerts successfully delivered.
        """
        return await self._tracked_run(
            "alert_check",
            self._check_and_deliver(symbols),
        )

    async def _check_and_deliver(self, symbols: list[str]) -> int:
        # Step 1: Run pipeline for fresh signals
        pipeline = Pipeline()
        analyses = await pipeline.run(symbols)

        if not analyses:
            logger.debug("AlertCheckTask: no analyses — nothing to evaluate")
            return 0

        # Step 2: Evaluate alert rules
        engine = AlertEngine()
        alerts = engine.evaluate(analyses)

        if not alerts:
            logger.debug("AlertCheckTask: no alerts triggered")
            return 0

        logger.info("AlertCheckTask: %d alert(s) triggered", len(alerts))

        # Step 3: Enrich + persist + deliver
        reporter = AlertReporter()
        bot = TelegramBot()
        store = DocumentStore()
        delivered = 0

        try:
            for alert in alerts:
                # Enrich with AI context (non-fatal if LLM call fails)
                try:
                    alert.ai_context = await reporter.generate_context(alert)
                except Exception as exc:
                    logger.debug(
                        "AlertCheckTask: AI context failed for %s: %s",
                        alert.id[:8],
                        exc,
                    )

                # Persist regardless of delivery
                try:
                    store.save_alert(alert)
                except Exception as exc:
                    logger.warning(
                        "AlertCheckTask: could not persist alert %s: %s",
                        alert.id[:8],
                        exc,
                    )

                # Deliver via Telegram
                if not bot.is_configured:
                    logger.debug(
                        "AlertCheckTask: Telegram not configured, skipping delivery"
                    )
                    continue

                try:
                    await bot.send_alert(alert)
                    alert.delivered = True
                    store.update_alert_delivered(alert.id)
                    delivered += 1
                    logger.debug(
                        "AlertCheckTask: delivered alert %s (%s/%s)",
                        alert.id[:8],
                        alert.alert_type,
                        alert.severity,
                    )
                except Exception as exc:
                    logger.warning(
                        "AlertCheckTask: delivery failed for alert %s: %s",
                        alert.id[:8],
                        exc,
                    )
        finally:
            store.close()

        logger.info("AlertCheckTask: %d/%d alerts delivered", delivered, len(alerts))
        return delivered
