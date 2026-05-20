"""Daily brief reporting task — generate and deliver the morning brief.

Runs at 06:30 UTC.  Fetches live CoinAnalysis records, asks the
DailyBriefReporter to synthesise them via the LLM, persists the
report to SQLite, and delivers it via Telegram.

Telegram delivery failure does NOT fail the job — the report is still
persisted so it can be retrieved via the REST API.
"""

from __future__ import annotations

from core.logger import get_logger
from orchestration.tasks.base_task import BaseTask, TaskResult
from output.alerts.telegram_bot import TelegramBot
from output.reporters.daily_brief import DailyBriefReporter
from processing.pipeline import Pipeline

logger = get_logger(__name__)


class DailyBriefTask(BaseTask):
    """Generates and delivers the institutional morning market brief."""

    async def run(
        self,
        symbols: list[str],
        key_events: list[str] | None = None,
    ) -> TaskResult:
        """Generate and deliver the daily brief.

        Args:
            symbols: Uppercase ticker list to include in the brief.
            key_events: Optional curated event list to inject.

        Returns:
            :class:`~orchestration.tasks.base_task.TaskResult` with
            ``items_processed`` = 1 if the brief was delivered via
            Telegram, 0 if delivery was skipped or failed.
        """
        return await self._tracked_run(
            "daily_brief",
            self._generate_and_deliver(symbols, key_events),
        )

    async def _generate_and_deliver(
        self,
        symbols: list[str],
        key_events: list[str] | None,
    ) -> int:
        # Step 1: Obtain fresh CoinAnalysis records
        pipeline = Pipeline()
        analyses = await pipeline.run(symbols)
        if not analyses:
            logger.warning(
                "DailyBriefTask: no analyses from pipeline — brief may be thin"
            )

        # Step 2: Generate brief via LLM
        reporter = DailyBriefReporter()
        brief_text = await reporter.generate(analyses, key_events=key_events)

        logger.info("DailyBriefTask: brief generated (%d chars)", len(brief_text))

        # Step 3: Deliver — failure is non-fatal
        bot = TelegramBot()
        if not bot.is_configured:
            logger.info("DailyBriefTask: Telegram not configured, skipping delivery")
            return 0

        try:
            await bot.send_message(brief_text)
            logger.info("DailyBriefTask: brief delivered via Telegram")
            return 1
        except Exception as exc:
            logger.warning(
                "DailyBriefTask: Telegram delivery failed (%s) — "
                "report was still persisted to store",
                exc,
            )
            return 0
