"""Macro context task — fetch and assess macro market indicators.

Scheduled every hour to keep the macro assessment fresh.  Results are logged;
persistence can be added when a macro table is created in a future migration.
"""

from __future__ import annotations

from orchestration.tasks.base_task import BaseTask, TaskResult


class MacroContextTask(BaseTask):
    """Run macro market assessment and return a TaskResult."""

    async def run(self, sentiment: str = "neutral") -> TaskResult:
        """Execute macro assessment.

        Args:
            sentiment: Current market sentiment — ``"bullish"``, ``"neutral"``,
                or ``"bearish"``.

        Returns:
            :class:`~orchestration.tasks.base_task.TaskResult` with
            ``items_processed`` = 1 on success.
        """
        return await self._tracked_run(
            "macro_context",
            self._assess(sentiment),
        )

    async def _assess(self, sentiment: str) -> int:
        from processing.signals.macro_context import assess_macro_context, fetch_macro_data

        market_data = fetch_macro_data()
        result = assess_macro_context(market_data, sentiment=sentiment)
        self.logger.info(
            "MacroContextTask: condition=%s score=%.3f data_available=%s",
            result.get("market_condition"),
            result.get("macro_score", 0.0),
            market_data.get("data_available", False),
        )
        return 1
