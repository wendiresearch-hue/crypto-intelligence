"""Narrative detection task — detect and log trending market narratives.

Scheduled every 6 hours to keep the narrative feed fresh without hammering
the LLM API.  Results are logged; persistence to DocumentStore can be added
when a ``narratives`` table is created in a future migration.
"""

from __future__ import annotations

from orchestration.tasks.base_task import BaseTask, TaskResult


class NarrativeDetectionTask(BaseTask):
    """Run narrative detection and return a TaskResult with narrative count."""

    async def run(
        self,
        timeframe: str = "24h",
        limit: int = 10,
    ) -> TaskResult:
        """Execute narrative detection for the given timeframe.

        Args:
            timeframe: Lookback window — ``"1h"``, ``"24h"``, ``"7d"``,
                or ``"30d"``.
            limit: Maximum narratives to detect (1–20).

        Returns:
            :class:`~orchestration.tasks.base_task.TaskResult` with
            ``items_processed`` = number of narratives detected.
        """
        return await self._tracked_run(
            "narrative_detection",
            self._detect(timeframe, limit),
        )

    async def _detect(self, timeframe: str, limit: int) -> int:
        from intelligence.agents.narrative_agent import NarrativeAgent

        agent = NarrativeAgent()
        result = await agent.detect_trending_narratives(
            timeframe=timeframe,
            limit=limit,
        )
        narratives = result.get("narratives", [])
        self.logger.info(
            "NarrativeDetectionTask: detected %d narratives (timeframe=%s)",
            len(narratives),
            timeframe,
        )
        return len(narratives)
