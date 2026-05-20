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
