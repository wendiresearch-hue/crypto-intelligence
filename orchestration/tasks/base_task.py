"""Base task — job lifecycle tracking and result envelope.

Every orchestration task inherits from BaseTask and uses _tracked_run()
to wrap its coroutine.  This guarantees that:
- Every execution is recorded in DocumentStore as a job row
- Success and failure both update the job status
- The scheduler never receives an unhandled exception from a task
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable

from core.logger import get_logger


@dataclass
class TaskResult:
    """Structured result returned by every task.run() call.

    Attributes:
        success: True if the task completed without error.
        job_id: DocumentStore job ID for audit trail.
        task_type: Human-readable task category name.
        duration_s: Wall-clock runtime in seconds.
        items_processed: Domain-specific count (candles, alerts, …).
        errors: Non-empty only when success is False.
        metadata: Optional extra data the caller may inspect.
    """

    success: bool
    job_id: str
    task_type: str
    duration_s: float
    items_processed: int = 0
    errors: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseTask:
    """Abstract base for all orchestration tasks.

    Subclasses call :meth:`_tracked_run` with a coroutine that performs
    the actual work.  BaseTask handles job creation, timing, and status
    updates so subclasses only contain domain logic.

    Args:
        store: Optional pre-constructed DocumentStore.  If omitted,
               a new store is created using the default config.
    """

    def __init__(self, store: Any | None = None) -> None:
        self._store = store
        self.logger = get_logger(self.__class__.__name__)

    def _get_store(self):
        """Return the DocumentStore, creating it lazily if needed."""
        if self._store is None:
            from storage.document_store import DocumentStore

            self._store = DocumentStore()
        return self._store

    async def _tracked_run(
        self,
        task_type: str,
        coro: Awaitable[int],
    ) -> TaskResult:
        """Execute a coroutine under full job-lifecycle tracking.

        Creates a ``running`` job record before execution and updates it
        to ``completed`` or ``failed`` afterwards regardless of outcome.

        Args:
            task_type: Category label stored in the jobs table.
            coro: Awaitable that returns an int (items processed count).

        Returns:
            :class:`TaskResult` with success flag, timing, and item count.
        """
        job_id = f"{task_type}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        store = self._get_store()
        start = time.monotonic()

        try:
            store.save_job(job_id, task_type)
        except Exception as exc:
            self.logger.warning("Could not save job record: %s", exc)

        try:
            items = await coro
            duration = time.monotonic() - start
            try:
                store.update_job(job_id, "completed")
            except Exception:
                pass
            self.logger.info(
                "%s completed: job=%s items=%d duration=%.2fs",
                task_type,
                job_id,
                items,
                duration,
            )
            return TaskResult(
                success=True,
                job_id=job_id,
                task_type=task_type,
                duration_s=duration,
                items_processed=items,
            )
        except Exception as exc:
            duration = time.monotonic() - start
            self.logger.error("%s FAILED: %s (%.2fs)", task_type, exc, duration)
            try:
                store.update_job(job_id, "failed", error=str(exc))
            except Exception:
                pass
            return TaskResult(
                success=False,
                job_id=job_id,
                task_type=task_type,
                duration_s=duration,
                errors=[str(exc)],
            )
