"""Orchestration task modules.

Each task is an independently runnable unit that wraps a domain operation
(ingestion, analysis, reporting, alert delivery) with:
- Job lifecycle tracking (save_job / update_job via DocumentStore)
- Structured TaskResult return type
- Graceful error handling that never propagates to the scheduler

Import convenience:
    from orchestration.tasks import (
        MarketIngestionTask, AnalysisTask, DailyBriefTask, AlertCheckTask
    )
"""

from orchestration.tasks.alert_task import AlertCheckTask
from orchestration.tasks.analysis_task import AnalysisTask
from orchestration.tasks.ingestion_task import MarketIngestionTask
from orchestration.tasks.reporting_task import DailyBriefTask

__all__ = [
    "MarketIngestionTask",
    "AnalysisTask",
    "DailyBriefTask",
    "AlertCheckTask",
]
