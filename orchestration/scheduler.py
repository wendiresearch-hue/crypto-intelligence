"""CryptoScheduler — APScheduler-backed orchestration control plane.

Schedules and manages three recurring jobs:

  1. Market Ingestion   — IntervalTrigger(seconds=60)
     Fetches live OHLCV from Binance + CoinGecko and writes to DuckDB.

  2. Alert Check        — IntervalTrigger(seconds=300)  [every 5 min]
     Evaluates the latest CoinAnalysis against alert rules and
     delivers triggered alerts via Telegram.

  3. Daily Brief        — CronTrigger(hour=6, minute=30, timezone=UTC)
     Generates the institutional morning brief and delivers via Telegram.

Each job is wrapped in a task class (orchestration.tasks.*) that handles
its own error logging and job-tracking via DocumentStore.  The scheduler
never crashes on task failure — exceptions are caught at the task level.

Usage (production)::

    scheduler = CryptoScheduler()
    await scheduler.start()           # non-blocking, runs in background
    # ... application runs ...
    await scheduler.stop()

Usage (testing)::

    scheduler = CryptoScheduler(
        symbols=["BTC"],
        ingestion_interval_s=3600,    # very slow for tests
        alert_interval_s=3600,
    )
    apscheduler_instance = scheduler.build()
    assert len(apscheduler_instance.get_jobs()) == 3
"""

from __future__ import annotations

from typing import Any

from core.logger import get_logger

logger = get_logger(__name__)

# Default symbol watchlist — override via CryptoScheduler(symbols=[...])
WATCHED_SYMBOLS: list[str] = ["BTC", "ETH", "SOL", "BNB", "XRP"]


class CryptoScheduler:
    """Wraps APScheduler to run the three scheduled orchestration jobs.

    Args:
        symbols: Coin ticker list passed to every task.
        ingestion_interval_s: Seconds between market ingestion runs (default 60).
        alert_interval_s: Seconds between alert checks (default 300 = 5 min).
        brief_hour: UTC hour for the daily brief cron (default 6).
        brief_minute: UTC minute for the daily brief cron (default 30).
    """

    def __init__(
        self,
        symbols: list[str] | None = None,
        ingestion_interval_s: int = 60,
        alert_interval_s: int = 300,
        brief_hour: int = 6,
        brief_minute: int = 30,
    ) -> None:
        self.symbols: list[str] = [s.upper() for s in (symbols or WATCHED_SYMBOLS)]
        self.ingestion_interval_s = ingestion_interval_s
        self.alert_interval_s = alert_interval_s
        self.brief_hour = brief_hour
        self.brief_minute = brief_minute
        self._scheduler: Any = None  # AsyncIOScheduler, imported lazily

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def build(self) -> Any:
        """Construct and configure the APScheduler instance.

        Call this before :meth:`start` if you need the scheduler object
        (e.g. for testing job counts without starting the event loop).

        Returns:
            Configured ``AsyncIOScheduler`` instance (not yet started).

        Raises:
            ImportError: If ``apscheduler`` is not installed.
        """
        try:
            from apscheduler.schedulers.asyncio import AsyncIOScheduler
            from apscheduler.triggers.cron import CronTrigger
            from apscheduler.triggers.interval import IntervalTrigger
        except ImportError as exc:
            raise ImportError(
                "apscheduler not installed — run: pip install apscheduler"
            ) from exc

        scheduler = AsyncIOScheduler(timezone="UTC")

        # Job 1 — Market Ingestion every N seconds
        scheduler.add_job(
            self._job_market_ingestion,
            IntervalTrigger(seconds=self.ingestion_interval_s),
            id="market_ingestion",
            name="Market OHLCV ingestion",
            replace_existing=True,
            max_instances=1,  # never overlap
            misfire_grace_time=30,  # tolerate up to 30s late start
        )

        # Job 2 — Alert Check every N seconds
        scheduler.add_job(
            self._job_alert_check,
            IntervalTrigger(seconds=self.alert_interval_s),
            id="alert_check",
            name="Alert evaluation + delivery",
            replace_existing=True,
            max_instances=1,
            misfire_grace_time=60,
        )

        # Job 3 — Daily Brief at HH:MM UTC
        scheduler.add_job(
            self._job_daily_brief,
            CronTrigger(
                hour=self.brief_hour,
                minute=self.brief_minute,
                timezone="UTC",
            ),
            id="daily_brief",
            name="Daily institutional brief",
            replace_existing=True,
            max_instances=1,
        )

        # Attach APScheduler event listeners for structured logging
        from apscheduler.events import (
            EVENT_JOB_ERROR,
            EVENT_JOB_EXECUTED,
            EVENT_JOB_MISSED,
        )

        scheduler.add_listener(self._on_job_executed, EVENT_JOB_EXECUTED)
        scheduler.add_listener(self._on_job_error, EVENT_JOB_ERROR)
        scheduler.add_listener(self._on_job_missed, EVENT_JOB_MISSED)

        self._scheduler = scheduler
        logger.info(
            "CryptoScheduler built: symbols=%s ingestion=%ds alerts=%ds brief=%02d:%02d UTC",
            self.symbols,
            self.ingestion_interval_s,
            self.alert_interval_s,
            self.brief_hour,
            self.brief_minute,
        )
        return scheduler

    async def start(self) -> None:
        """Start the scheduler (non-blocking).

        Builds the scheduler if not already built.

        Raises:
            RuntimeError: If the scheduler is already running.
        """
        if self._scheduler is None:
            self.build()
        if self._scheduler.running:
            raise RuntimeError("CryptoScheduler is already running")
        self._scheduler.start()
        logger.info("CryptoScheduler started")

    async def stop(self) -> None:
        """Gracefully stop the scheduler.

        No-op if the scheduler was never started.  Sets ``self._scheduler``
        to ``None`` after shutdown so the :attr:`running` property returns
        ``False`` immediately (APScheduler's ``running`` flag may not update
        synchronously when ``wait=False``).
        """
        if self._scheduler is not None and self._scheduler.running:
            self._scheduler.shutdown(wait=False)
            self._scheduler = None
            logger.info("CryptoScheduler stopped")

    @property
    def running(self) -> bool:
        """True if the underlying APScheduler is running."""
        return self._scheduler is not None and self._scheduler.running

    def get_job_ids(self) -> list[str]:
        """Return the IDs of all registered jobs.

        Returns:
            List of job ID strings.  Empty if :meth:`build` has not been called.
        """
        if self._scheduler is None:
            return []
        return [job.id for job in self._scheduler.get_jobs()]

    # ------------------------------------------------------------------
    # Job wrappers
    # ------------------------------------------------------------------

    async def _job_market_ingestion(self) -> None:
        """APScheduler entry point for the market ingestion job."""
        from orchestration.tasks.ingestion_task import MarketIngestionTask

        task = MarketIngestionTask()
        result = await task.run(self.symbols)
        if not result.success:
            logger.error("market_ingestion job failed: %s", result.errors)

    async def _job_alert_check(self) -> None:
        """APScheduler entry point for the alert check job."""
        from orchestration.tasks.alert_task import AlertCheckTask

        task = AlertCheckTask()
        result = await task.run(self.symbols)
        logger.info(
            "alert_check job: %d alert(s) delivered (%.2fs)",
            result.items_processed,
            result.duration_s,
        )

    async def _job_daily_brief(self) -> None:
        """APScheduler entry point for the daily brief job."""
        from orchestration.tasks.reporting_task import DailyBriefTask

        task = DailyBriefTask()
        result = await task.run(self.symbols)
        if not result.success:
            logger.error("daily_brief job failed: %s", result.errors)

    # ------------------------------------------------------------------
    # APScheduler event listeners
    # ------------------------------------------------------------------

    @staticmethod
    def _on_job_executed(event: Any) -> None:
        logger.debug(
            "Job '%s' executed (retval=%s)",
            event.job_id,
            event.retval,
        )

    @staticmethod
    def _on_job_error(event: Any) -> None:
        logger.error(
            "Job '%s' raised an unhandled exception: %s",
            event.job_id,
            event.exception,
        )

    @staticmethod
    def _on_job_missed(event: Any) -> None:
        logger.warning(
            "Job '%s' missed its scheduled time (scheduled=%s)",
            event.job_id,
            event.scheduled_run_time,
        )


# ---------------------------------------------------------------------------
# TaskScheduler — full 7-job scheduler with named schedule methods
# ---------------------------------------------------------------------------


class TaskScheduler:
    """Full-featured scheduler exposing individual schedule methods.

    Each ``schedule_*`` method adds one job to the underlying APScheduler
    instance.  Call :meth:`start` after registering all desired jobs.

    Args:
        symbols: Coin ticker list passed to every task.
    """

    def __init__(self, symbols: list[str] | None = None) -> None:
        self.symbols: list[str] = [s.upper() for s in (symbols or WATCHED_SYMBOLS)]
        self._scheduler: Any = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _get_scheduler(self) -> Any:
        """Return (or lazily create) the underlying AsyncIOScheduler."""
        if self._scheduler is None:
            try:
                from apscheduler.schedulers.asyncio import AsyncIOScheduler
            except ImportError as exc:
                raise ImportError(
                    "apscheduler not installed — run: pip install apscheduler"
                ) from exc
            self._scheduler = AsyncIOScheduler(timezone="UTC")

            from apscheduler.events import (
                EVENT_JOB_ERROR,
                EVENT_JOB_EXECUTED,
                EVENT_JOB_MISSED,
            )

            self._scheduler.add_listener(CryptoScheduler._on_job_executed, EVENT_JOB_EXECUTED)
            self._scheduler.add_listener(CryptoScheduler._on_job_error, EVENT_JOB_ERROR)
            self._scheduler.add_listener(CryptoScheduler._on_job_missed, EVENT_JOB_MISSED)

        return self._scheduler

    def _add_job(self, job_id: str, fn: Any, trigger: Any, **kwargs: Any) -> None:
        """Add a job, explicitly removing any existing job with the same ID first.

        APScheduler 3.x ``replace_existing`` is unreliable with the default
        MemoryJobStore before the scheduler is started.  Explicit remove+add
        is the safe alternative.
        """
        aps = self._get_scheduler()
        existing = aps.get_job(job_id)
        if existing:
            aps.remove_job(job_id)
        aps.add_job(fn, trigger, id=job_id, **kwargs)

    async def start(self) -> None:
        """Start the scheduler (non-blocking).

        Raises:
            RuntimeError: If the scheduler is already running.
        """
        aps = self._get_scheduler()
        if aps.running:
            raise RuntimeError("TaskScheduler is already running")
        aps.start()
        job_count = len(aps.get_jobs())
        logger.info("TaskScheduler started with %d job(s)", job_count)

    async def stop(self) -> None:
        """Gracefully stop the scheduler.  No-op if never started."""
        if self._scheduler is not None and self._scheduler.running:
            self._scheduler.shutdown(wait=False)
            self._scheduler = None
            logger.info("TaskScheduler stopped")

    @property
    def running(self) -> bool:
        """True if the underlying APScheduler is running."""
        return self._scheduler is not None and self._scheduler.running

    def get_job_ids(self) -> list[str]:
        """Return IDs of all registered jobs.

        Returns:
            Empty list if no jobs have been scheduled yet.
        """
        if self._scheduler is None:
            return []
        return [job.id for job in self._scheduler.get_jobs()]

    # ------------------------------------------------------------------
    # Individual schedule methods
    # ------------------------------------------------------------------

    def schedule_market_ingestion(self, interval_seconds: int = 60) -> None:
        """Schedule the market OHLCV ingestion job.

        Args:
            interval_seconds: Seconds between runs (default 60).
        """
        from apscheduler.triggers.interval import IntervalTrigger

        self._add_job(
            "market_ingestion",
            self._job_market_ingestion,
            IntervalTrigger(seconds=interval_seconds),
            name="Market OHLCV ingestion",
            max_instances=1,
            misfire_grace_time=30,
        )
        logger.debug("TaskScheduler: market_ingestion every %ds", interval_seconds)

    def schedule_onchain_ingestion(self, interval_seconds: int = 300) -> None:
        """Schedule the on-chain / DeFiLlama ingestion job.

        Args:
            interval_seconds: Seconds between runs (default 300 = 5 min).
        """
        from apscheduler.triggers.interval import IntervalTrigger

        self._add_job(
            "onchain_ingestion",
            self._job_onchain_ingestion,
            IntervalTrigger(seconds=interval_seconds),
            name="On-chain DeFi metrics ingestion",
            max_instances=1,
            misfire_grace_time=60,
        )
        logger.debug("TaskScheduler: onchain_ingestion every %ds", interval_seconds)

    def schedule_sentiment_ingestion(self, interval_seconds: int = 600) -> None:
        """Schedule the social sentiment ingestion job.

        Args:
            interval_seconds: Seconds between runs (default 600 = 10 min).
        """
        from apscheduler.triggers.interval import IntervalTrigger

        self._add_job(
            "sentiment_ingestion",
            self._job_sentiment_ingestion,
            IntervalTrigger(seconds=interval_seconds),
            name="Social sentiment ingestion",
            max_instances=1,
            misfire_grace_time=60,
        )
        logger.debug("TaskScheduler: sentiment_ingestion every %ds", interval_seconds)

    def schedule_pipeline_processing(self, interval_seconds: int = 120) -> None:
        """Schedule the signal processing / analysis pipeline job.

        Args:
            interval_seconds: Seconds between runs (default 120 = 2 min).
        """
        from apscheduler.triggers.interval import IntervalTrigger

        self._add_job(
            "pipeline_processing",
            self._job_pipeline_processing,
            IntervalTrigger(seconds=interval_seconds),
            name="Pipeline signal processing",
            max_instances=1,
            misfire_grace_time=60,
        )
        logger.debug("TaskScheduler: pipeline_processing every %ds", interval_seconds)

    def schedule_daily_brief(
        self,
        hour: int = 6,
        minute: int = 30,
        timezone: str = "UTC",
    ) -> None:
        """Schedule the daily brief cron job.

        Args:
            hour: UTC hour (0–23, default 6).
            minute: UTC minute (0–59, default 30).
            timezone: Timezone string (default ``"UTC"``).
        """
        from apscheduler.triggers.cron import CronTrigger

        self._add_job(
            "daily_brief",
            self._job_daily_brief,
            CronTrigger(hour=hour, minute=minute, timezone=timezone),
            name="Daily institutional brief",
            max_instances=1,
        )
        logger.debug("TaskScheduler: daily_brief at %02d:%02d %s", hour, minute, timezone)

    def schedule_alert_evaluation(self, interval_seconds: int = 300) -> None:
        """Schedule the alert evaluation and delivery job.

        Args:
            interval_seconds: Seconds between runs (default 300 = 5 min).
        """
        from apscheduler.triggers.interval import IntervalTrigger

        self._add_job(
            "alert_evaluation",
            self._job_alert_check,
            IntervalTrigger(seconds=interval_seconds),
            name="Alert evaluation + delivery",
            max_instances=1,
            misfire_grace_time=60,
        )
        logger.debug("TaskScheduler: alert_evaluation every %ds", interval_seconds)

    def schedule_health_check(self, interval_seconds: int = 1800) -> None:
        """Schedule the system health check job.

        Args:
            interval_seconds: Seconds between runs (default 1800 = 30 min).
        """
        from apscheduler.triggers.interval import IntervalTrigger

        self._add_job(
            "health_check",
            self._job_health_check,
            IntervalTrigger(seconds=interval_seconds),
            name="System health check",
            max_instances=1,
            misfire_grace_time=120,
        )
        logger.debug("TaskScheduler: health_check every %ds", interval_seconds)

    # ------------------------------------------------------------------
    # Job wrappers
    # ------------------------------------------------------------------

    async def _job_market_ingestion(self) -> None:
        from orchestration.tasks.ingestion_task import MarketIngestionTask

        result = await MarketIngestionTask().run(self.symbols)
        if not result.success:
            logger.error("market_ingestion failed: %s", result.errors)

    async def _job_onchain_ingestion(self) -> None:
        from orchestration.tasks.ingestion_task import OnchainIngestionTask

        result = await OnchainIngestionTask().run(self.symbols)
        if not result.success:
            logger.error("onchain_ingestion failed: %s", result.errors)

    async def _job_sentiment_ingestion(self) -> None:
        from orchestration.tasks.ingestion_task import SentimentIngestionTask

        result = await SentimentIngestionTask().run(self.symbols)
        if not result.success:
            logger.error("sentiment_ingestion failed: %s", result.errors)

    async def _job_pipeline_processing(self) -> None:
        from orchestration.tasks.analysis_task import AnalysisTask

        result = await AnalysisTask().run(self.symbols)
        logger.info(
            "pipeline_processing: %d analyses (%.2fs)",
            result.items_processed,
            result.duration_s,
        )

    async def _job_daily_brief(self) -> None:
        from orchestration.tasks.reporting_task import DailyBriefTask

        result = await DailyBriefTask().run(self.symbols)
        if not result.success:
            logger.error("daily_brief failed: %s", result.errors)

    async def _job_alert_check(self) -> None:
        from orchestration.tasks.alert_task import AlertCheckTask

        result = await AlertCheckTask().run(self.symbols)
        logger.info(
            "alert_evaluation: %d delivered (%.2fs)",
            result.items_processed,
            result.duration_s,
        )

    async def _job_health_check(self) -> None:
        from orchestration.health import HealthChecker

        checker = HealthChecker()
        status = await checker.check_all()
        if not status["healthy"]:
            degraded = [c["service"] for c in status["checks"] if not c["healthy"]]
            logger.warning("health_check: degraded services — %s", degraded)
        else:
            logger.info("health_check: all services healthy")
