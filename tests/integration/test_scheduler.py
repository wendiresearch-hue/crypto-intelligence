"""Integration tests for TaskScheduler — 7-job scheduler with named methods."""

from __future__ import annotations

import pytest

from orchestration.scheduler import TaskScheduler, WATCHED_SYMBOLS


class TestTaskSchedulerInit:
    def test_default_symbols(self):
        s = TaskScheduler()
        assert s.symbols == [sym.upper() for sym in WATCHED_SYMBOLS]

    def test_custom_symbols_uppercased(self):
        s = TaskScheduler(symbols=["btc", "eth"])
        assert s.symbols == ["BTC", "ETH"]

    def test_not_running_before_start(self):
        s = TaskScheduler()
        assert s.running is False

    def test_get_job_ids_empty_before_schedule(self):
        s = TaskScheduler()
        assert s.get_job_ids() == []


class TestTaskSchedulerScheduleMethods:
    def _scheduler(self) -> TaskScheduler:
        return TaskScheduler(symbols=["BTC"])

    def test_schedule_market_ingestion_adds_job(self):
        s = self._scheduler()
        s.schedule_market_ingestion(interval_seconds=3600)
        assert "market_ingestion" in s.get_job_ids()

    def test_schedule_onchain_ingestion_adds_job(self):
        s = self._scheduler()
        s.schedule_onchain_ingestion(interval_seconds=3600)
        assert "onchain_ingestion" in s.get_job_ids()

    def test_schedule_sentiment_ingestion_adds_job(self):
        s = self._scheduler()
        s.schedule_sentiment_ingestion(interval_seconds=3600)
        assert "sentiment_ingestion" in s.get_job_ids()

    def test_schedule_pipeline_processing_adds_job(self):
        s = self._scheduler()
        s.schedule_pipeline_processing(interval_seconds=3600)
        assert "pipeline_processing" in s.get_job_ids()

    def test_schedule_daily_brief_adds_job(self):
        s = self._scheduler()
        s.schedule_daily_brief(hour=7, minute=0)
        assert "daily_brief" in s.get_job_ids()

    def test_schedule_alert_evaluation_adds_job(self):
        s = self._scheduler()
        s.schedule_alert_evaluation(interval_seconds=3600)
        assert "alert_evaluation" in s.get_job_ids()

    def test_schedule_health_check_adds_job(self):
        s = self._scheduler()
        s.schedule_health_check(interval_seconds=3600)
        assert "health_check" in s.get_job_ids()

    def test_all_seven_jobs_registered(self):
        s = self._scheduler()
        s.schedule_market_ingestion(3600)
        s.schedule_onchain_ingestion(3600)
        s.schedule_sentiment_ingestion(3600)
        s.schedule_pipeline_processing(3600)
        s.schedule_daily_brief()
        s.schedule_alert_evaluation(3600)
        s.schedule_health_check(3600)
        assert len(s.get_job_ids()) == 7

    def test_replace_existing_does_not_duplicate(self):
        s = self._scheduler()
        s.schedule_market_ingestion(3600)
        s.schedule_market_ingestion(7200)  # replace
        ids = s.get_job_ids()
        assert ids.count("market_ingestion") == 1

    def test_daily_brief_is_cron_not_interval(self):
        """Daily brief must use a CronTrigger, not IntervalTrigger."""
        from apscheduler.triggers.cron import CronTrigger

        s = self._scheduler()
        s.schedule_daily_brief(hour=6, minute=30)
        aps = s._get_scheduler()
        job = next(j for j in aps.get_jobs() if j.id == "daily_brief")
        assert isinstance(job.trigger, CronTrigger)


class TestTaskSchedulerLifecycle:
    @pytest.mark.asyncio
    async def test_start_and_stop(self):
        s = TaskScheduler(symbols=["BTC"])
        s.schedule_market_ingestion(3600)
        await s.start()
        assert s.running is True
        await s.stop()
        assert s.running is False

    @pytest.mark.asyncio
    async def test_start_twice_raises_runtime_error(self):
        s = TaskScheduler(symbols=["BTC"])
        s.schedule_market_ingestion(3600)
        await s.start()
        try:
            with pytest.raises(RuntimeError, match="already running"):
                await s.start()
        finally:
            await s.stop()

    @pytest.mark.asyncio
    async def test_stop_without_start_is_safe(self):
        s = TaskScheduler()
        await s.stop()  # must not raise

    @pytest.mark.asyncio
    async def test_running_false_after_stop(self):
        s = TaskScheduler(symbols=["BTC"])
        s.schedule_market_ingestion(3600)
        await s.start()
        await s.stop()
        assert s.running is False
