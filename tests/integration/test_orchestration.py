"""Integration tests for Phase 5B — Orchestration Layer.

All external calls (pipeline, ingestion, LLM, Telegram) are mocked.
DocumentStore uses an in-memory SQLite database so job records can
be verified without touching the filesystem.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.types import Alert, CoinAnalysis
from orchestration.tasks.base_task import BaseTask, TaskResult

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _docstore():
    """In-memory SQLite DocumentStore."""
    from storage.document_store import DocumentStore

    return DocumentStore(db_url="sqlite:///:memory:")


def _coin_analysis(symbol: str = "BTC", price: float = 40500.0) -> CoinAnalysis:
    return CoinAnalysis(
        symbol=symbol,
        timestamp=datetime.now(timezone.utc),
        price_usd=price,
        market_cap=800e9,
        rsi_14=62.0,
        macd_signal="bullish_cross",
        bb_position=0.7,
        volume_zscore=1.5,
        sentiment_composite=0.4,
    )


def _alert(coin: str = "BTC") -> Alert:
    return Alert(
        id=str(uuid.uuid4()),
        coin=coin,
        alert_type="rsi_overbought",
        severity="medium",
        trigger_value=77.0,
        threshold=75.0,
        message=f"{coin} RSI overbought",
        ai_context="",
        timestamp=datetime.now(timezone.utc),
    )


# ---------------------------------------------------------------------------
# TaskResult dataclass
# ---------------------------------------------------------------------------


class TestTaskResult:
    def test_success_fields(self):
        r = TaskResult(
            success=True,
            job_id="j1",
            task_type="test",
            duration_s=1.5,
            items_processed=10,
        )
        assert r.success is True
        assert r.items_processed == 10
        assert r.errors == []
        assert r.metadata == {}

    def test_failure_fields(self):
        r = TaskResult(
            success=False,
            job_id="j2",
            task_type="test",
            duration_s=0.1,
            errors=["boom"],
        )
        assert r.success is False
        assert "boom" in r.errors

    def test_default_metadata_is_empty_dict(self):
        r = TaskResult(True, "j", "t", 0.0)
        assert isinstance(r.metadata, dict)


# ---------------------------------------------------------------------------
# BaseTask._tracked_run
# ---------------------------------------------------------------------------


class ConcreteTask(BaseTask):
    """Concrete subclass for testing BaseTask directly."""

    async def run(self, *args, **kwargs) -> TaskResult:
        return await self._tracked_run("test_task", self._coro())

    async def _coro(self) -> int:
        return 42


class FailingTask(BaseTask):
    async def run(self, *args, **kwargs) -> TaskResult:
        async def _fail() -> int:
            raise RuntimeError("intentional failure")

        return await self._tracked_run("failing_task", _fail())


class TestBaseTask:
    def test_success_result_success_true(self):
        store = _docstore()
        task = ConcreteTask(store=store)
        import asyncio

        result = asyncio.run(task.run())
        assert result.success is True

    def test_success_result_items_processed(self):
        store = _docstore()
        task = ConcreteTask(store=store)
        import asyncio

        result = asyncio.run(task.run())
        assert result.items_processed == 42

    def test_success_job_recorded_in_store(self):
        store = _docstore()
        task = ConcreteTask(store=store)
        import asyncio

        result = asyncio.run(task.run())
        jobs = store.list_jobs(status="completed")
        assert any(j["id"] == result.job_id for j in jobs)

    def test_failure_result_success_false(self):
        store = _docstore()
        task = FailingTask(store=store)
        import asyncio

        result = asyncio.run(task.run())
        assert result.success is False

    def test_failure_errors_populated(self):
        store = _docstore()
        task = FailingTask(store=store)
        import asyncio

        result = asyncio.run(task.run())
        assert "intentional failure" in result.errors[0]

    def test_failure_job_recorded_as_failed(self):
        store = _docstore()
        task = FailingTask(store=store)
        import asyncio

        result = asyncio.run(task.run())
        failed = store.get_failed_jobs(hours=24)
        assert any(j["id"] == result.job_id for j in failed)

    def test_duration_is_non_negative(self):
        store = _docstore()
        import asyncio

        result = asyncio.run(ConcreteTask(store=store).run())
        assert result.duration_s >= 0.0


# ---------------------------------------------------------------------------
# MarketIngestionTask
# ---------------------------------------------------------------------------


class TestMarketIngestionTask:
    @pytest.mark.asyncio
    async def test_run_success_returns_task_result(self):
        from ingestion.manager import IngestionBundle
        from orchestration.tasks.ingestion_task import MarketIngestionTask

        store = _docstore()
        task = MarketIngestionTask(store=store)
        bundle = IngestionBundle(symbols=["BTC"])
        bundle.ohlcv["BTC"] = [
            {
                "symbol": "BTC",
                "open_time": datetime.now(timezone.utc),
                "open": 40000.0,
                "high": 41000.0,
                "low": 39000.0,
                "close": 40500.0,
                "volume": 1000.0,
                "quote_volume": 40e6,
                "trades": 500,
            }
        ]

        with (
            patch("orchestration.tasks.ingestion_task.IngestionManager") as MockMgr,
            patch("orchestration.tasks.ingestion_task.TimeSeriesDB") as MockDB,
        ):
            MockMgr.return_value.collect = AsyncMock(return_value=bundle)
            MockDB.return_value.insert_ohlcv = MagicMock(return_value=1)
            MockDB.return_value.close = MagicMock()

            result = await task.run(["BTC"])

        assert isinstance(result, TaskResult)
        assert result.success is True

    @pytest.mark.asyncio
    async def test_run_empty_bundle_returns_zero_items(self):
        from ingestion.manager import IngestionBundle
        from orchestration.tasks.ingestion_task import MarketIngestionTask

        store = _docstore()
        task = MarketIngestionTask(store=store)
        bundle = IngestionBundle(symbols=["BTC"])  # no ohlcv data

        with (
            patch("orchestration.tasks.ingestion_task.IngestionManager") as MockMgr,
            patch("orchestration.tasks.ingestion_task.TimeSeriesDB") as MockDB,
        ):
            MockMgr.return_value.collect = AsyncMock(return_value=bundle)
            MockDB.return_value.close = MagicMock()

            result = await task.run(["BTC"])

        assert result.items_processed == 0

    @pytest.mark.asyncio
    async def test_run_failure_records_failed_job(self):
        from orchestration.tasks.ingestion_task import MarketIngestionTask

        store = _docstore()
        task = MarketIngestionTask(store=store)

        with patch("orchestration.tasks.ingestion_task.IngestionManager") as MockMgr:
            MockMgr.return_value.collect = AsyncMock(
                side_effect=ConnectionError("network down")
            )
            result = await task.run(["BTC"])

        assert result.success is False
        assert store.get_failed_jobs(hours=1)


# ---------------------------------------------------------------------------
# AnalysisTask
# ---------------------------------------------------------------------------


class TestAnalysisTask:
    @pytest.mark.asyncio
    async def test_run_success(self):
        from orchestration.tasks.analysis_task import AnalysisTask

        store = _docstore()
        task = AnalysisTask(store=store)
        analyses = [_coin_analysis("BTC"), _coin_analysis("ETH")]

        with (
            patch("orchestration.tasks.analysis_task.Pipeline") as MockPipeline,
            patch("orchestration.tasks.analysis_task.TimeSeriesDB") as MockDB,
        ):
            MockPipeline.return_value.run = AsyncMock(return_value=analyses)
            MockDB.return_value.insert_signals = MagicMock(return_value=2)
            MockDB.return_value.close = MagicMock()

            result = await task.run(["BTC", "ETH"])

        assert result.success is True
        assert result.items_processed == 2

    @pytest.mark.asyncio
    async def test_run_empty_pipeline_result(self):
        from orchestration.tasks.analysis_task import AnalysisTask

        store = _docstore()
        task = AnalysisTask(store=store)

        with patch("orchestration.tasks.analysis_task.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[])
            result = await task.run(["BTC"])

        assert result.items_processed == 0

    @pytest.mark.asyncio
    async def test_run_pipeline_failure_records_job(self):
        from orchestration.tasks.analysis_task import AnalysisTask

        store = _docstore()
        task = AnalysisTask(store=store)

        with patch("orchestration.tasks.analysis_task.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(
                side_effect=RuntimeError("LLM timeout")
            )
            result = await task.run(["BTC"])

        assert result.success is False
        assert store.get_failed_jobs(hours=1)


# ---------------------------------------------------------------------------
# DailyBriefTask
# ---------------------------------------------------------------------------


class TestDailyBriefTask:
    @pytest.mark.asyncio
    async def test_run_delivers_returns_one(self):
        from orchestration.tasks.reporting_task import DailyBriefTask

        store = _docstore()
        task = DailyBriefTask(store=store)

        with (
            patch("orchestration.tasks.reporting_task.Pipeline") as MockPipeline,
            patch("orchestration.tasks.reporting_task.DailyBriefReporter") as MockRptr,
            patch("orchestration.tasks.reporting_task.TelegramBot") as MockBot,
        ):
            MockPipeline.return_value.run = AsyncMock(return_value=[_coin_analysis()])
            MockRptr.return_value.generate = AsyncMock(return_value="Brief text")
            MockBot.return_value.is_configured = True
            MockBot.return_value.send_message = AsyncMock(return_value=True)

            result = await task.run(["BTC"])

        assert result.success is True
        assert result.items_processed == 1

    @pytest.mark.asyncio
    async def test_run_telegram_not_configured_returns_zero(self):
        from orchestration.tasks.reporting_task import DailyBriefTask

        store = _docstore()
        task = DailyBriefTask(store=store)

        with (
            patch("orchestration.tasks.reporting_task.Pipeline") as MockPipeline,
            patch("orchestration.tasks.reporting_task.DailyBriefReporter") as MockRptr,
            patch("orchestration.tasks.reporting_task.TelegramBot") as MockBot,
        ):
            MockPipeline.return_value.run = AsyncMock(return_value=[])
            MockRptr.return_value.generate = AsyncMock(return_value="Brief text")
            MockBot.return_value.is_configured = False

            result = await task.run(["BTC"])

        assert result.success is True
        assert result.items_processed == 0

    @pytest.mark.asyncio
    async def test_telegram_failure_does_not_fail_task(self):
        from core.exceptions import DeliveryError
        from orchestration.tasks.reporting_task import DailyBriefTask

        store = _docstore()
        task = DailyBriefTask(store=store)

        with (
            patch("orchestration.tasks.reporting_task.Pipeline") as MockPipeline,
            patch("orchestration.tasks.reporting_task.DailyBriefReporter") as MockRptr,
            patch("orchestration.tasks.reporting_task.TelegramBot") as MockBot,
        ):
            MockPipeline.return_value.run = AsyncMock(return_value=[_coin_analysis()])
            MockRptr.return_value.generate = AsyncMock(return_value="Brief")
            MockBot.return_value.is_configured = True
            MockBot.return_value.send_message = AsyncMock(
                side_effect=DeliveryError("Telegram down")
            )

            result = await task.run(["BTC"])

        # Task itself must succeed even if Telegram fails
        assert result.success is True


# ---------------------------------------------------------------------------
# AlertCheckTask
# ---------------------------------------------------------------------------


class TestAlertCheckTask:
    @pytest.mark.asyncio
    async def test_run_no_alerts(self):
        from orchestration.tasks.alert_task import AlertCheckTask

        store = _docstore()
        task = AlertCheckTask(store=store)

        with (
            patch("orchestration.tasks.alert_task.Pipeline") as MockPipeline,
            patch("orchestration.tasks.alert_task.AlertEngine") as MockEngine,
        ):
            MockPipeline.return_value.run = AsyncMock(return_value=[_coin_analysis()])
            MockEngine.return_value.evaluate = MagicMock(return_value=[])

            result = await task.run(["BTC"])

        assert result.success is True
        assert result.items_processed == 0

    @pytest.mark.asyncio
    async def test_run_delivers_alerts(self):
        from orchestration.tasks.alert_task import AlertCheckTask

        store = _docstore()
        task = AlertCheckTask(store=store)
        alerts = [_alert("BTC"), _alert("ETH")]

        with (
            patch("orchestration.tasks.alert_task.Pipeline") as MockPipeline,
            patch("orchestration.tasks.alert_task.AlertEngine") as MockEngine,
            patch("orchestration.tasks.alert_task.AlertReporter") as MockRptr,
            patch("orchestration.tasks.alert_task.TelegramBot") as MockBot,
            patch("orchestration.tasks.alert_task.DocumentStore", return_value=store),
        ):
            MockPipeline.return_value.run = AsyncMock(return_value=[_coin_analysis()])
            MockEngine.return_value.evaluate = MagicMock(return_value=alerts)
            MockRptr.return_value.generate_context = AsyncMock(return_value="ctx")
            MockBot.return_value.is_configured = True
            MockBot.return_value.send_alert = AsyncMock(return_value=True)

            result = await task.run(["BTC", "ETH"])

        assert result.items_processed == 2

    @pytest.mark.asyncio
    async def test_per_alert_delivery_failure_does_not_abort_batch(self):
        from core.exceptions import DeliveryError
        from orchestration.tasks.alert_task import AlertCheckTask

        store = _docstore()
        task = AlertCheckTask(store=store)
        alerts = [_alert("BTC"), _alert("ETH")]

        call_count = 0

        async def _send_alert(alert):
            nonlocal call_count
            call_count += 1
            if alert.coin == "BTC":
                raise DeliveryError("BTC delivery failed")
            return True

        with (
            patch("orchestration.tasks.alert_task.Pipeline") as MockPipeline,
            patch("orchestration.tasks.alert_task.AlertEngine") as MockEngine,
            patch("orchestration.tasks.alert_task.AlertReporter") as MockRptr,
            patch("orchestration.tasks.alert_task.TelegramBot") as MockBot,
            patch("orchestration.tasks.alert_task.DocumentStore", return_value=store),
        ):
            MockPipeline.return_value.run = AsyncMock(return_value=[_coin_analysis()])
            MockEngine.return_value.evaluate = MagicMock(return_value=alerts)
            MockRptr.return_value.generate_context = AsyncMock(return_value="")
            MockBot.return_value.is_configured = True
            MockBot.return_value.send_alert = _send_alert

            result = await task.run(["BTC", "ETH"])

        # ETH delivered even though BTC failed
        assert result.items_processed == 1

    @pytest.mark.asyncio
    async def test_empty_pipeline_result_returns_zero(self):
        from orchestration.tasks.alert_task import AlertCheckTask

        store = _docstore()
        task = AlertCheckTask(store=store)

        with patch("orchestration.tasks.alert_task.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[])
            result = await task.run(["BTC"])

        assert result.items_processed == 0


# ---------------------------------------------------------------------------
# CryptoScheduler
# ---------------------------------------------------------------------------


class TestCryptoScheduler:
    def test_build_returns_scheduler(self):
        from orchestration.scheduler import CryptoScheduler

        scheduler = CryptoScheduler(symbols=["BTC"])
        aps = scheduler.build()
        assert aps is not None

    def test_build_registers_exactly_3_jobs(self):
        from orchestration.scheduler import CryptoScheduler

        scheduler = CryptoScheduler(symbols=["BTC"])
        aps = scheduler.build()
        assert len(aps.get_jobs()) == 3

    def test_job_ids_present(self):
        from orchestration.scheduler import CryptoScheduler

        scheduler = CryptoScheduler()
        scheduler.build()
        ids = scheduler.get_job_ids()
        assert "market_ingestion" in ids
        assert "alert_check" in ids
        assert "daily_brief" in ids

    def test_default_symbols(self):
        from orchestration.scheduler import WATCHED_SYMBOLS, CryptoScheduler

        scheduler = CryptoScheduler()
        assert scheduler.symbols == [s.upper() for s in WATCHED_SYMBOLS]

    def test_custom_symbols(self):
        from orchestration.scheduler import CryptoScheduler

        scheduler = CryptoScheduler(symbols=["BTC", "ETH"])
        assert scheduler.symbols == ["BTC", "ETH"]

    def test_ingestion_interval_configured(self):
        from orchestration.scheduler import CryptoScheduler

        scheduler = CryptoScheduler(ingestion_interval_s=120)
        assert scheduler.ingestion_interval_s == 120

    def test_alert_interval_configured(self):
        from orchestration.scheduler import CryptoScheduler

        scheduler = CryptoScheduler(alert_interval_s=600)
        assert scheduler.alert_interval_s == 600

    def test_brief_cron_configured(self):
        from orchestration.scheduler import CryptoScheduler

        scheduler = CryptoScheduler(brief_hour=7, brief_minute=30)
        assert scheduler.brief_hour == 7
        assert scheduler.brief_minute == 30

    def test_running_false_before_start(self):
        from orchestration.scheduler import CryptoScheduler

        scheduler = CryptoScheduler()
        assert scheduler.running is False

    def test_get_job_ids_empty_before_build(self):
        from orchestration.scheduler import CryptoScheduler

        scheduler = CryptoScheduler()
        assert scheduler.get_job_ids() == []

    @pytest.mark.asyncio
    async def test_start_and_stop(self):
        from orchestration.scheduler import CryptoScheduler

        scheduler = CryptoScheduler(
            symbols=["BTC"],
            ingestion_interval_s=3600,
            alert_interval_s=3600,
        )
        await scheduler.start()
        assert scheduler.running is True
        await scheduler.stop()
        assert scheduler.running is False

    @pytest.mark.asyncio
    async def test_start_twice_raises(self):
        from orchestration.scheduler import CryptoScheduler

        scheduler = CryptoScheduler(
            symbols=["BTC"],
            ingestion_interval_s=3600,
            alert_interval_s=3600,
        )
        await scheduler.start()
        try:
            with pytest.raises(RuntimeError, match="already running"):
                await scheduler.start()
        finally:
            await scheduler.stop()

    @pytest.mark.asyncio
    async def test_stop_without_start_is_safe(self):
        from orchestration.scheduler import CryptoScheduler

        scheduler = CryptoScheduler()
        await scheduler.stop()  # should not raise


# ---------------------------------------------------------------------------
# Health checks
# ---------------------------------------------------------------------------


class TestHealthChecks:
    @pytest.mark.asyncio
    async def test_check_storage_returns_list(self):
        from orchestration.health import check_storage

        results = await check_storage()
        assert isinstance(results, list)
        assert all(hasattr(r, "service") for r in results)

    @pytest.mark.asyncio
    async def test_check_all_returns_dict_with_healthy_key(self):
        from orchestration.health import check_all

        result = await check_all()
        assert "healthy" in result
        assert "checks" in result
        assert isinstance(result["healthy"], bool)

    @pytest.mark.asyncio
    async def test_check_all_checks_is_list(self):
        from orchestration.health import check_all

        result = await check_all()
        assert isinstance(result["checks"], list)

    @pytest.mark.asyncio
    async def test_duckdb_check_passes(self):
        from orchestration.health import check_storage

        results = await check_storage()
        duckdb = next((r for r in results if r.service == "duckdb"), None)
        assert duckdb is not None
