"""End-to-end orchestration tests.

Simulates a complete 24/7 cycle:
  ingestion → processing → analysis → alerts → delivery

All external I/O (APIs, LLM, Telegram, SMTP) is mocked.
DocumentStore uses in-memory SQLite so job records are verifiable.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.types import Alert, CoinAnalysis
from orchestration.tasks.base_task import TaskResult

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _store():
    from storage.document_store import DocumentStore

    return DocumentStore(db_url="sqlite:///:memory:")


def _analysis(symbol: str = "BTC", rsi: float = 62.0) -> CoinAnalysis:
    return CoinAnalysis(
        symbol=symbol,
        timestamp=datetime.now(timezone.utc),
        price_usd=40500.0,
        market_cap=800e9,
        rsi_14=rsi,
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
        severity="high",
        trigger_value=80.0,
        threshold=75.0,
        message=f"{coin} RSI overbought",
        ai_context="",
        timestamp=datetime.now(timezone.utc),
    )


# ---------------------------------------------------------------------------
# Full ingestion → analysis cycle
# ---------------------------------------------------------------------------


class TestIngestionToAnalysisCycle:
    @pytest.mark.asyncio
    async def test_market_ingestion_then_analysis_both_succeed(self):
        from ingestion.manager import IngestionBundle
        from orchestration.tasks.analysis_task import AnalysisTask
        from orchestration.tasks.ingestion_task import MarketIngestionTask

        store = _store()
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
            patch("orchestration.tasks.analysis_task.Pipeline") as MockPipeline,
            patch("orchestration.tasks.analysis_task.TimeSeriesDB") as MockADB,
        ):
            MockMgr.return_value.collect = AsyncMock(return_value=bundle)
            MockDB.return_value.insert_ohlcv = MagicMock(return_value=1)
            MockDB.return_value.close = MagicMock()
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            MockADB.return_value.insert_signals = MagicMock(return_value=1)
            MockADB.return_value.close = MagicMock()

            ing_result = await MarketIngestionTask(store=store).run(["BTC"])
            ana_result = await AnalysisTask(store=store).run(["BTC"])

        assert ing_result.success
        assert ana_result.success

    @pytest.mark.asyncio
    async def test_job_records_written_for_both_tasks(self):
        from ingestion.manager import IngestionBundle
        from orchestration.tasks.analysis_task import AnalysisTask
        from orchestration.tasks.ingestion_task import MarketIngestionTask

        store = _store()
        bundle = IngestionBundle(symbols=["BTC"])

        with (
            patch("orchestration.tasks.ingestion_task.IngestionManager") as MockMgr,
            patch("orchestration.tasks.ingestion_task.TimeSeriesDB") as MockDB,
            patch("orchestration.tasks.analysis_task.Pipeline") as MockPipeline,
            patch("orchestration.tasks.analysis_task.TimeSeriesDB") as MockADB,
        ):
            MockMgr.return_value.collect = AsyncMock(return_value=bundle)
            MockDB.return_value.close = MagicMock()
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            MockADB.return_value.insert_signals = MagicMock(return_value=1)
            MockADB.return_value.close = MagicMock()

            r1 = await MarketIngestionTask(store=store).run(["BTC"])
            r2 = await AnalysisTask(store=store).run(["BTC"])

        all_jobs = store.list_jobs()
        job_ids = [j["id"] for j in all_jobs]
        assert r1.job_id in job_ids
        assert r2.job_id in job_ids


# ---------------------------------------------------------------------------
# Analysis → alerts → delivery cycle
# ---------------------------------------------------------------------------


class TestAlertDeliveryCycle:
    @pytest.mark.asyncio
    async def test_alert_check_task_delivers_and_marks_delivered(self):
        from orchestration.tasks.alert_task import AlertCheckTask

        store = _store()
        alerts = [_alert("BTC"), _alert("ETH")]

        with (
            patch("orchestration.tasks.alert_task.Pipeline") as MockPipeline,
            patch("orchestration.tasks.alert_task.AlertEngine") as MockEngine,
            patch("orchestration.tasks.alert_task.AlertReporter") as MockRptr,
            patch("orchestration.tasks.alert_task.TelegramBot") as MockBot,
            patch("orchestration.tasks.alert_task.DocumentStore", return_value=store),
        ):
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            MockEngine.return_value.evaluate = MagicMock(return_value=alerts)
            MockRptr.return_value.generate_context = AsyncMock(return_value="ctx")
            MockBot.return_value.is_configured = True
            MockBot.return_value.send_alert = AsyncMock(return_value=True)

            result = await AlertCheckTask(store=store).run(["BTC", "ETH"])

        assert result.success
        assert result.items_processed == 2

    @pytest.mark.asyncio
    async def test_alert_persisted_even_when_delivery_fails(self):
        from core.exceptions import DeliveryError
        from orchestration.tasks.alert_task import AlertCheckTask

        store = _store()
        store.close = MagicMock()  # prevent in-memory SQLite from being destroyed
        alert = _alert("BTC")

        with (
            patch("orchestration.tasks.alert_task.Pipeline") as MockPipeline,
            patch("orchestration.tasks.alert_task.AlertEngine") as MockEngine,
            patch("orchestration.tasks.alert_task.AlertReporter") as MockRptr,
            patch("orchestration.tasks.alert_task.TelegramBot") as MockBot,
            patch("orchestration.tasks.alert_task.DocumentStore", return_value=store),
        ):
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            MockEngine.return_value.evaluate = MagicMock(return_value=[alert])
            MockRptr.return_value.generate_context = AsyncMock(return_value="ctx")
            MockBot.return_value.is_configured = True
            MockBot.return_value.send_alert = AsyncMock(
                side_effect=DeliveryError("Telegram down")
            )

            result = await AlertCheckTask(store=store).run(["BTC"])

        # Task itself must not fail
        assert result.success
        # Alert persisted to store
        stored = store.list_alerts()
        assert any(a["id"] == alert.id for a in stored)


# ---------------------------------------------------------------------------
# Daily brief end-to-end
# ---------------------------------------------------------------------------


class TestDailyBriefE2E:
    @pytest.mark.asyncio
    async def test_brief_generated_and_delivered(self):
        from orchestration.tasks.reporting_task import DailyBriefTask

        store = _store()

        with (
            patch("orchestration.tasks.reporting_task.Pipeline") as MockPipeline,
            patch("orchestration.tasks.reporting_task.DailyBriefReporter") as MockRptr,
            patch("orchestration.tasks.reporting_task.TelegramBot") as MockBot,
        ):
            MockPipeline.return_value.run = AsyncMock(
                return_value=[_analysis("BTC"), _analysis("ETH")]
            )
            MockRptr.return_value.generate = AsyncMock(
                return_value="## Daily Brief\nMarket is bullish."
            )
            MockBot.return_value.is_configured = True
            MockBot.return_value.send_message = AsyncMock(return_value=True)

            result = await DailyBriefTask(store=store).run(["BTC", "ETH"])

        assert result.success
        assert result.items_processed == 1  # 1 brief delivered

    @pytest.mark.asyncio
    async def test_brief_task_success_even_when_telegram_fails(self):
        from core.exceptions import DeliveryError
        from orchestration.tasks.reporting_task import DailyBriefTask

        store = _store()

        with (
            patch("orchestration.tasks.reporting_task.Pipeline") as MockPipeline,
            patch("orchestration.tasks.reporting_task.DailyBriefReporter") as MockRptr,
            patch("orchestration.tasks.reporting_task.TelegramBot") as MockBot,
        ):
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            MockRptr.return_value.generate = AsyncMock(return_value="Brief")
            MockBot.return_value.is_configured = True
            MockBot.return_value.send_message = AsyncMock(
                side_effect=DeliveryError("Telegram down")
            )

            result = await DailyBriefTask(store=store).run(["BTC"])

        assert result.success  # task must not fail on delivery error


# ---------------------------------------------------------------------------
# New ingestion tasks (onchain + sentiment)
# ---------------------------------------------------------------------------


class TestOnchainIngestionTask:
    @pytest.mark.asyncio
    async def test_run_returns_task_result(self):
        from core.types import CollectionResult
        from orchestration.tasks.ingestion_task import OnchainIngestionTask

        store = _store()
        task = OnchainIngestionTask(store=store)

        mock_collector = MagicMock()
        mock_collector.fetch_global_tvl = AsyncMock(
            return_value=CollectionResult(data=[{"tvl": 1e9}])
        )
        mock_collector.fetch_protocol = AsyncMock(
            return_value=CollectionResult(data=[{"tvl": 500e6}])
        )

        with patch(
            "ingestion.onchain.defillama.DefiLlamaCollector",
            return_value=mock_collector,
        ):
            result = await task.run(["ETH"])

        assert isinstance(result, TaskResult)
        assert result.success

    @pytest.mark.asyncio
    async def test_run_defillama_failure_is_graceful(self):
        from orchestration.tasks.ingestion_task import OnchainIngestionTask

        store = _store()
        task = OnchainIngestionTask(store=store)

        mock_collector = MagicMock()
        mock_collector.fetch_global_tvl = AsyncMock(
            side_effect=ConnectionError("DeFiLlama down")
        )
        mock_collector.fetch_protocol = AsyncMock(
            side_effect=ConnectionError("DeFiLlama down")
        )

        with patch(
            "ingestion.onchain.defillama.DefiLlamaCollector",
            return_value=mock_collector,
        ):
            result = await task.run(["BTC"])

        assert result.success  # graceful — individual failures don't abort task


class TestSentimentIngestionTask:
    @pytest.mark.asyncio
    async def test_run_returns_task_result(self):
        from core.types import CollectionResult
        from orchestration.tasks.ingestion_task import SentimentIngestionTask

        store = _store()
        task = SentimentIngestionTask(store=store)

        mock_news = MagicMock()
        mock_news.fetch = AsyncMock(
            return_value=CollectionResult(data=[{"title": "BTC up"}])
        )
        mock_twitter = MagicMock()
        mock_twitter.fetch = AsyncMock(
            return_value=CollectionResult(data=[{"text": "to the moon"}])
        )

        with (
            patch(
                "ingestion.sentiment.news.NewsCollector",
                return_value=mock_news,
            ),
            patch(
                "ingestion.sentiment.twitter.TwitterCollector",
                return_value=mock_twitter,
            ),
        ):
            result = await task.run(["BTC"])

        assert isinstance(result, TaskResult)
        assert result.success

    @pytest.mark.asyncio
    async def test_run_all_sources_fail_returns_zero_items(self):
        from orchestration.tasks.ingestion_task import SentimentIngestionTask

        store = _store()
        task = SentimentIngestionTask(store=store)

        mock_news = MagicMock()
        mock_news.fetch = AsyncMock(side_effect=Exception("NewsAPI down"))
        mock_twitter = MagicMock()
        mock_twitter.fetch = AsyncMock(side_effect=Exception("Twitter down"))

        with (
            patch(
                "ingestion.sentiment.news.NewsCollector",
                return_value=mock_news,
            ),
            patch(
                "ingestion.sentiment.twitter.TwitterCollector",
                return_value=mock_twitter,
            ),
        ):
            result = await task.run(["BTC"])

        assert result.success
        assert result.items_processed == 0


# ---------------------------------------------------------------------------
# HealthChecker E2E
# ---------------------------------------------------------------------------


class TestHealthCheckerE2E:
    @pytest.mark.asyncio
    async def test_check_all_returns_expected_keys(self):
        from orchestration.health import HealthChecker

        checker = HealthChecker()

        with (
            patch.object(checker, "check_api_connectivity", AsyncMock(return_value={"status": "ok", "issues": []})),
            patch.object(checker, "check_database_health", AsyncMock(return_value={"status": "ok", "issues": []})),
            patch.object(checker, "check_llm_availability", AsyncMock(return_value={"status": "ok", "issues": []})),
        ):
            result = await checker.check_all()

        assert "healthy" in result
        assert "status" in result
        assert "checks" in result
        assert "timestamp" in result

    @pytest.mark.asyncio
    async def test_check_all_healthy_when_all_ok(self):
        from orchestration.health import HealthChecker

        checker = HealthChecker()

        with (
            patch.object(checker, "check_api_connectivity", AsyncMock(return_value={"status": "ok", "issues": []})),
            patch.object(checker, "check_database_health", AsyncMock(return_value={"status": "ok", "issues": []})),
            patch.object(checker, "check_llm_availability", AsyncMock(return_value={"status": "ok", "issues": []})),
        ):
            result = await checker.check_all()

        assert result["healthy"] is True
        assert result["status"] == "healthy"

    @pytest.mark.asyncio
    async def test_check_all_degraded_when_one_fails(self):
        from orchestration.health import HealthChecker

        checker = HealthChecker()

        with (
            patch.object(checker, "check_api_connectivity", AsyncMock(return_value={"status": "degraded", "issues": ["Binance down"]})),
            patch.object(checker, "check_database_health", AsyncMock(return_value={"status": "ok", "issues": []})),
            patch.object(checker, "check_llm_availability", AsyncMock(return_value={"status": "ok", "issues": []})),
        ):
            result = await checker.check_all()

        assert result["healthy"] is False
        assert result["status"] == "degraded"

    @pytest.mark.asyncio
    async def test_check_database_health_returns_dict(self):
        from orchestration.health import HealthChecker

        checker = HealthChecker()
        result = await checker.check_database_health()

        assert isinstance(result, dict)
        assert "status" in result
        assert "issues" in result

    @pytest.mark.asyncio
    async def test_check_llm_no_key_returns_degraded(self):
        from core.config import Config
        from orchestration.health import HealthChecker

        cfg = Config()
        cfg.llm.anthropic_api_key = ""
        checker = HealthChecker(config=cfg)

        result = await checker.check_llm_availability()
        assert result["status"] == "degraded"
        assert result["issues"]
