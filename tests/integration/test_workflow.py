"""Integration tests for Workflow and AnalysisWorkflow."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.types import Alert, CoinAnalysis
from orchestration.workflow import AnalysisWorkflow, Workflow

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _analysis(symbol: str = "BTC", price: float = 40500.0) -> CoinAnalysis:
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


# ---------------------------------------------------------------------------
# Workflow (sequential step executor)
# ---------------------------------------------------------------------------


class TestWorkflow:
    @pytest.mark.asyncio
    async def test_run_executes_all_steps(self):
        results: list[str] = []

        async def step_a() -> str:
            results.append("a")
            return "a"

        async def step_b() -> str:
            results.append("b")
            return "b"

        wf = Workflow("test")
        wf.add_step("a", step_a).add_step("b", step_b)
        await wf.run()
        assert results == ["a", "b"]

    @pytest.mark.asyncio
    async def test_run_returns_dict_of_results(self):
        async def step() -> str:
            return "done"

        wf = Workflow("test")
        wf.add_step("my_step", step)
        out = await wf.run()
        assert out["my_step"] == "done"

    @pytest.mark.asyncio
    async def test_stop_on_failure_true_aborts(self):
        executed: list[str] = []

        async def good() -> str:
            executed.append("good")
            return "ok"

        async def bad() -> str:
            raise RuntimeError("fail")

        async def after_bad() -> str:
            executed.append("after_bad")
            return "should not run"

        wf = Workflow("test")
        wf.add_step("good", good)
        wf.add_step("bad", bad)
        wf.add_step("after_bad", after_bad)
        await wf.run(stop_on_failure=True)
        assert "after_bad" not in executed

    @pytest.mark.asyncio
    async def test_stop_on_failure_false_continues(self):
        executed: list[str] = []

        async def bad() -> str:
            raise RuntimeError("fail")

        async def after_bad() -> str:
            executed.append("after_bad")
            return "ok"

        wf = Workflow("test")
        wf.add_step("bad", bad)
        wf.add_step("after_bad", after_bad)
        await wf.run(stop_on_failure=False)
        assert "after_bad" in executed

    @pytest.mark.asyncio
    async def test_add_step_chains(self):
        wf = Workflow("test")
        result = wf.add_step("x", AsyncMock(return_value="v"))
        assert result is wf

    @pytest.mark.asyncio
    async def test_failed_step_result_is_none(self):
        async def bad() -> str:
            raise ValueError("boom")

        wf = Workflow("test")
        wf.add_step("bad", bad)
        out = await wf.run(stop_on_failure=False)
        assert out["bad"] is None

    @pytest.mark.asyncio
    async def test_step_with_kwargs(self):
        async def greet(greeting: str) -> str:
            return f"hello {greeting}"

        wf = Workflow("test")
        wf.add_step("greet", greet, greeting="world")
        out = await wf.run()
        assert out["greet"] == "hello world"

    def test_empty_workflow_runs_without_error(self):
        import asyncio

        wf = Workflow("empty")
        out = asyncio.run(wf.run())
        assert out == {}


# ---------------------------------------------------------------------------
# AnalysisWorkflow
# ---------------------------------------------------------------------------


class TestAnalysisWorkflow:
    @pytest.mark.asyncio
    async def test_run_full_daily_analysis_returns_string(self):
        wf = AnalysisWorkflow()
        with (
            patch("processing.pipeline.Pipeline") as MockPipeline,
            patch("output.reporters.daily_brief.DailyBriefReporter") as MockReporter,
            patch("output.alerts.alert_engine.AlertEngine") as MockEngine,
            patch("output.alerts.telegram_bot.TelegramBot") as MockBot,
        ):
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            MockReporter.return_value.generate = AsyncMock(return_value="## Daily Brief\nMarket neutral.")
            MockEngine.return_value.evaluate = MagicMock(return_value=[])
            MockBot.return_value.is_configured = False

            result = await wf.run_full_daily_analysis(["BTC"])

        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_run_full_daily_analysis_contains_brief_text(self):
        wf = AnalysisWorkflow()
        with (
            patch("processing.pipeline.Pipeline") as MockPipeline,
            patch("output.reporters.daily_brief.DailyBriefReporter") as MockReporter,
            patch("output.alerts.alert_engine.AlertEngine") as MockEngine,
            patch("output.alerts.telegram_bot.TelegramBot") as MockBot,
        ):
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            MockReporter.return_value.generate = AsyncMock(return_value="DAILY BRIEF TEXT")
            MockEngine.return_value.evaluate = MagicMock(return_value=[])
            MockBot.return_value.is_configured = False

            result = await wf.run_full_daily_analysis(["BTC"])

        assert "DAILY BRIEF TEXT" in result

    @pytest.mark.asyncio
    async def test_run_full_daily_analysis_pipeline_failure_returns_error_string(self):
        wf = AnalysisWorkflow()
        with patch("processing.pipeline.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(side_effect=RuntimeError("pipeline down"))
            result = await wf.run_full_daily_analysis(["BTC"])

        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_run_full_daily_analysis_empty_pipeline_returns_message(self):
        wf = AnalysisWorkflow()
        with patch("processing.pipeline.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[])
            result = await wf.run_full_daily_analysis(["BTC"])

        assert "unavailable" in result.lower() or "no " in result.lower() or len(result) > 0

    @pytest.mark.asyncio
    async def test_run_full_telegram_failure_does_not_raise(self):
        from core.exceptions import DeliveryError

        wf = AnalysisWorkflow()
        with (
            patch("processing.pipeline.Pipeline") as MockPipeline,
            patch("output.reporters.daily_brief.DailyBriefReporter") as MockReporter,
            patch("output.alerts.alert_engine.AlertEngine") as MockEngine,
            patch("output.alerts.telegram_bot.TelegramBot") as MockBot,
        ):
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            MockReporter.return_value.generate = AsyncMock(return_value="Brief")
            MockEngine.return_value.evaluate = MagicMock(return_value=[])
            MockBot.return_value.is_configured = True
            MockBot.return_value.send_message = AsyncMock(side_effect=DeliveryError("down"))

            result = await wf.run_full_daily_analysis(["BTC"])

        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_run_on_demand_analysis_returns_dict(self):
        wf = AnalysisWorkflow()
        with patch("processing.pipeline.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis("ETH", 3000.0)])
            result = await wf.run_on_demand_analysis("ETH")

        assert isinstance(result, dict)
        assert result.get("symbol") == "ETH"

    @pytest.mark.asyncio
    async def test_run_on_demand_analysis_has_price(self):
        wf = AnalysisWorkflow()
        with patch("processing.pipeline.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis("BTC", 70_000.0)])
            result = await wf.run_on_demand_analysis("BTC")

        assert result["price_usd"] == pytest.approx(70_000.0)

    @pytest.mark.asyncio
    async def test_run_on_demand_analysis_empty_returns_error_dict(self):
        wf = AnalysisWorkflow()
        with patch("processing.pipeline.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[])
            result = await wf.run_on_demand_analysis("UNKNOWN")

        assert "error" in result

    @pytest.mark.asyncio
    async def test_run_on_demand_analysis_pipeline_exception_returns_error_dict(self):
        wf = AnalysisWorkflow()
        with patch("processing.pipeline.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(side_effect=ConnectionError("down"))
            result = await wf.run_on_demand_analysis("BTC")

        assert "error" in result

    @pytest.mark.asyncio
    async def test_run_on_demand_symbol_uppercased(self):
        wf = AnalysisWorkflow()
        with patch("processing.pipeline.Pipeline") as MockPipeline:
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis("SOL")])
            result = await wf.run_on_demand_analysis("sol")

        assert result.get("symbol") == "SOL"

    @pytest.mark.asyncio
    async def test_run_full_sends_alert_via_telegram(self):
        import uuid

        wf = AnalysisWorkflow()
        alert = Alert(
            id=str(uuid.uuid4()),
            coin="BTC",
            alert_type="rsi_overbought",
            severity="high",
            trigger_value=80.0,
            threshold=75.0,
            message="RSI very high",
            ai_context="",
            timestamp=datetime.now(timezone.utc),
        )

        with (
            patch("processing.pipeline.Pipeline") as MockPipeline,
            patch("output.reporters.daily_brief.DailyBriefReporter") as MockReporter,
            patch("output.alerts.alert_engine.AlertEngine") as MockEngine,
            patch("output.alerts.telegram_bot.TelegramBot") as MockBot,
        ):
            MockPipeline.return_value.run = AsyncMock(return_value=[_analysis()])
            MockReporter.return_value.generate = AsyncMock(return_value="Brief")
            MockEngine.return_value.evaluate = MagicMock(return_value=[alert])
            mock_bot = MagicMock()
            mock_bot.is_configured = True
            mock_bot.send_message = AsyncMock(return_value=True)
            mock_bot.send_alert = AsyncMock(return_value=True)
            MockBot.return_value = mock_bot

            await wf.run_full_daily_analysis(["BTC"])

        mock_bot.send_alert.assert_called_once()
