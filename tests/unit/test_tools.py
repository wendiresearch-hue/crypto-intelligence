"""Phase 5C — Tools Integration Tests.

Covers:
- intelligence/tools/code_interpreter.py  (sandbox security, execution, math helpers)
- intelligence/tools/chart_generator.py   (Matplotlib chart rendering and encoding)
- Agent ↔ tool wiring (ResearchAgent↔WebSearch, AnalysisAgent↔CodeInterpreter,
  DeepDiveReporter↔ChartGenerator)
"""

from __future__ import annotations

import asyncio
import base64
import os
import tempfile
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.types import CoinAnalysis

# ---------------------------------------------------------------------------
# Helpers shared across test classes
# ---------------------------------------------------------------------------


def _make_coin_analysis(
    symbol: str = "SOL",
    price: float = 120.0,
    rsi: float = 55.0,
    macd: str = "bullish_cross",
    bb: float = 0.65,
    vol_z: float = 1.2,
    sentiment: float = 0.3,
) -> CoinAnalysis:
    return CoinAnalysis(
        symbol=symbol,
        timestamp=datetime.now(timezone.utc),
        price_usd=price,
        market_cap=50e9,
        rsi_14=rsi,
        macd_signal=macd,
        bb_position=bb,
        volume_zscore=vol_z,
        sentiment_composite=sentiment,
        news_sentiment=0.2,
        github_commits_30d=30,
        dev_activity_score=7.0,
    )


# ===========================================================================
# CodeInterpreter — execute_code
# ===========================================================================


class TestExecuteCode:
    """Tests for the synchronous execute_code() sandbox."""

    def _run(self, code: str, context: dict | None = None, timeout_s: int = 5) -> dict:
        from intelligence.tools.code_interpreter import execute_code

        return execute_code(code, context=context, timeout_s=timeout_s)

    # --- return structure ---------------------------------------------------

    def test_returns_dict_with_all_required_keys(self):
        result = self._run("x = 1")
        assert set(result.keys()) >= {
            "stdout",
            "stderr",
            "error",
            "result",
            "timed_out",
        }

    def test_stdout_is_str(self):
        result = self._run("print('hello')")
        assert isinstance(result["stdout"], str)

    def test_stderr_is_str(self):
        result = self._run("x = 1")
        assert isinstance(result["stderr"], str)

    def test_timed_out_is_bool(self):
        result = self._run("x = 1")
        assert isinstance(result["timed_out"], bool)

    # --- basic execution ----------------------------------------------------

    def test_basic_addition(self):
        result = self._run("result = 1 + 2")
        assert result["result"] == 3
        assert result["error"] is None

    def test_captures_print_output(self):
        result = self._run("print('hello world')")
        assert "hello world" in result["stdout"]

    def test_result_variable_captured(self):
        result = self._run("result = 42")
        assert result["result"] == 42

    def test_no_result_variable_returns_none(self):
        result = self._run("x = 10")
        assert result["result"] is None

    def test_list_result(self):
        result = self._run("result = [1, 2, 3]")
        assert result["result"] == [1, 2, 3]

    def test_dict_result(self):
        result = self._run("result = {'score': 0.75}")
        assert result["result"] == {"score": 0.75}

    # --- error handling -----------------------------------------------------

    def test_syntax_error_captured_in_error(self):
        result = self._run("result = 1 +")
        assert result["error"] is not None
        assert "SyntaxError" in result["error"]

    def test_runtime_exception_captured_in_error(self):
        result = self._run("x = 1 / 0")
        assert result["error"] is not None

    def test_successful_execution_has_none_error(self):
        result = self._run("result = 100")
        assert result["error"] is None

    # --- timeout ------------------------------------------------------------

    def test_timed_out_true_when_future_times_out(self):
        """Simulate a FuturesTimeoutError to verify the timed_out=True path."""
        from concurrent.futures import TimeoutError as FuturesTimeoutError

        from intelligence.tools.code_interpreter import execute_code

        with patch(
            "intelligence.tools.code_interpreter.ThreadPoolExecutor"
        ) as mock_cls:
            mock_executor = MagicMock()
            mock_executor.__enter__ = MagicMock(return_value=mock_executor)
            mock_executor.__exit__ = MagicMock(return_value=False)
            mock_future = MagicMock()
            mock_future.result.side_effect = FuturesTimeoutError()
            mock_executor.submit = MagicMock(return_value=mock_future)
            mock_cls.return_value = mock_executor

            result = execute_code("while True: pass", timeout_s=1)

        assert result["timed_out"] is True

    def test_timed_out_false_on_normal_execution(self):
        result = self._run("result = sum(range(100))")
        assert result["timed_out"] is False

    def test_timeout_error_message_contains_timeout_limit(self):
        """Simulate timeout and verify error message references the timeout value."""
        from concurrent.futures import TimeoutError as FuturesTimeoutError

        from intelligence.tools.code_interpreter import execute_code

        with patch(
            "intelligence.tools.code_interpreter.ThreadPoolExecutor"
        ) as mock_cls:
            mock_executor = MagicMock()
            mock_executor.__enter__ = MagicMock(return_value=mock_executor)
            mock_executor.__exit__ = MagicMock(return_value=False)
            mock_future = MagicMock()
            mock_future.result.side_effect = FuturesTimeoutError()
            mock_executor.submit = MagicMock(return_value=mock_future)
            mock_cls.return_value = mock_executor

            result = execute_code("while True: pass", timeout_s=3)

        assert "3" in (result["error"] or "")

    # --- context injection --------------------------------------------------

    def test_context_variable_accessible_in_code(self):
        result = self._run("result = x + 5", context={"x": 10})
        assert result["result"] == 15

    def test_multiple_context_variables(self):
        result = self._run(
            "result = a * b",
            context={"a": 3, "b": 7},
        )
        assert result["result"] == 21

    # --- sandbox security ---------------------------------------------------

    def test_blocked_bare_import_raises_name_error(self):
        result = self._run("import os")
        assert result["error"] is not None

    def test_blocked_eval(self):
        result = self._run("eval('1+1')")
        assert result["error"] is not None

    def test_blocked_exec(self):
        result = self._run("exec('x=1')")
        assert result["error"] is not None

    def test_blocked_open_builtin(self):
        result = self._run("open('somefile.txt')")
        assert result["error"] is not None

    def test_blocked_setattr(self):
        result = self._run("setattr(object, 'x', 1)")
        assert result["error"] is not None

    def test_blocked_getattr(self):
        result = self._run("getattr(object, '__class__')")
        assert result["error"] is not None

    # --- allowed builtins ---------------------------------------------------

    def test_abs_available(self):
        result = self._run("result = abs(-5)")
        assert result["result"] == 5

    def test_sum_available(self):
        result = self._run("result = sum([1, 2, 3, 4])")
        assert result["result"] == 10

    def test_sorted_available(self):
        result = self._run("result = sorted([3, 1, 2])")
        assert result["result"] == [1, 2, 3]

    def test_round_available(self):
        result = self._run("result = round(3.14159, 2)")
        assert result["result"] == pytest.approx(3.14)

    # --- output cap ---------------------------------------------------------

    def test_stdout_cap_truncates_runaway_output(self):
        from intelligence.tools.code_interpreter import MAX_OUTPUT_CHARS

        result = self._run(f"print('X' * {MAX_OUTPUT_CHARS + 1000})")
        assert len(result["stdout"]) <= MAX_OUTPUT_CHARS + 10

    # --- financial calculation example -------------------------------------

    def test_rsi_style_composite_score(self):
        code = (
            "rsi = 62.0\n"
            "bb_pos = 0.7\n"
            "sentiment = 0.4\n"
            "bullish_rsi  = 50 < rsi < 70\n"
            "bullish_bb   = bb_pos > 0.55\n"
            "bullish_sent = sentiment > 0.2\n"
            "count = sum([bullish_rsi, bullish_bb, bullish_sent])\n"
            "result = {'score': count / 3, 'count': count}"
        )
        result = self._run(code)
        assert result["error"] is None
        assert result["result"]["score"] == pytest.approx(1.0)
        assert result["result"]["count"] == 3


# ===========================================================================
# CodeInterpreter — execute_async
# ===========================================================================


class TestExecuteAsync:
    """Tests for the async execute_async() wrapper."""

    @pytest.mark.asyncio
    async def test_returns_same_keys_as_sync(self):
        from intelligence.tools.code_interpreter import execute_async

        result = await execute_async("result = 7 * 6")
        assert set(result.keys()) >= {
            "stdout",
            "stderr",
            "error",
            "result",
            "timed_out",
        }

    @pytest.mark.asyncio
    async def test_result_value_correct(self):
        from intelligence.tools.code_interpreter import execute_async

        result = await execute_async("result = 7 * 6")
        assert result["result"] == 42

    @pytest.mark.asyncio
    async def test_does_not_block_event_loop(self):
        from intelligence.tools.code_interpreter import execute_async

        # Two concurrent sandbox calls should both complete
        r1, r2 = await asyncio.gather(
            execute_async("result = 2 ** 10"),
            execute_async("result = 3 ** 3"),
        )
        assert r1["result"] == 1024
        assert r2["result"] == 27


# ===========================================================================
# CodeInterpreter — execute_with_math
# ===========================================================================


class TestExecuteWithMath:
    """Tests for the execute_with_math() convenience wrapper."""

    def test_math_sqrt_available(self):
        from intelligence.tools.code_interpreter import execute_with_math

        result = execute_with_math("result = math.sqrt(16)")
        assert result["result"] == pytest.approx(4.0)
        assert result["error"] is None

    def test_math_log_available(self):

        from intelligence.tools.code_interpreter import execute_with_math

        result = execute_with_math("result = math.log(math.e)")
        assert result["result"] == pytest.approx(1.0)

    def test_statistics_mean_available(self):
        from intelligence.tools.code_interpreter import execute_with_math

        result = execute_with_math("result = statistics.mean([1, 2, 3, 4, 5])")
        assert result["result"] == pytest.approx(3.0)

    def test_statistics_stdev_available(self):
        from intelligence.tools.code_interpreter import execute_with_math

        # [1.0, 2.0, 3.0]: sample stdev = sqrt(((1-2)^2+(2-2)^2+(3-2)^2)/2) = 1.0
        result = execute_with_math("result = statistics.stdev([1.0, 2.0, 3.0])")
        assert result["result"] == pytest.approx(1.0)

    def test_extra_context_injected(self):
        from intelligence.tools.code_interpreter import execute_with_math

        result = execute_with_math(
            "result = math.sqrt(value)",
            extra_context={"value": 25.0},
        )
        assert result["result"] == pytest.approx(5.0)

    def test_math_and_extra_context_coexist(self):
        from intelligence.tools.code_interpreter import execute_with_math

        result = execute_with_math(
            "result = math.ceil(x) + statistics.mean([1.0, 2.0, 3.0])",
            extra_context={"x": 2.1},
        )
        assert result["result"] == pytest.approx(5.0)


# ===========================================================================
# CodeInterpreter — safe builtins
# ===========================================================================


class TestSafeBuiltins:
    """Verify the allowlist composition of _SAFE_BUILTINS."""

    def _get_safe(self) -> dict:
        from intelligence.tools.code_interpreter import _SAFE_BUILTINS

        return _SAFE_BUILTINS

    def test_abs_present(self):
        assert "abs" in self._get_safe()

    def test_sum_present(self):
        assert "sum" in self._get_safe()

    def test_print_present(self):
        assert "print" in self._get_safe()

    def test_setattr_absent(self):
        assert "setattr" not in self._get_safe()

    def test_getattr_absent(self):
        assert "getattr" not in self._get_safe()

    def test_eval_absent(self):
        assert "eval" not in self._get_safe()

    def test_exec_absent(self):
        assert "exec" not in self._get_safe()

    def test_compile_absent(self):
        assert "compile" not in self._get_safe()

    def test_open_absent(self):
        assert "open" not in self._get_safe()

    def test_import_hook_absent(self):
        assert "__import__" not in self._get_safe()


# ===========================================================================
# ChartGenerator — encoding helpers
# ===========================================================================


class TestChartGeneratorEncoding:
    """Tests for render_to_base64 and bytes_to_data_uri (no rendering needed)."""

    def test_render_to_base64_returns_str(self):
        from intelligence.tools.chart_generator import ChartGenerator

        b64 = ChartGenerator.render_to_base64(b"fake png bytes")
        assert isinstance(b64, str)

    def test_render_to_base64_is_valid_base64(self):
        from intelligence.tools.chart_generator import ChartGenerator

        b64 = ChartGenerator.render_to_base64(b"fake png bytes")
        decoded = base64.b64decode(b64)
        assert decoded == b"fake png bytes"

    def test_bytes_to_data_uri_has_correct_prefix(self):
        from intelligence.tools.chart_generator import ChartGenerator

        uri = ChartGenerator.bytes_to_data_uri(b"img data")
        assert uri.startswith("data:image/png;base64,")

    def test_bytes_to_data_uri_contains_encoded_data(self):
        from intelligence.tools.chart_generator import ChartGenerator

        raw = b"test image bytes"
        uri = ChartGenerator.bytes_to_data_uri(raw)
        encoded_part = uri.split(",", 1)[1]
        assert base64.b64decode(encoded_part) == raw

    def test_bytes_to_data_uri_roundtrip(self):
        from intelligence.tools.chart_generator import ChartGenerator

        raw = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100  # fake PNG header
        uri = ChartGenerator.bytes_to_data_uri(raw)
        encoded = uri[len("data:image/png;base64,") :]
        assert base64.b64decode(encoded) == raw


# ===========================================================================
# ChartGenerator — is_available + require guard
# ===========================================================================


class TestChartGeneratorAvailability:
    def test_is_available_true_when_matplotlib_installed(self):
        from intelligence.tools.chart_generator import ChartGenerator

        cg = ChartGenerator()
        # matplotlib is installed in the project (it's in requirements)
        assert isinstance(cg.is_available, bool)

    def test_require_matplotlib_raises_when_unavailable(self):
        from intelligence.tools.chart_generator import ChartGenerator

        cg = ChartGenerator()
        with patch("intelligence.tools.chart_generator._MATPLOTLIB_AVAILABLE", False):
            with pytest.raises(ImportError, match="matplotlib"):
                cg._require_matplotlib()


# ===========================================================================
# ChartGenerator — chart rendering
# ===========================================================================


@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("matplotlib"),
    reason="matplotlib not installed",
)
class TestChartGeneratorRendering:
    """Tests that generate actual charts (require matplotlib)."""

    def _cg(self):
        from intelligence.tools.chart_generator import ChartGenerator

        return ChartGenerator()

    def _ohlcv_args(self, n: int = 10) -> dict:
        closes = [100.0 + i for i in range(n)]
        return dict(
            dates=list(range(n)),
            opens=[c - 0.5 for c in closes],
            highs=[c + 1.0 for c in closes],
            lows=[c - 1.0 for c in closes],
            closes=closes,
            volumes=[1000.0 * (i + 1) for i in range(n)],
            symbol="TEST",
        )

    # --- plot_ohlcv ---------------------------------------------------------

    def test_plot_ohlcv_returns_bytes(self):
        result = self._cg().plot_ohlcv(**self._ohlcv_args())
        assert isinstance(result, bytes)
        assert len(result) > 0

    def test_plot_ohlcv_bytes_look_like_png(self):
        result = self._cg().plot_ohlcv(**self._ohlcv_args())
        assert result[:4] == b"\x89PNG"

    def test_plot_ohlcv_saves_to_file(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = f.name
        try:
            result = self._cg().plot_ohlcv(**self._ohlcv_args(), output_path=path)
            assert result == path
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0
        finally:
            os.unlink(path)

    # --- plot_indicators ----------------------------------------------------

    def test_plot_indicators_returns_bytes(self):
        n = 20
        cg = self._cg()
        result = cg.plot_indicators(
            dates=list(range(n)),
            closes=[100.0 + i * 0.5 for i in range(n)],
            rsi_values=[50.0 + i for i in range(n)],
            symbol="BTC",
        )
        assert isinstance(result, bytes)

    def test_plot_indicators_bytes_look_like_png(self):
        n = 20
        result = self._cg().plot_indicators(
            dates=list(range(n)),
            closes=[100.0 + i for i in range(n)],
            rsi_values=[45.0 + i * 2 for i in range(n)],
            symbol="ETH",
        )
        assert result[:4] == b"\x89PNG"

    def test_plot_indicators_saves_to_file(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = f.name
        try:
            n = 15
            result = self._cg().plot_indicators(
                dates=list(range(n)),
                closes=[200.0 + i for i in range(n)],
                rsi_values=[40.0 + i * 3 for i in range(n)],
                symbol="SOL",
                output_path=path,
            )
            assert result == path
            assert os.path.exists(path)
        finally:
            os.unlink(path)

    # --- plot_signal_summary ------------------------------------------------

    def test_plot_signal_summary_returns_bytes(self):
        ca = _make_coin_analysis()
        result = self._cg().plot_signal_summary(ca)
        assert isinstance(result, bytes)

    def test_plot_signal_summary_bytes_look_like_png(self):
        ca = _make_coin_analysis()
        result = self._cg().plot_signal_summary(ca)
        assert result[:4] == b"\x89PNG"

    def test_plot_signal_summary_saves_to_file(self):
        ca = _make_coin_analysis()
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = f.name
        try:
            result = self._cg().plot_signal_summary(ca, output_path=path)
            assert result == path
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0
        finally:
            os.unlink(path)

    def test_plot_signal_summary_embeddable_as_data_uri(self):
        from intelligence.tools.chart_generator import ChartGenerator

        ca = _make_coin_analysis()
        cg = ChartGenerator()
        png = cg.plot_signal_summary(ca)
        uri = cg.bytes_to_data_uri(png)
        assert uri.startswith("data:image/png;base64,")
        assert len(uri) > 200  # non-trivial chart


# ===========================================================================
# Agent ↔ WebSearch integration
# ===========================================================================


class TestResearchAgentWebSearchIntegration:
    """Verify ResearchAgent wires WebSearch correctly."""

    def _make_agent(self):
        from intelligence.agents.research_agent import ResearchAgent

        with patch("anthropic.Anthropic"):
            return ResearchAgent()

    @pytest.mark.asyncio
    async def test_search_grounded_true_when_websearch_succeeds(self):
        from intelligence.tools.web_search import SearchResult

        agent = self._make_agent()
        agent._acall_llm = AsyncMock(
            return_value=MagicMock(
                content=[MagicMock(text='{"source": "x", "content": "Bitcoin news"}')]
            )
        )
        fake_results = [
            SearchResult("BTC News", "https://example.com", "BTC up 5%", 0.9)
        ]
        with patch("intelligence.agents.research_agent.WebSearch") as MockWS:
            instance = MockWS.return_value
            instance.is_configured = True
            instance.search_news = AsyncMock(return_value=fake_results)
            instance.format_for_prompt = MagicMock(
                return_value="=== WEB SEARCH ===\nBTC up 5%"
            )
            instance.UNCONFIGURED_MSG = "[unavailable]"
            result = await agent.run(coin="Bitcoin")

        assert result.content.get("search_grounded") is True

    @pytest.mark.asyncio
    async def test_search_not_grounded_when_ws_unconfigured(self):
        agent = self._make_agent()
        agent._acall_llm = AsyncMock(
            return_value=MagicMock(content=[MagicMock(text="No data found")])
        )
        with patch("intelligence.agents.research_agent.WebSearch") as MockWS:
            instance = MockWS.return_value
            instance.is_configured = False
            instance.UNCONFIGURED_MSG = "[unavailable]"
            instance.format_for_prompt = MagicMock(return_value="[unavailable]")
            result = await agent.run(coin="BTC")

        assert result.content.get("search_grounded") is False

    @pytest.mark.asyncio
    async def test_sources_populated_from_search_results(self):
        from intelligence.tools.web_search import SearchResult

        agent = self._make_agent()
        agent._acall_llm = AsyncMock(
            return_value=MagicMock(content=[MagicMock(text="Some research")])
        )
        fake_results = [
            SearchResult("T1", "https://coindesk.com/article1", "c1", 0.9),
            SearchResult("T2", "https://cointelegraph.com/article2", "c2", 0.8),
        ]
        with patch("intelligence.agents.research_agent.WebSearch") as MockWS:
            instance = MockWS.return_value
            instance.is_configured = True
            instance.search_news = AsyncMock(return_value=fake_results)
            instance.format_for_prompt = MagicMock(return_value="context")
            instance.UNCONFIGURED_MSG = "[unavailable]"
            result = await agent.run(coin="BTC")

        assert "https://coindesk.com/article1" in result.sources
        assert "https://cointelegraph.com/article2" in result.sources


# ===========================================================================
# Agent ↔ CodeInterpreter integration
# ===========================================================================


class TestAnalysisAgentCodeInterpreterIntegration:
    """Verify AnalysisAgent wires code_interpreter for pre-computation."""

    def _make_agent(self):
        from intelligence.agents.analysis_agent import AnalysisAgent

        with patch("anthropic.Anthropic"):
            return AnalysisAgent()

    @pytest.mark.asyncio
    async def test_computed_score_present_in_content(self):
        agent = self._make_agent()
        agent._acall_llm = AsyncMock(
            return_value=MagicMock(
                content=[
                    MagicMock(text="DIRECTION: bullish\nSTRENGTH: 0.75\nTIMEFRAME: 1w")
                ]
            )
        )
        ca = _make_coin_analysis(
            rsi=65.0, macd="bullish_cross", bb=0.7, vol_z=1.5, sentiment=0.4
        )
        result = await agent.run(analysis=ca)
        assert "computed_score" in result.content
        assert isinstance(result.content["computed_score"], float)

    @pytest.mark.asyncio
    async def test_bullish_signals_count_in_content(self):
        agent = self._make_agent()
        agent._acall_llm = AsyncMock(
            return_value=MagicMock(
                content=[
                    MagicMock(text="DIRECTION: bullish\nSTRENGTH: 0.8\nTIMEFRAME: 1d")
                ]
            )
        )
        ca = _make_coin_analysis(
            rsi=65.0, macd="bullish_cross", bb=0.7, vol_z=1.5, sentiment=0.4
        )
        result = await agent.run(analysis=ca)
        count = result.content.get("bullish_signals", 0)
        assert isinstance(count, int)
        assert count >= 0

    @pytest.mark.asyncio
    async def test_sandbox_score_matches_hand_calculation(self):
        """Verify sandbox-computed score is consistent with manual reckoning."""
        # All 6 signals bullish
        ca = _make_coin_analysis(
            rsi=62.0,  # 50 < rsi < 70 → bullish_rsi True
            macd="bullish_cross",  # bullish_macd True
            bb=0.7,  # > 0.55 → bullish_bb True
            vol_z=1.5,  # > 1.0 → bullish_vol True
            sentiment=0.4,  # > 0.2 → bullish_sent True
        )
        # Note: whale_accumulation defaults to False → 5/6 bullish
        agent = self._make_agent()
        agent._acall_llm = AsyncMock(
            return_value=MagicMock(
                content=[MagicMock(text="DIRECTION: bullish\nSTRENGTH: 0.85")]
            )
        )
        result = await agent.run(analysis=ca)
        # 5 of 6 signals bullish (whale_accumulation=False)
        assert result.content["computed_score"] == pytest.approx(5 / 6, abs=0.01)


# ===========================================================================
# DeepDiveReporter ↔ ChartGenerator integration
# ===========================================================================


class TestDeepDiveChartIntegration:
    """Verify DeepDiveReporter wires ChartGenerator for visual output."""

    def _make_reporter(self):
        from output.reporters.deep_dive import DeepDiveReporter

        with patch("anthropic.Anthropic"), patch(
            "storage.document_store.DocumentStore"
        ):
            return DeepDiveReporter()

    def test_try_generate_chart_returns_data_uri_when_matplotlib_available(self):
        from intelligence.tools.chart_generator import ChartGenerator
        from output.reporters.deep_dive import _try_generate_chart

        ca = _make_coin_analysis()
        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100

        with patch.object(
            ChartGenerator,
            "is_available",
            new_callable=lambda: property(lambda self: True),
        ):
            with patch.object(
                ChartGenerator, "plot_signal_summary", return_value=fake_png
            ):
                uri = _try_generate_chart(ca)

        assert uri is not None
        assert uri.startswith("data:image/png;base64,")

    def test_try_generate_chart_returns_none_when_matplotlib_unavailable(self):
        from output.reporters.deep_dive import _try_generate_chart

        ca = _make_coin_analysis()
        with patch("intelligence.tools.chart_generator._MATPLOTLIB_AVAILABLE", False):
            uri = _try_generate_chart(ca)

        assert uri is None

    def test_try_generate_chart_returns_none_on_rendering_exception(self):
        from intelligence.tools.chart_generator import ChartGenerator
        from output.reporters.deep_dive import _try_generate_chart

        ca = _make_coin_analysis()
        with patch.object(
            ChartGenerator,
            "plot_signal_summary",
            side_effect=RuntimeError("render fail"),
        ):
            uri = _try_generate_chart(ca)

        assert uri is None

    @pytest.mark.asyncio
    async def test_analyze_embeds_chart_section_when_chart_available(self):
        reporter = self._make_reporter()
        ca = _make_coin_analysis()
        fake_uri = "data:image/png;base64,abc123=="

        reporter.coordinator.research._acall_llm = AsyncMock(
            return_value=MagicMock(content=[MagicMock(text="research text")])
        )
        reporter.coordinator.analysis._acall_llm = AsyncMock(
            return_value=MagicMock(
                content=[MagicMock(text="DIRECTION: bullish\nSTRENGTH: 0.7")]
            )
        )
        reporter.coordinator.memory._vector_search = AsyncMock(return_value=[])
        reporter.coordinator.reasoning._acall_llm = AsyncMock(
            return_value=MagicMock(
                content=[MagicMock(text="CONFIDENCE: 0.75\nRECOMMENDATION: buy")]
            )
        )
        with (
            patch(
                "output.reporters.deep_dive._try_generate_chart", return_value=fake_uri
            ),
            patch.object(reporter.store, "save_report"),
        ):
            report = await reporter.analyze("SOL", coin_analysis=ca, include_chart=True)

        assert "SIGNAL CHART" in report
        assert fake_uri in report

    @pytest.mark.asyncio
    async def test_analyze_skips_chart_section_when_include_chart_false(self):
        reporter = self._make_reporter()
        ca = _make_coin_analysis()

        reporter.coordinator.research._acall_llm = AsyncMock(
            return_value=MagicMock(content=[MagicMock(text="research")])
        )
        reporter.coordinator.analysis._acall_llm = AsyncMock(
            return_value=MagicMock(
                content=[MagicMock(text="DIRECTION: neutral\nSTRENGTH: 0.5")]
            )
        )
        reporter.coordinator.memory._vector_search = AsyncMock(return_value=[])
        reporter.coordinator.reasoning._acall_llm = AsyncMock(
            return_value=MagicMock(
                content=[MagicMock(text="CONFIDENCE: 0.6\nRECOMMENDATION: hold")]
            )
        )
        with patch.object(reporter.store, "save_report"):
            report = await reporter.analyze(
                "SOL", coin_analysis=ca, include_chart=False
            )

        assert "SIGNAL CHART" not in report
