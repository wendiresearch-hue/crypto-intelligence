"""On-demand deep coin analysis reporter with optional chart generation.

Flow:
  1. Pipeline.run([coin]) → CoinAnalysis  (ingestion + TA signals)
  2. Coordinator.analyze_coin(coin, coin_analysis) → multi-agent synthesis
  3. ChartGenerator.plot_signal_summary(coin_analysis) → PNG bytes (optional)
  4. Format + persist report (with base64 chart embedded if available)
"""

from __future__ import annotations

from datetime import datetime, timezone

from core.logger import get_logger
from core.types import CoinAnalysis
from intelligence.coordinator import Coordinator
from storage.document_store import DocumentStore

logger = get_logger(__name__)


class DeepDiveReporter:
    """Produces a structured deep analysis with optional visual chart.

    The reporter first runs the processing pipeline to obtain a fresh
    CoinAnalysis record (market price, RSI, MACD, sentiment, etc.),
    passes it to the Coordinator so the AnalysisAgent has real signal data,
    and optionally generates a signal summary chart via ChartGenerator.
    """

    def __init__(self) -> None:
        self.coordinator = Coordinator()
        self.store = DocumentStore()

    async def analyze(
        self,
        coin: str,
        coin_analysis: CoinAnalysis | None = None,
        include_chart: bool = True,
    ) -> str:
        """Run full multi-agent analysis and generate a deep-dive report.

        Args:
            coin: Ticker symbol or full name (e.g. ``"SOL"`` or ``"Solana"``).
            coin_analysis: Optional pre-computed CoinAnalysis.  When absent,
                the processing pipeline is invoked to produce one.
            include_chart: If True and matplotlib is available, embed a
                base64 PNG chart in the report.

        Returns:
            Formatted Markdown report string.
        """
        logger.info("DeepDiveReporter: starting analysis for %s", coin)

        if coin_analysis is None:
            coin_analysis = await self._fetch_coin_analysis(coin)

        agent_results = await self.coordinator.analyze_coin(
            coin=coin,
            coin_analysis=coin_analysis,
        )

        synthesis = agent_results["synthesis"]
        chart_data_uri: str | None = None

        if include_chart and coin_analysis is not None:
            chart_data_uri = _try_generate_chart(coin_analysis)

        report = self._format_report(
            coin,
            coin_analysis,
            synthesis.content.get("synthesis", ""),
            chart_data_uri,
        )

        report_id = f"deep_dive_{coin.upper()}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        self.store.save_report(
            report_id=report_id,
            report_type="deep_dive",
            content=report,
            coin=coin.upper(),
            confidence=synthesis.confidence,
        )
        logger.info(
            "DeepDive report saved: %s (confidence=%.2f chart=%s)",
            report_id,
            synthesis.confidence,
            chart_data_uri is not None,
        )
        return report

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _fetch_coin_analysis(self, coin: str) -> CoinAnalysis | None:
        try:
            from processing.pipeline import Pipeline

            pipeline = Pipeline()
            results = await pipeline.run([coin.upper()])
            if results:
                logger.info(
                    "DeepDiveReporter: pipeline produced CoinAnalysis for %s "
                    "(price=$%.2f, rsi=%.1f)",
                    coin,
                    results[0].price_usd,
                    results[0].rsi_14,
                )
                return results[0]
            logger.warning("DeepDiveReporter: pipeline returned no data for %s", coin)
        except Exception as exc:
            logger.error(
                "DeepDiveReporter: pipeline failed for %s (%s) — degraded mode",
                coin,
                exc,
            )
        return None

    def _format_report(
        self,
        coin: str,
        analysis: CoinAnalysis | None,
        synthesis: str,
        chart_data_uri: str | None = None,
    ) -> str:
        lines: list[str] = [
            f"# {coin.upper()} DEEP DIVE ANALYSIS",
            f"*Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}*",
            "",
        ]

        if analysis:
            lines += [
                "## DATA SNAPSHOT",
                f"- **Price:** ${analysis.price_usd:,.2f}",
                f"- **Market Cap:** ${analysis.market_cap/1e9:.2f}B",
                f"- **RSI(14):** {analysis.rsi_14:.1f}",
                f"- **MACD:** {analysis.macd_signal}",
                f"- **BB Position:** {analysis.bb_position:.2f}",
                f"- **Sentiment:** {analysis.sentiment_composite:+.2f}",
                f"- **Whale Accumulation:** {analysis.whale_accumulation}",
                f"- **Recommendation:** `{analysis.recommendation}`",
                "",
            ]

        if chart_data_uri:
            lines += [
                "## SIGNAL CHART",
                f"![Signal Summary]({chart_data_uri})",
                "",
            ]

        lines += [
            "## ANALYSIS",
            synthesis or "Analysis not available.",
        ]

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Chart generation — isolated so import failure is non-fatal
# ---------------------------------------------------------------------------


def _try_generate_chart(analysis: CoinAnalysis) -> str | None:
    """Attempt to generate a signal summary chart.

    Returns a data URI string on success, or None on any failure (matplotlib
    not installed, rendering error, etc.).
    """
    try:
        from intelligence.tools.chart_generator import ChartGenerator

        cg = ChartGenerator()
        if not cg.is_available:
            return None
        png_bytes = cg.plot_signal_summary(analysis)
        if isinstance(png_bytes, bytes):
            return cg.bytes_to_data_uri(png_bytes)
        return None
    except Exception as exc:
        logger.debug("Chart generation skipped: %s", exc)
        return None
