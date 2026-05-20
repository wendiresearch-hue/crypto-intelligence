"""Rich terminal dashboard for live market signal monitoring."""

from __future__ import annotations

import asyncio
from typing import Sequence

from core.logger import get_logger
from core.types import CoinAnalysis

logger = get_logger(__name__)


def run_dashboard(symbols: Sequence[str] = ("BTC", "ETH", "SOL")) -> None:
    """Launch the live terminal dashboard.

    Args:
        symbols: Coin tickers to monitor.
    """
    try:
        from rich.console import Console
        from rich.live import Live
        from rich.panel import Panel
    except ImportError as exc:
        raise ImportError("rich not installed — run: pip install rich") from exc

    console = Console()
    console.print(
        Panel("[bold cyan]CryptoMind Intelligence Dashboard[/bold cyan]", expand=False)
    )

    async def _poll() -> None:
        from processing.pipeline import Pipeline

        pipeline = Pipeline()
        with Live(console=console, refresh_per_second=1) as live:
            while True:
                try:
                    analyses = await pipeline.run(list(symbols))
                    live.update(_build_table(analyses))
                except Exception as exc:
                    logger.error("Dashboard refresh error: %s", exc)
                await asyncio.sleep(60)

    asyncio.run(_poll())


def _build_table(analyses: list[CoinAnalysis]):
    from rich import box
    from rich.table import Table

    table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold magenta")
    table.add_column("Symbol", style="cyan", width=8)
    table.add_column("Price USD", justify="right")
    table.add_column("RSI(14)", justify="right")
    table.add_column("MACD", width=16)
    table.add_column("BB Pos", justify="right")
    table.add_column("Sentiment", justify="right")
    table.add_column("Signal", width=14)

    for a in analyses:
        rsi_color = "red" if a.rsi_14 > 70 else ("green" if a.rsi_14 < 30 else "white")
        sent_color = (
            "green"
            if a.sentiment_composite > 0.2
            else ("red" if a.sentiment_composite < -0.2 else "white")
        )
        rec_color = (
            "green"
            if "buy" in a.recommendation
            else ("red" if "sell" in a.recommendation else "yellow")
        )
        table.add_row(
            a.symbol,
            f"${a.price_usd:,.2f}",
            f"[{rsi_color}]{a.rsi_14:.1f}[/{rsi_color}]",
            a.macd_signal,
            f"{a.bb_position:.2f}",
            f"[{sent_color}]{a.sentiment_composite:+.2f}[/{sent_color}]",
            f"[{rec_color}]{a.recommendation}[/{rec_color}]",
        )
    return table


if __name__ == "__main__":
    import sys

    symbols = sys.argv[1:] if len(sys.argv) > 1 else ["BTC", "ETH", "SOL"]
    run_dashboard(symbols)
