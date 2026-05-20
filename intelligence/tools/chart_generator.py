"""Chart generation tool — Matplotlib charts for reports and analysis.

Design decisions
----------------
- The ``Agg`` (non-interactive) backend is forced before any pyplot import so
  this module works correctly on headless servers and CI environments without
  a display.
- All chart methods accept an optional ``output_path``; when ``None`` the chart
  is rendered to a bytes buffer in memory (no disk write required).
- ``render_to_base64()`` returns a data URI suitable for embedding in HTML
  or Markdown reports.
- ``is_available`` lets callers skip chart generation gracefully when
  matplotlib is not installed.

Usage::

    cg = ChartGenerator()
    if cg.is_available:
        png_bytes = cg.plot_signal_summary(coin_analysis)
        b64 = cg.render_to_base64(png_bytes)
        report_md += f"\\n![chart](data:image/png;base64,{b64})\\n"
"""

from __future__ import annotations

import io
from typing import Any, Sequence

from core.logger import get_logger
from core.types import CoinAnalysis

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Backend — must be set before pyplot is imported
# ---------------------------------------------------------------------------


def _setup_backend() -> bool:
    """Force the Agg backend and return True if matplotlib is available."""
    try:
        import matplotlib

        matplotlib.use("Agg")  # non-interactive, no display needed
        return True
    except ImportError:
        return False


_MATPLOTLIB_AVAILABLE: bool = _setup_backend()


# ---------------------------------------------------------------------------
# ChartGenerator
# ---------------------------------------------------------------------------


class ChartGenerator:
    """Creates Matplotlib charts for crypto analysis reports.

    All plot methods return ``bytes`` (PNG) when ``output_path`` is ``None``,
    or save to disk and return the path when ``output_path`` is provided.
    """

    # Dark theme colours matching the project's GitHub-dark palette
    BG_COLOR = "#0d1117"
    BORDER_COLOR = "#30363d"
    UP_COLOR = "#26a641"  # green
    DOWN_COLOR = "#f85149"  # red
    LINE_COLOR = "#58a6ff"  # blue
    RSI_COLOR = "#f0883e"  # orange

    @property
    def is_available(self) -> bool:
        """True if matplotlib is importable."""
        return _MATPLOTLIB_AVAILABLE

    def _require_matplotlib(self) -> Any:
        """Import and return pyplot, raising ImportError if unavailable."""
        if not _MATPLOTLIB_AVAILABLE:
            raise ImportError("matplotlib not installed — run: pip install matplotlib")
        import matplotlib.pyplot as plt

        return plt

    def _save_or_buffer(
        self,
        plt: Any,
        output_path: str | None,
    ) -> str | bytes:
        """Save figure to disk or return PNG bytes.

        Args:
            plt: The ``matplotlib.pyplot`` module.
            output_path: Destination path, or ``None`` for in-memory.

        Returns:
            File path (str) when ``output_path`` is given, otherwise PNG bytes.
        """
        if output_path:
            plt.savefig(
                output_path,
                dpi=150,
                bbox_inches="tight",
                facecolor=self.BG_COLOR,
            )
            plt.close()
            logger.info("Chart saved: %s", output_path)
            return output_path

        buf = io.BytesIO()
        plt.savefig(
            buf, format="png", dpi=150, bbox_inches="tight", facecolor=self.BG_COLOR
        )
        plt.close()
        buf.seek(0)
        return buf.read()

    # ------------------------------------------------------------------
    # Public chart methods
    # ------------------------------------------------------------------

    def plot_ohlcv(
        self,
        dates: Sequence,
        opens: Sequence[float],
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
        volumes: Sequence[float],
        symbol: str = "",
        output_path: str | None = None,
    ) -> str | bytes:
        """Render a candlestick OHLCV chart with volume bars.

        Args:
            dates: Sequence of datetime labels (used for length only in this impl).
            opens: Open prices.
            highs: High prices.
            lows: Low prices.
            closes: Close prices.
            volumes: Volume values.
            symbol: Coin ticker for the chart title.
            output_path: Save to this path, or ``None`` for in-memory bytes.

        Returns:
            File path or PNG bytes.
        """
        plt = self._require_matplotlib()
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [3, 1]}
        )
        fig.patch.set_facecolor(self.BG_COLOR)

        for ax in (ax1, ax2):
            ax.set_facecolor(self.BG_COLOR)
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_color(self.BORDER_COLOR)

        xs = list(range(len(dates)))
        for i, (o, h, low, c) in enumerate(zip(opens, highs, lows, closes)):
            color = self.UP_COLOR if c >= o else self.DOWN_COLOR
            ax1.plot([i, i], [low, h], color=color, linewidth=0.8)
            ax1.bar(i, abs(c - o), bottom=min(o, c), color=color, width=0.6)

        vol_colors = [
            self.UP_COLOR if closes[i] >= opens[i] else self.DOWN_COLOR
            for i in range(len(dates))
        ]
        ax2.bar(xs, volumes, color=vol_colors, alpha=0.7)

        ax1.set_title(f"{symbol} OHLCV", color="white", fontsize=14)
        ax1.set_ylabel("Price (USD)", color="white")
        ax2.set_ylabel("Volume", color="white")
        plt.tight_layout()

        return self._save_or_buffer(plt, output_path)

    def plot_indicators(
        self,
        dates: Sequence,
        closes: Sequence[float],
        rsi_values: Sequence[float],
        symbol: str = "",
        output_path: str | None = None,
    ) -> str | bytes:
        """Render a price + RSI indicator chart.

        Args:
            dates: Sequence of datetime labels (for length).
            closes: Closing prices.
            rsi_values: RSI values (same length as closes).
            symbol: Coin ticker for chart title.
            output_path: Save to this path, or ``None`` for in-memory bytes.

        Returns:
            File path or PNG bytes.
        """
        plt = self._require_matplotlib()
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(12, 6), gridspec_kw={"height_ratios": [2, 1]}
        )
        fig.patch.set_facecolor(self.BG_COLOR)

        for ax in (ax1, ax2):
            ax.set_facecolor(self.BG_COLOR)
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_color(self.BORDER_COLOR)

        xs = list(range(len(dates)))
        ax1.plot(xs, closes, color=self.LINE_COLOR, linewidth=1.5, label="Close")
        ax1.set_ylabel("Price (USD)", color="white")
        ax1.set_title(f"{symbol} Price + RSI", color="white")

        ax2.plot(xs, rsi_values, color=self.RSI_COLOR, linewidth=1.2)
        ax2.axhline(70, color=self.DOWN_COLOR, linestyle="--", alpha=0.5, linewidth=0.8)
        ax2.axhline(30, color=self.UP_COLOR, linestyle="--", alpha=0.5, linewidth=0.8)
        ax2.set_ylabel("RSI", color="white")
        ax2.set_ylim(0, 100)
        plt.tight_layout()

        return self._save_or_buffer(plt, output_path)

    def plot_signal_summary(
        self,
        analysis: CoinAnalysis,
        output_path: str | None = None,
    ) -> str | bytes:
        """Render a four-panel signal summary dashboard for a CoinAnalysis.

        Panels: RSI gauge, BB position bar, volume z-score bar, sentiment bar.

        Args:
            analysis: :class:`~core.types.CoinAnalysis` record.
            output_path: Save to this path, or ``None`` for in-memory bytes.

        Returns:
            File path or PNG bytes.
        """
        plt = self._require_matplotlib()
        fig, axes = plt.subplots(2, 2, figsize=(10, 6))
        fig.patch.set_facecolor(self.BG_COLOR)
        fig.suptitle(
            f"{analysis.symbol}  ${analysis.price_usd:,.2f}  |  "
            f"MCap ${analysis.market_cap/1e9:.1f}B",
            color="white",
            fontsize=13,
        )

        panels = [
            ("RSI(14)", analysis.rsi_14, 0, 100, 50, 70, 30),
            ("BB Position", analysis.bb_position * 100, 0, 100, 50, 80, 20),
            ("Volume Z-Score", analysis.volume_zscore, -5, 5, 0, 2.5, -2.5),
            ("Sentiment", analysis.sentiment_composite * 100, -100, 100, 0, 60, -60),
        ]

        for ax, (label, value, vmin, vmax, mid, hi, lo) in zip(axes.flat, panels):
            ax.set_facecolor(self.BG_COLOR)
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_color(self.BORDER_COLOR)

            # Colour the bar by position relative to mid
            clr = self.UP_COLOR if value >= mid else self.DOWN_COLOR
            ax.barh(0, value, color=clr, height=0.5)
            ax.axvline(hi, color=self.DOWN_COLOR, linestyle=":", alpha=0.6, linewidth=1)
            ax.axvline(lo, color=self.UP_COLOR, linestyle=":", alpha=0.6, linewidth=1)
            ax.axvline(mid, color="gray", linestyle="-", alpha=0.4, linewidth=1)
            ax.set_xlim(vmin, vmax)
            ax.set_yticks([])
            ax.set_title(f"{label}: {value:.1f}", color="white", fontsize=10)

        plt.tight_layout()
        return self._save_or_buffer(plt, output_path)

    # ------------------------------------------------------------------
    # Encoding helpers
    # ------------------------------------------------------------------

    @staticmethod
    def render_to_base64(png_bytes: bytes) -> str:
        """Encode PNG bytes as a base64 string.

        Args:
            png_bytes: Raw PNG image data.

        Returns:
            Base64-encoded string (without data URI prefix).
        """
        import base64

        return base64.b64encode(png_bytes).decode("ascii")

    @staticmethod
    def bytes_to_data_uri(png_bytes: bytes) -> str:
        """Return a data URI string for embedding in HTML or Markdown.

        Args:
            png_bytes: Raw PNG image data.

        Returns:
            ``data:image/png;base64,<encoded>`` string.
        """
        import base64

        encoded = base64.b64encode(png_bytes).decode("ascii")
        return f"data:image/png;base64,{encoded}"


# ---------------------------------------------------------------------------
# Module-level convenience functions (backward compatible)
# ---------------------------------------------------------------------------


def plot_ohlcv(
    dates: Sequence,
    opens: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    symbol: str = "",
    output_path: str = "chart.png",
) -> str:
    """Backward-compatible wrapper — always saves to ``output_path``."""
    cg = ChartGenerator()
    result = cg.plot_ohlcv(
        dates,
        opens,
        highs,
        lows,
        closes,
        volumes,
        symbol=symbol,
        output_path=output_path,
    )
    return str(result)


def plot_indicators(
    dates: Sequence,
    closes: Sequence[float],
    rsi_values: Sequence[float],
    symbol: str = "",
    output_path: str = "indicators.png",
) -> str:
    """Backward-compatible wrapper — always saves to ``output_path``."""
    cg = ChartGenerator()
    result = cg.plot_indicators(
        dates, closes, rsi_values, symbol=symbol, output_path=output_path
    )
    return str(result)
