"""WebSocket endpoint for real-time market data streaming."""

from __future__ import annotations

import asyncio

from fastapi import WebSocket, WebSocketDisconnect

from core.logger import get_logger
from processing.pipeline import Pipeline

logger = get_logger(__name__)


class ConnectionManager:
    """Manages active WebSocket connections."""

    def __init__(self) -> None:
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.append(ws)
        logger.info("WebSocket connected (total: %d)", len(self.active))

    def disconnect(self, ws: WebSocket) -> None:
        self.active.remove(ws)
        logger.info("WebSocket disconnected (total: %d)", len(self.active))

    async def broadcast(self, data: dict) -> None:
        dead: list[WebSocket] = []
        for ws in self.active:
            try:
                await ws.send_json(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


manager = ConnectionManager()


async def stream_prices(websocket: WebSocket, symbols: list[str]) -> None:
    """Stream live price updates for a list of symbols.

    Args:
        websocket: Active WebSocket connection.
        symbols: List of coin tickers to stream.
    """
    await manager.connect(websocket)
    pipeline = Pipeline()
    try:
        while True:
            results = await pipeline.run(symbols)
            for analysis in results:
                await websocket.send_json(
                    {
                        "type": "price_update",
                        "symbol": analysis.symbol,
                        "price_usd": analysis.price_usd,
                        "rsi_14": analysis.rsi_14,
                        "timestamp": analysis.timestamp.isoformat(),
                    }
                )
            await asyncio.sleep(60)
    except WebSocketDisconnect:
        manager.disconnect(websocket)
