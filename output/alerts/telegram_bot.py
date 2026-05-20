"""Telegram Bot delivery for alerts and market briefs.

Production constraints observed:
- Telegram messages are capped at 4 096 characters — long briefs are split.
- Bot API rate limit: 30 messages/second; group chats 20/min.
- 429 Too Many Requests is retried with exponential back-off (max 3 attempts).
- Missing credentials log a warning and return False rather than raising
  so callers (task wrappers) can decide whether to treat that as a hard error.
"""

from __future__ import annotations

import asyncio
from typing import Any

import aiohttp

from core.config import get_config
from core.exceptions import DeliveryError
from core.logger import get_logger
from core.types import Alert

logger = get_logger(__name__)

_API_BASE = "https://api.telegram.org/bot{token}/sendMessage"
_MAX_CHARS = 4096  # Telegram hard limit per message
_MAX_RETRY = 3  # attempts on 429 / transient errors
_BASE_DELAY = 1.0  # seconds before first retry (doubles each attempt)


class TelegramBot:
    """Sends messages and alert notifications via Telegram Bot API.

    Args:
        token: Bot token (overrides ``TELEGRAM_BOT_TOKEN`` env var).
        chat_id: Target chat / channel ID (overrides ``TELEGRAM_CHAT_ID``).
    """

    def __init__(
        self,
        token: str | None = None,
        chat_id: str | None = None,
    ) -> None:
        cfg = get_config()
        # None → use env/config; "" → explicitly empty (unconfigured)
        self.token = (
            token if token is not None else (cfg.delivery.telegram_bot_token or "")
        )
        self.chat_id = (
            chat_id if chat_id is not None else (cfg.delivery.telegram_chat_id or "")
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @property
    def is_configured(self) -> bool:
        """True if both token and chat_id are non-empty strings."""
        return bool(self.token and self.chat_id)

    async def send_message(
        self,
        text: str,
        parse_mode: str = "Markdown",
    ) -> bool:
        """Send a text message, splitting it if it exceeds the 4 096-char limit.

        Args:
            text: Message body (Markdown or HTML).
            parse_mode: ``"Markdown"`` or ``"HTML"``.

        Returns:
            True if all parts were delivered successfully.

        Raises:
            DeliveryError: If credentials are missing.
        """
        if not self.is_configured:
            raise DeliveryError(
                "Telegram credentials not configured "
                "(TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)"
            )

        parts = _split_message(text, _MAX_CHARS)
        for i, part in enumerate(parts):
            await self._send_with_retry(part, parse_mode)
            if i < len(parts) - 1:
                # Small delay between parts to stay well under rate limits
                await asyncio.sleep(0.1)

        logger.info(
            "Telegram: delivered %d part(s), %d total chars",
            len(parts),
            len(text),
        )
        return True

    async def send_alert(self, alert: Alert) -> bool:
        """Format and deliver an alert notification.

        Args:
            alert: :class:`~core.types.Alert` to deliver.

        Returns:
            True if delivered.
        """
        severity_tag = {
            "low": "[LOW]",
            "medium": "[MEDIUM]",
            "high": "[HIGH]",
            "critical": "[CRITICAL]",
        }.get(alert.severity, "[ALERT]")

        lines = [
            f"{severity_tag} ALERT - {alert.coin}",
            f"Type: {alert.alert_type}",
            f"Message: {alert.message}",
        ]
        if alert.ai_context:
            lines.append(f"Context: {alert.ai_context}")

        return await self.send_message("\n".join(lines), parse_mode="Markdown")

    # ------------------------------------------------------------------
    # Internal HTTP helpers
    # ------------------------------------------------------------------

    async def _send_with_retry(
        self,
        text: str,
        parse_mode: str,
    ) -> None:
        """POST a single message part to the Telegram API with retry logic.

        Retries on HTTP 429 (rate limit) and transient network errors with
        exponential back-off.  Hard HTTP errors (4xx other than 429) are
        raised immediately.

        Args:
            text: Message text (already within the 4 096-char limit).
            parse_mode: Telegram parse mode.

        Raises:
            DeliveryError: If all retry attempts are exhausted or a
                           non-retryable HTTP error occurs.
        """
        url = _API_BASE.format(token=self.token)
        payload: dict[str, Any] = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": parse_mode,
            "disable_web_page_preview": True,
        }

        last_exc: Exception | None = None
        delay = _BASE_DELAY

        for attempt in range(1, _MAX_RETRY + 1):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(url, json=payload) as resp:
                        if resp.status == 200:
                            return
                        if resp.status == 429:
                            # Honour Telegram's Retry-After header when present
                            retry_after = float(resp.headers.get("Retry-After", delay))
                            logger.warning(
                                "Telegram 429 (attempt %d/%d) — waiting %.1fs",
                                attempt,
                                _MAX_RETRY,
                                retry_after,
                            )
                            await asyncio.sleep(retry_after)
                            delay *= 2
                            last_exc = DeliveryError(
                                f"Telegram rate-limited (429) on attempt {attempt}"
                            )
                            continue
                        # Other 4xx / 5xx — non-retryable
                        body = await resp.text()
                        raise DeliveryError(
                            f"Telegram API HTTP {resp.status}: {body[:200]}"
                        )
            except DeliveryError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < _MAX_RETRY:
                    logger.warning(
                        "Telegram send error (attempt %d/%d): %s — retrying in %.1fs",
                        attempt,
                        _MAX_RETRY,
                        exc,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    delay *= 2

        raise DeliveryError(
            f"Telegram delivery failed after {_MAX_RETRY} attempts: {last_exc}"
        )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _split_message(text: str, max_len: int = _MAX_CHARS) -> list[str]:
    """Split a long message into chunks no longer than ``max_len`` chars.

    Splits on newlines where possible to preserve formatting.

    Args:
        text: Input message (may be longer than ``max_len``).
        max_len: Maximum characters per chunk.

    Returns:
        List of string chunks; always at least one element.
    """
    if len(text) <= max_len:
        return [text]

    parts: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in text.splitlines(keepends=True):
        if current_len + len(line) > max_len and current:
            parts.append("".join(current))
            current = []
            current_len = 0
        # Line itself might be > max_len — hard-split if needed
        while len(line) > max_len:
            parts.append(line[:max_len])
            line = line[max_len:]
        current.append(line)
        current_len += len(line)

    if current:
        parts.append("".join(current))

    return parts
