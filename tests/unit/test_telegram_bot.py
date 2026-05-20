"""Unit tests for output/alerts/telegram_bot.py."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.exceptions import DeliveryError
from core.types import Alert
from output.alerts.telegram_bot import TelegramBot, _split_message

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _configured_bot() -> TelegramBot:
    return TelegramBot(token="bot123:ABC", chat_id="-1001234567890")


def _unconfigured_bot() -> TelegramBot:
    return TelegramBot(token="", chat_id="")


def _alert(severity: str = "medium") -> Alert:
    return Alert(
        id=str(uuid.uuid4()),
        coin="BTC",
        alert_type="rsi_overbought",
        severity=severity,
        trigger_value=77.5,
        threshold=75.0,
        message="BTC RSI at 77.5 — overbought territory",
        ai_context="",
        timestamp=datetime.now(timezone.utc),
    )


def _mock_response(status: int = 200, headers: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status = status
    resp.headers = headers or {}
    resp.text = AsyncMock(return_value="OK")
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=False)
    return resp


def _mock_session(response: MagicMock) -> MagicMock:
    session = MagicMock()
    session.post = MagicMock(return_value=response)
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)
    return session


# ---------------------------------------------------------------------------
# TelegramBot.is_configured
# ---------------------------------------------------------------------------


class TestIsConfigured:
    def test_true_when_both_set(self):
        assert _configured_bot().is_configured is True

    def test_false_when_token_missing(self):
        bot = TelegramBot(token="", chat_id="123")
        assert bot.is_configured is False

    def test_false_when_chat_id_missing(self):
        bot = TelegramBot(token="abc:def", chat_id="")
        assert bot.is_configured is False

    def test_false_when_both_missing(self):
        assert _unconfigured_bot().is_configured is False


# ---------------------------------------------------------------------------
# TelegramBot.send_message
# ---------------------------------------------------------------------------


class TestSendMessage:
    @pytest.mark.asyncio
    async def test_raises_delivery_error_when_not_configured(self):
        bot = _unconfigured_bot()
        with pytest.raises(DeliveryError, match="not configured"):
            await bot.send_message("hello")

    @pytest.mark.asyncio
    async def test_success_returns_true(self):
        bot = _configured_bot()
        resp = _mock_response(200)
        with patch("aiohttp.ClientSession", return_value=_mock_session(resp)):
            result = await bot.send_message("Hello Telegram!")
        assert result is True

    @pytest.mark.asyncio
    async def test_http_error_raises_delivery_error(self):
        bot = _configured_bot()
        resp = _mock_response(400)
        with patch("aiohttp.ClientSession", return_value=_mock_session(resp)):
            with pytest.raises(DeliveryError):
                await bot.send_message("Bad message")

    @pytest.mark.asyncio
    async def test_long_message_split_sends_multiple_requests(self):
        bot = _configured_bot()
        long_text = "X" * 5000  # exceeds 4096-char limit
        resp = _mock_response(200)
        mock_session = _mock_session(resp)
        with patch("aiohttp.ClientSession", return_value=mock_session):
            await bot.send_message(long_text)
        # Two parts → two POST calls
        assert mock_session.__aenter__.return_value.post.call_count == 2

    @pytest.mark.asyncio
    async def test_short_message_single_request(self):
        bot = _configured_bot()
        resp = _mock_response(200)
        mock_session = _mock_session(resp)
        with patch("aiohttp.ClientSession", return_value=mock_session):
            await bot.send_message("Short message")
        assert mock_session.__aenter__.return_value.post.call_count == 1

    @pytest.mark.asyncio
    async def test_retry_on_429_then_success(self):
        bot = _configured_bot()
        resp_429 = _mock_response(429, headers={"Retry-After": "0.01"})
        resp_200 = _mock_response(200)

        call_count = 0

        # Must be a plain function (not async def) so session.post() returns
        # an async context manager directly, not a coroutine.
        def fake_post(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return resp_429  # resp_429 has __aenter__/__aexit__
            return resp_200

        mock_session = MagicMock()
        mock_session.post = fake_post
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        with patch("aiohttp.ClientSession", return_value=mock_session):
            result = await bot.send_message("test")

        assert result is True
        assert call_count == 2  # 1 failed + 1 success

    @pytest.mark.asyncio
    async def test_all_retries_exhausted_raises(self):
        bot = _configured_bot()
        resp_429 = _mock_response(429, headers={"Retry-After": "0.01"})

        with patch("aiohttp.ClientSession", return_value=_mock_session(resp_429)):
            with pytest.raises(DeliveryError, match="after 3 attempts"):
                await bot.send_message("Will exhaust retries")


# ---------------------------------------------------------------------------
# TelegramBot.send_alert
# ---------------------------------------------------------------------------


class TestSendAlert:
    @pytest.mark.asyncio
    async def test_send_alert_calls_send_message(self):
        bot = _configured_bot()
        bot.send_message = AsyncMock(return_value=True)
        await bot.send_alert(_alert())
        bot.send_message.assert_called_once()

    @pytest.mark.asyncio
    async def test_alert_message_contains_coin(self):
        bot = _configured_bot()
        captured: list[str] = []
        bot.send_message = AsyncMock(
            side_effect=lambda text, **kw: captured.append(text) or True
        )
        await bot.send_alert(_alert())
        assert "BTC" in captured[0]

    @pytest.mark.asyncio
    async def test_alert_message_contains_type(self):
        bot = _configured_bot()
        captured: list[str] = []
        bot.send_message = AsyncMock(
            side_effect=lambda text, **kw: captured.append(text) or True
        )
        await bot.send_alert(_alert())
        assert "rsi_overbought" in captured[0]

    @pytest.mark.asyncio
    async def test_alert_with_ai_context_included(self):
        bot = _configured_bot()
        a = _alert()
        a.ai_context = "RSI historically preceded a correction"
        captured: list[str] = []
        bot.send_message = AsyncMock(
            side_effect=lambda text, **kw: captured.append(text) or True
        )
        await bot.send_alert(a)
        assert "historically" in captured[0]

    @pytest.mark.asyncio
    async def test_alert_without_ai_context_not_broken(self):
        bot = _configured_bot()
        bot.send_message = AsyncMock(return_value=True)
        a = _alert()
        a.ai_context = ""
        result = await bot.send_alert(a)
        assert result is True

    @pytest.mark.asyncio
    async def test_critical_severity_tagged(self):
        bot = _configured_bot()
        captured: list[str] = []
        bot.send_message = AsyncMock(
            side_effect=lambda text, **kw: captured.append(text) or True
        )
        a = _alert(severity="critical")
        await bot.send_alert(a)
        assert "CRITICAL" in captured[0]

    @pytest.mark.asyncio
    async def test_high_severity_tagged(self):
        bot = _configured_bot()
        captured: list[str] = []
        bot.send_message = AsyncMock(
            side_effect=lambda text, **kw: captured.append(text) or True
        )
        await bot.send_alert(_alert(severity="high"))
        assert "HIGH" in captured[0]


# ---------------------------------------------------------------------------
# _split_message helper
# ---------------------------------------------------------------------------


class TestSplitMessage:
    def test_short_message_no_split(self):
        parts = _split_message("Hello world", max_len=4096)
        assert parts == ["Hello world"]

    def test_exact_limit_no_split(self):
        text = "A" * 4096
        assert len(_split_message(text, max_len=4096)) == 1

    def test_one_char_over_splits(self):
        text = "A" * 4097
        parts = _split_message(text, max_len=4096)
        assert len(parts) == 2

    def test_all_parts_within_limit(self):
        text = "line\n" * 2000  # 10_000 chars
        parts = _split_message(text, max_len=4096)
        assert all(len(p) <= 4096 for p in parts)

    def test_content_preserved_after_split(self):
        text = "X" * 9000
        parts = _split_message(text, max_len=4096)
        assert "".join(parts) == text

    def test_empty_string_returns_single_part(self):
        parts = _split_message("", max_len=4096)
        assert parts == [""]
