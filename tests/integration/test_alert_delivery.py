"""Integration tests for alert delivery channels.

Tests TelegramBot, SlackBot, and EmailSender — all external HTTP calls
and SMTP connections are mocked so tests run fully offline.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.exceptions import DeliveryError
from core.types import Alert


def _alert(
    coin: str = "BTC",
    severity: str = "high",
    alert_type: str = "rsi_overbought",
) -> Alert:
    return Alert(
        id=str(uuid.uuid4()),
        coin=coin,
        alert_type=alert_type,
        severity=severity,
        trigger_value=80.0,
        threshold=75.0,
        message=f"{coin} {alert_type}",
        ai_context="Market looks stretched.",
        timestamp=datetime.now(timezone.utc),
    )


# ---------------------------------------------------------------------------
# TelegramBot
# ---------------------------------------------------------------------------


class TestTelegramBot:
    def test_is_configured_true_with_both_credentials(self):
        from output.alerts.telegram_bot import TelegramBot

        bot = TelegramBot(token="tok", chat_id="123")
        assert bot.is_configured is True

    def test_is_configured_false_missing_token(self):
        from output.alerts.telegram_bot import TelegramBot

        bot = TelegramBot(token="", chat_id="123")
        assert bot.is_configured is False

    def test_is_configured_false_missing_chat_id(self):
        from output.alerts.telegram_bot import TelegramBot

        bot = TelegramBot(token="tok", chat_id="")
        assert bot.is_configured is False

    @pytest.mark.asyncio
    async def test_send_message_raises_if_not_configured(self):
        from output.alerts.telegram_bot import TelegramBot

        bot = TelegramBot(token="", chat_id="")
        with pytest.raises(DeliveryError):
            await bot.send_message("hello")

    @pytest.mark.asyncio
    async def test_send_message_success(self):
        from output.alerts.telegram_bot import TelegramBot

        bot = TelegramBot(token="tok", chat_id="123")

        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)

        mock_session = MagicMock()
        mock_session.post = MagicMock(return_value=mock_resp)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        with patch("output.alerts.telegram_bot.aiohttp.ClientSession", return_value=mock_session):
            result = await bot.send_message("Test message")

        assert result is True

    @pytest.mark.asyncio
    async def test_send_message_non_200_raises_delivery_error(self):
        from output.alerts.telegram_bot import TelegramBot

        bot = TelegramBot(token="tok", chat_id="123")

        mock_resp = MagicMock()
        mock_resp.status = 400
        mock_resp.text = AsyncMock(return_value="Bad Request")
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)

        mock_session = MagicMock()
        mock_session.post = MagicMock(return_value=mock_resp)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        with patch("output.alerts.telegram_bot.aiohttp.ClientSession", return_value=mock_session):
            with pytest.raises(DeliveryError):
                await bot.send_message("Test")

    @pytest.mark.asyncio
    async def test_send_alert_formats_severity_tag(self):
        from output.alerts.telegram_bot import TelegramBot

        bot = TelegramBot(token="tok", chat_id="123")
        sent_texts: list[str] = []

        async def _capture(text: str, parse_mode: str = "Markdown") -> bool:
            sent_texts.append(text)
            return True

        bot.send_message = _capture  # type: ignore[method-assign]
        await bot.send_alert(_alert(severity="critical"))

        assert sent_texts
        assert "[CRITICAL]" in sent_texts[0]

    def test_split_message_short_returns_one_chunk(self):
        from output.alerts.telegram_bot import _split_message

        parts = _split_message("hello", max_len=4096)
        assert len(parts) == 1

    def test_split_message_long_splits_correctly(self):
        from output.alerts.telegram_bot import _split_message

        text = "x" * 5000
        parts = _split_message(text, max_len=4096)
        assert len(parts) > 1
        assert all(len(p) <= 4096 for p in parts)

    def test_split_message_reassembles_to_original(self):
        from output.alerts.telegram_bot import _split_message

        text = "\n".join(["line " + str(i) for i in range(200)])
        parts = _split_message(text, max_len=500)
        assert "".join(parts) == text


# ---------------------------------------------------------------------------
# SlackBot
# ---------------------------------------------------------------------------


class TestSlackBot:
    def test_is_configured_true_with_url(self):
        from output.alerts.slack_bot import SlackBot

        bot = SlackBot(webhook_url="https://hooks.slack.com/services/xxx")
        assert bot.is_configured is True

    def test_is_configured_false_without_url(self):
        from output.alerts.slack_bot import SlackBot

        bot = SlackBot(webhook_url="")
        assert bot.is_configured is False

    @pytest.mark.asyncio
    async def test_send_message_raises_if_not_configured(self):
        from output.alerts.slack_bot import SlackBot

        bot = SlackBot(webhook_url="")
        with pytest.raises(DeliveryError):
            await bot.send_message("hello")

    @pytest.mark.asyncio
    async def test_send_message_success(self):
        from output.alerts.slack_bot import SlackBot

        bot = SlackBot(webhook_url="https://hooks.slack.com/services/xxx")

        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)

        mock_session = MagicMock()
        mock_session.post = MagicMock(return_value=mock_resp)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        with patch("output.alerts.slack_bot.aiohttp.ClientSession", return_value=mock_session):
            result = await bot.send_message("Test message")

        assert result is True

    @pytest.mark.asyncio
    async def test_send_message_non_200_raises(self):
        from output.alerts.slack_bot import SlackBot

        bot = SlackBot(webhook_url="https://hooks.slack.com/services/xxx")

        mock_resp = MagicMock()
        mock_resp.status = 500
        mock_resp.text = AsyncMock(return_value="error")
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)

        mock_session = MagicMock()
        mock_session.post = MagicMock(return_value=mock_resp)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        with patch("output.alerts.slack_bot.aiohttp.ClientSession", return_value=mock_session):
            with pytest.raises(DeliveryError):
                await bot.send_message("Test")

    @pytest.mark.asyncio
    async def test_send_alert_success(self):
        from output.alerts.slack_bot import SlackBot

        bot = SlackBot(webhook_url="https://hooks.slack.com/services/xxx")

        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)

        mock_session = MagicMock()
        mock_session.post = MagicMock(return_value=mock_resp)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        with patch("output.alerts.slack_bot.aiohttp.ClientSession", return_value=mock_session):
            result = await bot.send_alert(_alert())

        assert result is True

    @pytest.mark.asyncio
    async def test_send_alert_network_error_raises(self):
        from output.alerts.slack_bot import SlackBot

        bot = SlackBot(webhook_url="https://hooks.slack.com/services/xxx")

        mock_session = MagicMock()
        mock_session.post = MagicMock(side_effect=ConnectionError("refused"))
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        with patch("output.alerts.slack_bot.aiohttp.ClientSession", return_value=mock_session):
            with pytest.raises(DeliveryError):
                await bot.send_alert(_alert())

    def test_severity_color_critical_is_red(self):
        from output.alerts.slack_bot import _severity_color

        assert _severity_color("critical") == "#cc0000"

    def test_severity_color_low_is_green(self):
        from output.alerts.slack_bot import _severity_color

        assert _severity_color("low") == "#36a64f"

    def test_severity_color_unknown_has_default(self):
        from output.alerts.slack_bot import _severity_color

        assert _severity_color("unknown") == "#cccccc"


# ---------------------------------------------------------------------------
# EmailSender
# ---------------------------------------------------------------------------


class TestEmailSender:
    def test_is_configured_true_with_all_fields(self):
        from output.alerts.email_sender import EmailSender

        sender = EmailSender(
            smtp_host="smtp.gmail.com",
            username="user@gmail.com",
            password="pass",
            from_addr="user@gmail.com",
            to_addrs=["recv@example.com"],
        )
        assert sender.is_configured is True

    def test_is_configured_false_missing_host(self):
        from output.alerts.email_sender import EmailSender

        sender = EmailSender(
            smtp_host="",
            username="user",
            password="pass",
            from_addr="from@x.com",
            to_addrs=["to@x.com"],
        )
        assert sender.is_configured is False

    def test_is_configured_false_missing_to(self):
        from output.alerts.email_sender import EmailSender

        sender = EmailSender(
            smtp_host="smtp.gmail.com",
            username="user",
            password="pass",
            from_addr="from@x.com",
            to_addrs=[],
        )
        assert sender.is_configured is False

    @pytest.mark.asyncio
    async def test_send_message_raises_if_not_configured(self):
        from output.alerts.email_sender import EmailSender

        sender = EmailSender(smtp_host="")
        with pytest.raises(DeliveryError):
            await sender.send_message("subject", "body")

    @pytest.mark.asyncio
    async def test_send_message_success(self):
        from output.alerts.email_sender import EmailSender

        sender = EmailSender(
            smtp_host="smtp.gmail.com",
            smtp_port=587,
            username="user@gmail.com",
            password="pass",
            from_addr="user@gmail.com",
            to_addrs=["recv@example.com"],
        )

        with patch.object(sender, "_send_sync") as mock_send:
            result = await sender.send_message("Subject", "Body")

        assert result is True
        mock_send.assert_called_once_with("Subject", "Body", False)

    @pytest.mark.asyncio
    async def test_send_message_smtp_error_raises_delivery_error(self):
        import smtplib

        from output.alerts.email_sender import EmailSender

        sender = EmailSender(
            smtp_host="smtp.gmail.com",
            smtp_port=587,
            username="user",
            password="wrong",
            from_addr="from@x.com",
            to_addrs=["to@x.com"],
        )

        with patch.object(
            sender,
            "_send_sync",
            side_effect=DeliveryError("SMTP auth failed"),
        ):
            with pytest.raises(DeliveryError):
                await sender.send_message("Subject", "Body")

    @pytest.mark.asyncio
    async def test_send_alert_generates_subject_with_severity(self):
        from output.alerts.email_sender import EmailSender

        sender = EmailSender(
            smtp_host="smtp.gmail.com",
            username="user",
            password="pass",
            from_addr="from@x.com",
            to_addrs=["to@x.com"],
        )

        captured: dict = {}

        async def _capture(subject: str, body: str) -> bool:
            captured["subject"] = subject
            return True

        sender.send_message = _capture  # type: ignore[method-assign]
        await sender.send_alert(_alert(coin="ETH", severity="critical"))

        assert "CRITICAL" in captured["subject"]
        assert "ETH" in captured["subject"]

    def test_to_addrs_parsed_from_comma_string(self):
        from output.alerts.email_sender import EmailSender

        sender = EmailSender(
            smtp_host="smtp.x.com",
            username="u",
            password="p",
            from_addr="f@x.com",
            to_addrs="a@x.com, b@x.com",  # type: ignore[arg-type]
        )
        assert sender.to_addrs == ["a@x.com", "b@x.com"]
